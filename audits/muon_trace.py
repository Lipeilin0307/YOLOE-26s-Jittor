"""Compare a single Muon matrix against the actual first-step PyTorch direction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from audits.tp_first_step import capture_reference, train_step
from audits.tp_migration import LIMITS
from check_tp_epoch import sha

LAYER = "model.23.reprta.m.w12.weight"


def reference(raw, direction, destination):
    import torch

    torch.set_num_threads(2)
    x = torch.from_numpy(raw).unsqueeze(0).bfloat16()
    stages = {}

    def save(name, value):
        stages[name] = value.float().numpy().copy().squeeze(0)

    save("input", x)
    norm = x.norm(dim=(-2, -1), keepdim=True) + 1e-7
    save("denominator", norm)
    x = x / norm
    flip = raw.shape[0] > raw.shape[1]
    if flip:
        x = x.transpose(-2, -1)
    save("normalized", x)
    for i in range(1, 6):
        a = x @ x.transpose(-2, -1)
        b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, b, x, beta=3.4445)
        save(f"{i}.gram", a)
        save(f"{i}.polynomial", b)
        save(f"{i}.iterate", x)
    if flip:
        x = x.transpose(-2, -1)
    calculated = x[0].float().numpy() * math.sqrt(max(1., raw.shape[0] / raw.shape[1]))
    # Reject a stand-alone replay if padding/batching selected a different kernel/result.
    np.testing.assert_array_equal(calculated, direction)
    np.savez(destination, **stages)


def compare(value, ref):
    if value.size != ref.size or (ref.size > 1 and value.shape != ref.shape):
        raise ValueError(f"Shape mismatch: {value.shape}, {ref.shape}")
    x = value.astype("float64").ravel()
    y = ref.astype("float64").ravel()
    delta = x - y
    rms = np.linalg.norm(delta) / math.sqrt(y.size)
    absolute, relative = LIMITS["update"]
    limit = absolute + relative * (np.linalg.norm(y) / math.sqrt(y.size))
    return dict(different=int(np.count_nonzero(delta)), elements=y.size,
                relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(y)),
                max_abs=float(np.max(np.abs(delta))), rms=float(rms),
                tolerance=float(limit), passed=bool(rms <= limit))


def native(raw, direction, oracle):
    import jittor as jt
    import optimizer

    jt.flags.use_cuda = 0
    bf = optimizer.rounded_bfloat16
    stages = {}
    x = bf(jt.array(raw))
    norm = optimizer.muon_denominator(x)

    def measure(name, value):
        stages[name] = compare(value.numpy(), oracle[name])

    measure("input", x)
    measure("denominator", norm)
    x = bf(x / norm)
    flip = raw.shape[0] > raw.shape[1]
    if flip:
        x = x.transpose(0, 1)
    measure("normalized", x)
    for i in range(1, 6):
        a = bf(x @ x.transpose(0, 1))
        b = bf(-4.775 * a + 2.0315 * (a @ a))
        x = bf(3.4445 * x + b @ x)
        measure(f"{i}.gram", a)
        measure(f"{i}.polynomial", b)
        measure(f"{i}.iterate", x)
    if flip:
        x = x.transpose(0, 1)
    calc = (x * math.sqrt(max(1., raw.shape[0] / raw.shape[1]))).numpy()
    ordinary = optimizer.orthogonal(jt.array(raw), transpose=flip).numpy()
    np.testing.assert_array_equal(calc, ordinary)
    return dict(layer=LAYER, shape=list(raw.shape), input_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                mathematical_norm=float(np.linalg.norm(oracle["input"].astype("float64"))),
                reference_denominator=oracle["denominator"].item(), native_denominator=norm.item(),
                direction=compare(ordinary, direction), stages=stages,
                first_unequal=next((k for k, v in stages.items() if v["different"]), None),
                first_over_tolerance=next((k for k, v in stages.items() if not v["passed"]), None))


def run_worker(args):
    if args.worker == "pytorch":
        record = capture_reference(args)
        (args.out / "reference.json").write_text(json.dumps(record))
    with np.load(args.out / "controls.npz") as data:
        raw = data["ns." + LAYER]
        direction = data["direction." + LAYER]
    oracle_file = args.out / "matrices.npz"
    if args.worker == "pytorch":
        reference(raw, direction, oracle_file)
        return

    import optimizer
    bf = optimizer.rounded_bfloat16

    def old_denominator(v):
        return bf(bf((v*v).sum().sqrt()) + 1e-7)

    record = json.loads((args.out / "reference.json").read_bytes())
    report = dict(layer=LAYER, reference=record, checkpoint_sha256=sha(args.weights),
                  absolute_relative_rms_limits=LIMITS["update"])
    with np.load(oracle_file) as oracle, np.load(args.out / "pytorch-1.npz") as official:
        for name, denominator in (("original", old_denominator), ("repaired", optimizer.muon_denominator)):
            with patch.object(optimizer, "muon_denominator", denominator):
                trace = native(raw, direction, oracle)
                result = train_step(args, "jittor")
            for key in ("batch_sha256", "trainable", "state_sha256"):
                if result[key] != record[key]:
                    raise ValueError(f"Different first step: {key}")
            with np.load(args.out / "jittor-1.npz") as actual:
                key = "update." + LAYER
                trace["actual_parameter_update"] = compare(actual[key], official[key])
            report[name] = trace
    report["reproduced_and_resolved"] = (report["original"]["first_over_tolerance"] is not None
                                         and report["repaired"]["first_over_tolerance"] is None
                                         and report["repaired"]["actual_parameter_update"]["passed"])
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "weights", "replay", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--jittor-python", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worker", choices=("pytorch", "jittor"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args)
    else:
        if args.report.exists():
            parser.error("--report must name a new file")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tp26-muon-") as folder:
            for engine, python in (("pytorch", sys.executable), ("jittor", args.jittor_python)):
                subprocess.run([python, "-m", "audits.muon_trace", *sys.argv[1:],
                                "--worker", engine, "--out", folder], check=True)
