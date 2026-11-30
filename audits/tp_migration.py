"""Compare two CPU implementations of YOLOE text-prompt detection on a frozen replay."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


# Tensor gate: RMS(JT - PT) <= absolute floor + relative fraction * RMS(PT).
LIMITS = {"forward": (1e-4, 1e-3), "loss": (1e-5, 1e-3),
          "gradient": (1e-6, .01), "update": (1e-7, .01)}
AP_LIMIT = .10  # absolute AP points on the shared 0–100 scale


def compare_tensors(pt, jt, stage, step):
    absolute, relative = LIMITS[stage]
    keys = {k for k in set(pt.files) | set(jt.files) if k.startswith(stage + ".")}
    if not keys:
        raise ValueError(f"No {stage} tensors at step {step}")
    worst = None
    failures = []
    squared_error = squared_reference = 0.
    for name in sorted(keys):
        if name not in pt or name not in jt:
            failures.append(dict(tensor=name, reason="missing", missing_in="pytorch" if name not in pt else "jittor"))
            continue
        a, b = pt[name], jt[name]
        if a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
            failures.append(dict(tensor=name, reason="shape/empty/nonfinite", shapes=[a.shape, b.shape]))
            continue
        delta = b.astype(np.float64) - a
        squared = float(np.vdot(delta, delta))
        reference = a.astype(np.float64).ravel()
        norm = float(np.vdot(reference, reference))
        squared_error += squared
        squared_reference += norm
        rms = math.sqrt(squared / a.size)
        limit = absolute + relative * math.sqrt(norm / a.size)
        row = dict(tensor=name, rms_error=rms, max_abs=float(np.abs(delta).max()),
                   tolerance=limit, ratio=rms / limit)
        if a.size == 1:
            row.update(pytorch=a.item(), jittor=b.item())
        if worst is None or row["ratio"] > worst["ratio"]:
            worst = row
        if rms > limit:
            failures.append(row)
    return dict(step=step, stage=stage, passed=not failures, tensors=len(keys), failed_count=len(failures),
                rel_l2=math.sqrt(squared_error / squared_reference) if squared_reference else None,
                worst=worst, failures=failures)


def gate(stage, differences, step=None):
    return dict(stage=stage, step=step, passed=not differences, differences=differences)


def differences(a, b, keys):
    return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}


def evaluation(left, right):
    config = differences(left["config"], right["config"], left["config"].keys() | right["config"].keys())
    gap = right["ap"] - left["ap"]
    gap50 = right["ap50"] - left["ap50"]
    failures = {k: v for k, v in {"ap": gap, "ap50": gap50}.items() if abs(v) > AP_LIMIT}
    return [gate("eval.config", config),
            dict(gate("eval.ap", failures), delta_ap=gap, delta_ap50=gap50)]


def first_failure(trace):
    return next((row for row in trace if not row["passed"]), None)


def audit(args, model, manifest, expected_hashes, working):
    init = args.init26 if model == "26s" else args.init11
    if init is None or model == "11s" and args.assets11 is None:
        raise ValueError("11s requires --init11 and --assets11")
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    records = {}
    for engine, python in (("pytorch", args.pytorch_python), ("jittor", args.jittor_python)):
        command = [python, "-m", "audits.tp_worker", "--model", model, "--engine", engine,
                   "--init", str(init.resolve()), "--replay", str(args.replay.resolve()),
                   "--steps", str(args.steps), "--threads", str(args.threads), "--out", str(working)]
        if model == "11s":
            command.extend(("--assets", str(args.assets11.resolve())))
        elif args.weights26:
            command.extend(("--weights", str(args.weights26.resolve())))
        command.extend(("--caps", "300"))
        if engine == "pytorch":
            official_command = command.copy()
        if engine == "jittor" and args.probe_max_det:
            command.append(str(args.probe_max_det))
        print(f"Running {model} {engine}", flush=True)
        subprocess.run(command, env=env, cwd=Path(__file__).resolve().parents[1], check=True)
        record = json.loads((working / f"{engine}.json").read_bytes())
        if len(record["train_hashes"]) != args.steps or record["val_sha256"] != manifest["val"]["arrays_sha256"]:
            raise ValueError(f"Incomplete or incorrect replay for {model} {engine}")
        if any(r["images"] != manifest["val"]["images"] for r in record["evaluation"].values()):
            raise ValueError(f"Incomplete evaluation for {model} {engine}")
        records[engine] = record
    pt, jt = records["pytorch"], records["jittor"]
    trace = [gate("initialization", differences(pt, jt, ("state_sha256", "text_sha256", "trainable")))]
    for step, (a, b) in enumerate(zip(pt["train_hashes"], jt["train_hashes"]), 1):
        expected = expected_hashes[step - 1]
        mismatch = {} if a == b == expected else {"expected": expected, "pytorch": a, "jittor": b}
        trace.append(gate("input", mismatch, step))
        with np.load(working / f"pytorch-{step}.npz") as left, np.load(working / f"jittor-{step}.npz") as right:
            trace.extend(compare_tensors(left, right, stage, step) for stage in LIMITS)
    trace.append(gate("eval.input", differences(pt, jt, ("val_sha256",))))
    official, native = pt["evaluation"]["300"], jt["evaluation"]["300"]
    trace.extend(evaluation(official, native))
    first = first_failure(trace)
    result = dict(engines=records, baseline_passed=first is None, first_difference=first,
                  trace=trace)
    if model == "26s" and args.optimizer_control:
        from audits.tp_optimizer_replay import controls
        result["optimizer_control"] = controls(args, working, env, official_command, pt)
    if args.probe_max_det:
        altered = jt["evaluation"][str(args.probe_max_det)]
        probe_trace = evaluation(native, altered)
        onset = first_failure(probe_trace)
        actual = probe_trace[0]["differences"]
        passed = (native["predictions_sha256"] == altered["predictions_sha256"]
                  and actual == {"max_det": [300, args.probe_max_det]}
                  and altered["detections"] < native["detections"] and not probe_trace[1]["passed"])
        comparison = evaluation(official, altered)
        result["probe"] = dict(verified=passed, first_induced_difference=onset,
                               jittor_baseline_vs_probe=probe_trace,
                               pytorch_vs_probed_jittor=comparison,
                               first_cross_engine_difference=first_failure(trace[:-2] + comparison))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=("26s", "11s"), nargs="+", default=["26s", "11s"])
    parser.add_argument("--pytorch-python", default=sys.executable)
    parser.add_argument("--jittor-python", required=True)
    parser.add_argument("--init26", default=Path("init"), type=Path)
    parser.add_argument("--weights26", type=Path, help="Optional shared 26s TP checkpoint in native NPZ format")
    parser.add_argument("--init11", type=Path)
    parser.add_argument("--assets11", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--replay", type=Path, help="Existing frozen 320px, batch-4 TP inputs")
    inputs.add_argument("--data", type=Path, help="Prepared smoke200 dataset; freeze once before running both engines")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--probe-max-det", type=int, choices=range(1, 300), metavar="1..299")
    parser.add_argument("--strict", action="store_true", help="Also exit nonzero when baseline tolerance is exceeded")
    parser.add_argument("--optimizer-control", action="store_true",
                        help="Cross both 26s CPU optimizers with each captured gradient sequence and run a PyTorch thread control")
    args = parser.parse_args()
    if args.optimizer_control and "26s" not in args.models:
        parser.error("--optimizer-control requires model 26s")
    if args.out.exists():
        parser.error("--out must name a new report")
    if args.data:
        with tempfile.TemporaryDirectory(prefix="yoloe-tp-input-") as folder:
            args.replay = Path(folder)
            subprocess.run([args.jittor_python, "-m", "yoloe11.training_replay", "--data",
                            str(args.data.resolve()), "--out", folder], check=True,
                           cwd=Path(__file__).resolve().parents[1])
            return run(args)
    return run(args)


def run(args):
    from yoloe11.training_replay import batches
    from audits.tp_worker import batch_digest

    manifest = json.loads((args.replay / "replay.json").read_bytes())
    if not 1 <= args.steps <= manifest["train"]["steps"] or args.threads < 1:
        raise ValueError("Invalid training step or thread count")
    expected_hashes = []
    # Exhaust the generator to verify the full stored replay, even for a short training prefix.
    for batch in batches(args.replay, "train"):
        if batch["img"].shape != (4, 3, 320, 320):
            raise ValueError("Expected 320px RGB, batch 4")
        if len(expected_hashes) < args.steps:
            expected_hashes.append(batch_digest(batch))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(schema=1, device="CPU", steps=args.steps, threads=args.threads, replay=manifest, models={},
                  tolerances=dict(rms_absolute_relative=LIMITS, ap_points=AP_LIMIT))
    for model in dict.fromkeys(args.models):
        with tempfile.TemporaryDirectory(prefix="yoloe-tp-audit-") as temp:
            result = audit(args, model, manifest, expected_hashes, Path(temp))
        report["models"][model] = result
        first = result["first_difference"]
        problem = (first.get("worst") or {}).get("tensor", "") if first else ""
        print(f"{model}: first out-of-tolerance checkpoint = "
              f"{(first['step'], first['stage'], problem) if first else None}", flush=True)
        for engine, record in result["engines"].items():
            for cap, metrics in record["evaluation"].items():
                print(f"  {engine} max_det={cap}: AP={metrics['ap']:.6f}, "
                      f"AP50={metrics['ap50']:.6f}, detections={metrics['detections']}")
        if "probe" in result:
            print(f"  max_det control verified={result['probe']['verified']}")
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.out)
    if any(not r.get("probe", {}).get("verified", True) or not r.get("optimizer_control", {}).get("verified", True)
           or args.strict and not r["baseline_passed"]
           for r in report["models"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
