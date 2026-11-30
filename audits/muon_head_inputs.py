"""Trace the two first-step detection-head updates with common unclipped gradients on CPU."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

from audits import tp_worker as worker
from audits.muon_trace import compare
from audits.tp_first_step import train_step
from check_tp_epoch import sha
from yoloe11.training_replay import update_digest


HEADS = ("model.23.cv3.2.2.weight", "model.23.one2one_cv3.1.2.weight")
STAGES = ("raw", "clipped", "momentum", "nesterov", "bf16_input", "direction", "update")


def save_array(data, key, tensor):
    data[key] = worker.array(tensor).copy()


def pytorch_reference(args):
    import torch
    from ultralytics.optim import muon
    import check_tp_epoch

    build, clip, muon_update = check_tp_epoch.torch_model, torch.nn.utils.clip_grad_norm_, muon.muon_update
    heads, arrays = {}, {}

    def track_model(config):
        model = build(config)
        params = dict(model.named_parameters())
        heads.update({name: params[name] for name in HEADS})
        return model

    def track_clip(parameters, max_norm, **kwargs):
        params = list(parameters)
        for name, param in heads.items():
            save_array(arrays, name + ".raw", param.grad)
        norm = clip(params, max_norm, **kwargs)
        coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.)
        for name, param in heads.items():
            expected = torch.from_numpy(arrays[name + ".raw"]) * coefficient
            if not torch.equal(expected, param.grad):
                raise ValueError("Reference coefficient does not reproduce the actual clipped gradient")
            save_array(arrays, name + ".clipped", param.grad)
        arrays["norm"], arrays["coefficient"] = norm.item(), coefficient.item()
        return norm

    def track_muon(grad, momentum, beta, nesterov):
        by_ptr = {param.grad.data_ptr(): name for name, param in heads.items()}
        tracked = {i: by_ptr[g.data_ptr()] for i, g in enumerate(grad) if g.data_ptr() in by_ptr}
        if not nesterov or any(torch.count_nonzero(momentum[i]).item() for i in tracked):
            raise ValueError("Expected the first Nesterov update with zero optimizer history")
        original_ns = muon.zeropower_via_newtonschulz5
        found = set()

        def track_packed_input(packed):
            # Match the actual matrix after foreach momentum and before BF16 conversion/padding removal.
            slots = {}
            for i, name in tracked.items():
                rows = grad[i].shape[0]
                if name in found or rows > packed.shape[1] or grad[i].numel() // rows != packed.shape[2]:
                    continue
                proposal = torch._foreach_mul([momentum[i]], beta)
                torch._foreach_add_(proposal, [grad[i]], alpha=1-beta)
                target = proposal[0].reshape(rows, -1)
                matches = [slot for slot, m in enumerate(packed) if torch.equal(m[:rows], target)]
                if not matches:
                    continue
                if len(matches) != 1:
                    raise ValueError("Ambiguous reference matrix")
                slot = matches[0]
                slots[name] = (slot, rows)
                matrix = packed[slot, :rows].reshape_as(grad[i])
                save_array(arrays, name + ".nesterov", matrix)
                save_array(arrays, name + ".bf16_input", matrix.bfloat16().float())
                found.add(name)
            actual = original_ns(packed)
            if slots:
                x = packed.bfloat16()
                denom = x.norm(dim=(-2, -1), keepdim=True) + 1e-7
                x /= denom
                for name, (i, rows) in slots.items():
                    save_array(arrays, name + ".ns_norm", denom[i].float())
                    save_array(arrays, name + ".normalized", x[i, :rows].float())
                flip = x.size(-2) > x.size(-1)
                if flip:
                    x = x.transpose(-2, -1)
                for iteration in range(1, 6):
                    gram = x @ x.transpose(-2, -1)
                    poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                    x = torch.baddbmm(x, poly, x, beta=3.4445)
                    for name, (i, rows) in slots.items():
                        for label, tensor in (("gram", gram), ("polynomial", poly), ("iterate", x)):
                            part = tensor[i]
                            if label == "iterate":
                                part = part[:, :rows] if flip else part[:rows]
                            elif not flip:
                                part = part[:rows, :rows]
                            save_array(arrays, f"{name}.{iteration}.{label}", part.float())
                if not torch.equal(x.transpose(-2,-1) if flip else x, actual):
                    raise ValueError("Intermediate replay diverged from the actual reference kernel")
            return actual

        with patch.object(muon, "zeropower_via_newtonschulz5", track_packed_input):
            updates = muon_update(grad, momentum, beta=beta, nesterov=nesterov)
        if found != set(tracked.values()):
            raise ValueError("Reference kernel was not observed for both target matrices")
        for i, name in tracked.items():
            save_array(arrays, name + ".momentum", momentum[i])
            save_array(arrays, name + ".direction", updates[i])
        return updates

    with (patch.object(check_tp_epoch, "torch_model", track_model),
          patch.object(torch.nn.utils, "clip_grad_norm_", track_clip),
          patch.object(muon, "muon_update", track_muon)):
        record = train_step(args, "pytorch")
    with np.load(args.out / "pytorch-1.npz") as captured:
        for k in HEADS:
            np.testing.assert_array_equal(captured["gradient." + k], arrays[k + ".raw"])
            arrays[k + ".update"] = captured["update." + k]
    np.savez(args.out / "heads.npz", **arrays)
    (args.out / "reference.json").write_text(json.dumps(record))


def native_update(args, reference, official, mode):
    import jittor as jt
    import optimizer
    from model import YOLOE26

    jt.flags.use_cuda = 0
    model = YOLOE26(args.init, "TP", checkpoint=args.weights)
    opt = optimizer.Optimizer(model, epochs=1, batch=4, batches=1, smoke=True)
    params = model.trainable
    inputs, digest = {}, hashlib.sha256()
    wide_squared = 0.
    for name in sorted(params):
        g = official["gradient." + name]
        tensor = jt.array(g).reshape(params[name].shape).stop_grad()
        np.testing.assert_array_equal(tensor.numpy().reshape(g.shape), g)
        update_digest(digest, {name: g})
        inputs[name] = tensor
        wide = g.astype("float64").ravel()
        wide_squared += np.vdot(wide, wide)
    with np.load(args.weights) as initial:
        start = {k: initial[k] for k in HEADS}
    for k in HEADS:
        np.testing.assert_array_equal(params[k].numpy(), start[k])
        if np.any(opt.vel[k].numpy()) or np.any(opt.second[k].numpy()):
            raise ValueError("Native optimizer history was nonzero before step one")

    def inject(loss, requested):
        if len(requested) != len(params) or not all(p is q for p, q in zip(requested, params.values())):
            raise ValueError("Gradient injection parameter order mismatch")
        return [inputs[k] for k in params]

    # Observe locals at the production optimizer's call to orthogonal(); avoid extra
    # materialization before the step, which can change Jittor's CPU fusion.
    raw_orthogonal = optimizer.orthogonal
    backward = optimizer.Optimizer.backward.__code__
    values, flips = {}, {}
    clip_calls = []
    original_minimum = jt.Var.minimum

    def share_coefficient(value, other, *pos, **kw):
        if sys._getframe(1).f_code is backward and isinstance(other, (int, float)) and other == 1.:
            clip_calls.append(True)
            return jt.array(np.float32(reference["coefficient"].item()))
        return original_minimum(value, other, *pos, **kw)

    def capture(u, transpose=None):
        frame = sys._getframe(1)
        if frame.f_code is not backward:
            raise ValueError("Unexpected orthogonalization call site")
        loc = frame.f_locals
        name = loc["k"]
        if name not in HEADS:
            return raw_orthogonal(u, transpose)
        supplied = jt.array(reference[name + ".nesterov"]) if mode == "shared_matrix" else u
        flips[name] = transpose
        direction = raw_orthogonal(supplied, transpose)
        values["norm"], values["coefficient"] = loc["norm"], loc["clip"]
        for label, value in (("raw", inputs[name]), ("clipped", loc["grad"]), ("momentum", opt.vel[name]),
                             ("nesterov", supplied), ("direction", direction)):
            values[name + "." + label] = value
        return direction

    with ExitStack() as stack:
        stack.enter_context(patch.object(jt, "grad", inject))
        if mode != "unobserved":
            stack.enter_context(patch.object(optimizer, "orthogonal", capture))
        if mode == "shared_coefficient":
            stack.enter_context(patch.object(jt.Var, "minimum", share_coefficient))
        opt.backward(jt.array(0.), 0, 0)
    if opt.steps != 1 or (mode == "shared_coefficient" and len(clip_calls) != 1):
        raise ValueError("Optimizer intervention did not execute exactly once")
    arrays = {k: v.numpy().copy() for k,v in values.items()}
    for name in HEADS:
        arrays[name + ".update"] = params[name].numpy() - start[name]
        if mode != "unobserved":
            u = values[name + ".nesterov"]
            bf = optimizer.rounded_bfloat16
            rounded = bf(u)
            arrays[name + ".bf16_input"] = rounded.numpy()
            x = rounded.reshape(u.shape[0], -1)
            denom = optimizer.muon_denominator(x)
            x = bf(x / denom)
            arrays[name + ".ns_norm"] = denom.numpy()
            arrays[name + ".normalized"] = x.numpy()
            if flips[name]:
                x = x.transpose(0, 1)
            for iteration in range(1, 6):
                a = bf(x @ x.transpose(0, 1))
                b = bf(-4.775 * a + 2.0315 * (a @ a))
                x = bf(3.4445 * x + b @ x)
                for label, tensor in (("gram", a), ("polynomial", b), ("iterate", x)):
                    arrays[f"{name}.{iteration}.{label}"] = tensor.numpy().copy()
            last = x.transpose(0, 1) if flips[name] else x
            scale = max(1., u.shape[-2] / u.shape[-1]) ** .5
            np.testing.assert_array_equal((last.reshape(u.shape) * scale).numpy(), arrays[name + ".direction"])
    return arrays, digest.hexdigest(), float(np.sqrt(wide_squared))


def native_report(args):
    meta = json.loads((args.out / "reference.json").read_bytes())
    report = dict(reference=meta, checkpoint_sha256=sha(args.weights),
                  absolute_relative_rms_limits=[1e-7, .01], heads=list(HEADS), controls={})
    with np.load(args.out / "heads.npz") as reference, np.load(args.out / "pytorch-1.npz") as official:
        baseline, digest, wide_norm = native_update(args, reference, official, "unobserved")
        report.update(fixed_gradients_sha256=digest, norm_float64=wide_norm)
        for mode in ("fixed_gradient", "shared_coefficient", "shared_matrix"):
            values, actual_digest, _ = native_update(args, reference, official, mode)
            if actual_digest != digest:
                raise ValueError("Different fixed gradient set")
            if mode == "fixed_gradient":
                for name in HEADS:
                    np.testing.assert_array_equal(values[name + ".update"], baseline[name + ".update"])
            scalars = {}
            for key in ("norm", "coefficient"):
                r, v = reference[key].item(), values[key].item()
                scalars[key] = dict(pytorch=r, jittor=v, **compare(np.asarray(v), np.asarray(r)))
            layers = {}
            for name in HEADS:
                stages = {s: compare(values[name + "." + s], reference[name + "." + s]) for s in STAGES}
                prefix = {s: stages[s] for s in ("raw", "clipped", "momentum", "nesterov")}
                kernel = {s: compare(values[name + "." + s], reference[name + "." + s])
                          for s in ("ns_norm", "normalized")}
                for i in range(1, 6):
                    for op in ("gram", "polynomial", "iterate"):
                        s = f"{i}.{op}"
                        kernel[s] = compare(values[name + "." + s], reference[name + "." + s])
                timeline = {**prefix, "bf16_input": stages["bf16_input"], **kernel,
                            "direction": stages["direction"], "update": stages["update"]}
                layers[name] = dict(shape=list(values[name + ".raw"].shape), stages=stages,
                                    first_unequal_tensor=next((s for s in stages if stages[s]["different"]), None),
                                    first_over_before_kernel=next((s for s in prefix if not prefix[s]["passed"]), None),
                                    kernel_stages=kernel,
                                    first_over_in_kernel=next((s for s in kernel if not kernel[s]["passed"]), None),
                                    first_over_observed=next((s for s, v in timeline.items() if not v["passed"]), None))
            report["controls"][mode] = dict(clip=scalars, layers=layers)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("init", "weights", "replay", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--jittor-python", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worker", choices=("pytorch", "jittor"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        (pytorch_reference if args.worker == "pytorch" else native_report)(args)
    else:
        if args.report.exists():
            parser.error("--report must name a new file")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tp26-muon-heads-") as folder:
            for engine, python in (("pytorch", sys.executable), ("jittor", args.jittor_python)):
                subprocess.run([python, "-m", "audits.muon_head_inputs", *sys.argv[1:],
                                "--worker", engine, "--out", folder], check=True)
