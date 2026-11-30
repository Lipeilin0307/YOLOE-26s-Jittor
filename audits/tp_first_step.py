"""Isolate the first 26s TP loss and update differences on the migration audit's actual batch."""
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
from audits.tp_migration import compare_tensors
from check_tp_epoch import sha


BRANCHES = ("one2many", "one2one")


def train_step(args, engine):
    # Reuse the audited training path. The controls need only its first training batch.
    reader = worker.batches
    with np.load(args.init / "det.npz") as weights:
        shapes = {k: weights[k].shape for k in weights if not k.endswith("num_batches_tracked")}
    hashes = []
    args.engine, args.steps, args.model = engine, 1, "26s"
    run = worker.torch_run if engine == "pytorch" else worker.jittor_run
    with patch.object(worker, "batches", lambda root, split: reader(root, split) if split == "train" else ()):
        meta = run(args, shapes, hashes, None)
    return dict(meta, batch_sha256=hashes[0])


def capture_reference(args):
    import torch
    from ultralytics.optim import muon
    from ultralytics.utils.loss import E2ELoss

    captured, ns_by_grad, direction_by_grad = {}, {}, {}
    constructor, muon_update, save = E2ELoss.__init__, muon.muon_update, worker.save_step

    def install_hooks(criterion, *values, **kwargs):
        constructor(criterion, *values, **kwargs)
        for name in BRANCHES:
            branch = getattr(criterion, name)
            if branch.class_weights is not None or branch.hyp.cls != .5:
                raise ValueError("Unexpected classification weighting")

            def targets(module, inputs, output, key=name):
                captured[key + ".gtboxes"] = worker.array(output[1]).copy()

            def bce(module, inputs, output, key=name):
                logits, target = inputs
                captured[key + ".logits"] = worker.array(logits).copy()
                captured[key + ".target"] = worker.array(target).copy()
                captured[key + ".bce"] = worker.array(output).copy()
                captured[key + ".loss"] = np.asarray((output.sum() / target.sum().clamp(min=1) * .5).item())

            branch.assigner.register_forward_hook(targets)
            branch.bce.register_forward_hook(bce)

    def muon_capture(grad, momentum, beta, nesterov):
        result = muon_update(grad, momentum, beta=beta, nesterov=nesterov)
        # Reproduce Ultralytics' two actual foreach operations on the just-updated buffers.
        if not nesterov:
            raise ValueError("Expected the Nesterov MuSGD groups")
        ns = torch._foreach_mul(momentum, beta)
        torch._foreach_add_(ns, grad, alpha=1 - beta)
        for g, x, direction in zip(grad, ns, result):
            ns_by_grad[g.data_ptr()] = worker.array(x).copy()
            direction_by_grad[g.data_ptr()] = worker.array(direction).copy()
        return result

    def save_reference(args, step, outputs, loss, terms, grads, params, previous, shapes):
        save(args, step, outputs, loss, terms, grads, params, previous, shapes)
        for name, param in params.items():
            ptr = param.grad.data_ptr()
            if ptr in ns_by_grad:
                captured["ns." + name] = ns_by_grad.pop(ptr)
                captured["direction." + name] = direction_by_grad.pop(ptr)
        if ns_by_grad or direction_by_grad:
            raise ValueError("Could not map all Muon directions to model parameters")
        for name in BRANCHES:
            np.testing.assert_array_equal(captured[name + ".logits"],
                                          worker.array(outputs[name]["scores"]).transpose(0, 2, 1))
        np.testing.assert_allclose(captured["one2one.loss"], terms["cls_loss"].item(), rtol=2e-7)
        np.savez(args.out / "controls.npz", **captured)

    with (patch.object(E2ELoss, "__init__", install_hooks),
          patch.object(muon, "muon_update", muon_capture),
          patch.object(worker, "save_step", save_reference)):
        return train_step(args, "pytorch")


def classification(batch, official, control, native, name):
    import jittor as jt
    import objective

    logits = control[name + ".logits"]  # official layout: image, anchor, class
    targets = control[name + ".target"]
    b, a, c = np.nonzero(targets)
    weights = targets[b, a, c]
    gt = control[name + ".gtboxes"][b, a]
    assignment = (b.astype("int32"), a.astype("int32"), np.arange(len(b), dtype="int32"),
                  c.astype("int32"), weights, gt)
    dense = np.zeros_like(targets)
    dense[b, a, c] = weights
    np.testing.assert_array_equal(dense, targets)
    step = {"scores": jt.array(np.ascontiguousarray(logits.transpose(0, 2, 1))),
            "boxes": jt.array(official[f"forward.{name}.boxes"])}
    with patch.object(objective, "match", return_value=assignment):
        _, terms = objective.branch_loss(step, batch, "TP", name == "one2one")
        fixed = terms["cls"].item()
    _, own_terms = objective.branch_loss(step, batch, "TP", name == "one2one")
    native_rec = {key: jt.array(native[f"forward.{name}.{key}"]) for key in ("boxes", "scores")}
    _, native_terms = objective.branch_loss(native_rec, batch, "TP", name == "one2one")
    x, y = logits.astype("float64"), targets.astype("float64")
    scale = .5 / max(1., y.sum())
    math_bce = np.logaddexp(0., x) - x * y
    pt_elem = control[name + ".bce"]
    # Change only the two scalar reductions in the sparse native BCE. The elements,
    # positive products, target normalization and classification gain stay in FP32.
    soft = objective.softplus(step["scores"])
    sparse = step["scores"][jt.array(b.astype("int32")), jt.array(c.astype("int32")),
                            jt.array(a.astype("int32"))] * jt.array(weights)
    native_wide = ((soft.float64().sum() - sparse.float64().sum()) *
                   (.5 / max(float(weights.sum()), 1.))).item()
    # Recreate the FP32 subtractive formulation; compare with captured per-element PyTorch values.
    log_sigmoid = np.minimum(logits, 0.) - np.log1p(np.exp(-np.abs(logits)))
    subtractive = (1. - targets) * logits - log_sigmoid
    low = (y == 0.) & (x < -8.)
    error = (math_bce - pt_elem) * scale
    return dict(logits_shape=list(x.shape), positives=len(b), target_weight_sum=float(y.sum()),
                logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest(),
                targets_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
                pytorch=control[name + ".loss"].item(), jittor_fixed_logits_and_targets=fixed,
                jittor_fixed_logits_own_assignment=own_terms["cls"].item(),
                jittor_own_logits_and_assignment=native_terms["cls"].item(),
                stable_fp64=float(math_bce.sum() * scale), native_wide_reductions=native_wide,
                subtractive_fp32=float(subtractive.sum(dtype="float64") * scale),
                reference_bce_vs_subtractive_max_abs=float(np.max(np.abs(pt_elem - subtractive))),
                low_negative_entries=int(low.sum()), low_negative_bce_rounded_to_zero=int(np.sum(low & (pt_elem == 0))),
                low_negative_signed_gap=float(error[low].sum()), all_entries_signed_gap=float(error.sum()))


def fixed_update(args, official, control, mode):
    import jittor as jt
    import optimizer
    from model import YOLOE26

    model = YOLOE26(args.init, "TP", checkpoint=args.weights)
    opt = optimizer.Optimizer(model, epochs=1, batch=4, batches=1, smoke=True)
    params = model.trainable
    previous = worker.snapshot(params)
    grads = [jt.array(official["gradient." + key]).reshape(p.shape).stop_grad() for key, p in params.items()]
    for key, val in zip(params, grads):
        np.testing.assert_array_equal(official["gradient." + key].ravel(), val.numpy().ravel())
    group_fn, ns_fn = optimizer.parameter_group, optimizer.orthogonal
    current, used = [], set()

    def param_group(name, *values):
        current[:] = [name]
        return group_fn(name, *values)

    def orthogonal(grad, transpose=None):
        key = current[0]
        if key in used or tuple(grad.shape) != control["ns." + key].shape:
            raise ValueError(f"Unexpected Muon input: {key}")
        used.add(key)
        if mode == "reference_direction":
            return jt.array(control["direction." + key])
        return ns_fn(jt.array(control["ns." + key]), transpose)

    def fixed_grad(loss, requested):
        if len(requested) != len(params) or not all(a is b for a, b in zip(requested, params.values())):
            raise ValueError("Gradient injection parameter order mismatch")
        return grads

    with ExitStack() as stack:
        stack.enter_context(patch.object(jt, "grad", fixed_grad))
        if mode != "fixed_gradient":
            stack.enter_context(patch.object(optimizer, "parameter_group", param_group))
            stack.enter_context(patch.object(optimizer, "orthogonal", orthogonal))
        opt.backward(jt.array(0.), 0, 0)
    directions = {k.removeprefix("ns.") for k in control.files if k.startswith("ns.")}
    if opt.steps != 1 or (mode != "fixed_gradient" and used != directions):
        raise ValueError("Incomplete optimizer intervention")
    updates = {}
    with np.load(args.weights) as initial:
        for key, p in params.items():
            np.testing.assert_array_equal(previous[key].ravel(), initial[key].ravel())
            shape = official["update." + key].shape
            updates["update." + key] = worker.logical_shape(worker.array(p) - previous[key], shape)
    path = args.out / "update.npz"
    np.savez(path, **updates)
    with np.load(path) as candidate:
        return compare_tensors(official, candidate, "update", 1)


def native_controls(args):
    import jittor as jt
    jt.flags.use_cuda = 0
    own = train_step(args, "jittor")
    reference = json.loads((args.out / "reference.json").read_bytes())
    for key in ("batch_sha256", "state_sha256", "trainable"):
        if own[key] != reference[key]:
            raise ValueError(f"Different initial conditions: {key}")
    result = dict(reference=reference, native=own, weights_sha256=sha(args.weights),
                  analysis="CPU, same 26s TP checkpoint, first 4 x 320px images, zero optimizer history.")
    batch = next(worker.batches(args.replay, "train"))
    with (np.load(args.out / "pytorch-1.npz") as official,
          np.load(args.out / "controls.npz") as control,
          np.load(args.out / "jittor-1.npz") as native):
        result["classification"] = {name: classification(batch, official, control, native, name) for name in BRANCHES}
        result["baseline_gradient"] = compare_tensors(official, native, "gradient", 1)
        steps = {"own": compare_tensors(official, native, "update", 1)}
        for mode in ("fixed_gradient", "reference_ns_input", "reference_direction"):
            steps[mode] = fixed_update(args, official, control, mode)
            print(mode, steps[mode]["rel_l2"], flush=True)
        result["parameter_update"] = steps
        result["muon_tensors"] = sum(k.startswith("ns.") for k in control.files)
        loss = result["classification"]["one2one"]
        np.testing.assert_allclose(loss["jittor_own_logits_and_assignment"], native["loss.cls"].item(), atol=1e-5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "weights", "replay"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--jittor-python", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worker", choices=("pytorch", "jittor"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker == "pytorch":
        ref = capture_reference(args)
        (args.out / "reference.json").write_text(json.dumps(ref))
        return
    if args.worker == "jittor":
        output = native_controls(args)
        args.report.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        return
    if args.report.exists():
        parser.error("--report must name a new file")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tp26-controls-") as temp:
        for engine, python in (("pytorch", sys.executable), ("jittor", args.jittor_python)):
            subprocess.run([python, "-m", "audits.tp_first_step", *sys.argv[1:],
                            "--worker", engine, "--out", temp], check=True)


if __name__ == "__main__":
    main()
