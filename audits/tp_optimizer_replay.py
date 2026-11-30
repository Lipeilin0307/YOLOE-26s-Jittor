"""Cross the two real CPU optimizers with saved pre-clipping TP gradient sequences."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from audits.tp_worker import array, logical_shape, snapshot, torch26_optimizer


def controls(args, working, env, official_command, official):
    from audits.tp_migration import LIMITS, compare_tensors
    repo = Path(__file__).resolve().parents[1]
    engines = {"pytorch": args.pytorch_python, "jittor": args.jittor_python}
    for engine, python in engines.items():
        for source in engines:
            command = [python, "-m", "audits.tp_optimizer_replay", "--engine", engine, "--source", source,
                       "--init", str(args.init26.resolve()), "--steps", str(args.steps),
                       "--threads", str(args.threads), "--out", str(working)]
            if args.weights26:
                command.extend(("--weights", str(args.weights26.resolve())))
            subprocess.run(command, cwd=repo, env=env, check=True)

    # Only change the official worker's CPU thread count. Preserve the original predictions and updates.
    alt = working / "other-threads"
    alt.mkdir()
    threads = 1 if args.threads != 1 else 2
    command = official_command.copy()
    command[command.index("--out") + 1] = str(alt)
    command[command.index("--threads") + 1] = str(threads)
    subprocess.run(command, cwd=repo, env=dict(env, OMP_NUM_THREADS=str(threads)), check=True)
    other = json.loads((alt / "pytorch.json").read_bytes())
    for key in ("state_sha256", "text_sha256", "train_hashes", "val_sha256", "trainable", "weights_sha256"):
        if other[key] != official[key]:
            raise ValueError(f"PyTorch thread control changed {key}")
    if other["evaluation"]["300"]["config"] != official["evaluation"]["300"]["config"]:
        raise ValueError("PyTorch thread control changed evaluation settings")

    def compare(left, right, step, stage="update"):
        with np.load(left) as a, np.load(right) as b:
            row = compare_tensors(a, b, stage, step)
        return {key: row[key] for key in ("step", "tensors", "passed", "failed_count", "rel_l2", "worst")}

    own, common, sensitivity, thread_trace = [], [], [], []
    for step in range(1, args.steps + 1):
        def output(stem):
            return working / f"{stem}-{step}.npz"
        for source in engines:
            row = compare(output(source), output(f"{source}-on-{source}"), step)
            own.append(dict(source=source, **row))
            row = compare(output(f"pytorch-on-{source}"), output(f"jittor-on-{source}"), step)
            common.append(dict(source=source, **row))
        sensitivity.append(compare(output("pytorch-on-pytorch"), output("pytorch-on-jittor"), step))
        thread_trace.append({stage: compare(output("pytorch"), alt / f"pytorch-{step}.npz", step, stage)
                             for stage in LIMITS})
    return dict(verified=all(r["rel_l2"] == 0 and r["passed"] for r in own) and all(r["passed"] for r in common),
                own_replay=own, same_gradients=common, pytorch_different_gradients=sensitivity,
                pytorch_threads=dict(baseline=args.threads, alternate=threads, trace=thread_trace,
                                     evaluation=other["evaluation"]["300"]))


def replay(args):
    with np.load(args.init / "det.npz") as init:
        shapes = {k: init[k].shape for k in init if not k.endswith("num_batches_tracked")}
    if args.engine == "pytorch":
        import torch
        torch.set_num_threads(args.threads)
        model, params, opt = torch26_optimizer(args, shapes)
    else:
        import jittor as jt
        from model import YOLOE26
        from optimizer import Optimizer
        jt.flags.use_cuda = 0
        model = YOLOE26(args.init, "TP", checkpoint=args.weights)
        params = model.trainable
        opt = Optimizer(model, epochs=1, batch=4, batches=args.steps, smoke=True)

    for step in range(1, args.steps + 1):
        previous = snapshot(params)
        with np.load(args.out / f"{args.source}-{step}.npz") as src:
            keys = {k.removeprefix("gradient.") for k in src if k.startswith("gradient.")}
            if keys != set(params):
                raise ValueError(f"Incomplete saved gradients for step {step}")
            grads = {k: src["gradient." + k] for k in params}
        if args.engine == "pytorch":
            for k, p in params.items():
                p.grad = torch.from_numpy(grads[k]).reshape(p.shape)
            torch.nn.utils.clip_grad_norm_(params.values(), 10., error_if_nonfinite=True)
            opt.step()
        else:
            fixed = [jt.array(grads[k]).reshape(p.shape).stop_grad() for k, p in params.items()]

            def fixed_grad(loss, requested):
                if len(requested) != len(fixed) or any(a is not b for a, b in zip(requested, params.values())):
                    raise ValueError("Unexpected gradient parameter order")
                return fixed

            with patch.object(jt, "grad", fixed_grad):
                opt.backward(jt.array(0.), 0, step - 1)
            if opt.steps != step:
                raise ValueError("Optimizer skipped a replay step")
        updates = {"update." + k: logical_shape(array(p) - previous[k], shapes[k]) for k, p in params.items()}
        np.savez(args.out / f"{args.engine}-on-{args.source}-{step}.npz", **updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("init", "out", "weights"):
        parser.add_argument("--" + key, type=Path, required=key != "weights")
    for key in ("engine", "source"):
        parser.add_argument("--" + key, choices=("pytorch", "jittor"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    replay(parser.parse_args())
