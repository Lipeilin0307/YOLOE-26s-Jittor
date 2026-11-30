"""Cross-load the two EMA checkpoints saved by check_tp_epoch.py on its original 200 validation images."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from check_tp_epoch import jittor_run, sha, torch_run


def torch_cross(args, temp):
    import torch
    state = torch.load(args.epoch_dir / "pytorch-ema.pt", map_location="cpu", weights_only=True)
    keys = {k for k in state if not k.endswith("num_batches_tracked")}
    np.savez(temp / "pytorch.npz", **{k: state[k].numpy() for k in sorted(keys)})
    with np.load(args.epoch_dir / "jittor-ema.npz") as src:
        if set(src) != keys:
            raise ValueError("The two EMA checkpoints have different parameter or buffer keys")
        for k in src:
            values = src[k]
            if values.shape != tuple(state[k].shape) and not (values.shape == (1,) and state[k].ndim == 0):
                raise ValueError(f"Checkpoint shape differs for {k}")
            state[k].copy_(torch.from_numpy(values).reshape_as(state[k]))
            np.testing.assert_array_equal(values.ravel(), state[k].numpy().ravel())
    torch.save(state, temp / "jittor.pt")
    return torch_run(args, temp / "jittor.pt")


def run(args):
    args.action = "validate"
    if args.native_worker:
        result = jittor_run(args, args.native_worker / "pytorch.npz")
        (args.native_worker / "metrics.json").write_text(json.dumps(result))
        return
    if args.report.exists():
        raise FileExistsError(args.report)
    manifest = json.loads((args.replay / "replay.json").read_bytes())
    records = {}
    for source, ext in (("pytorch", "pt"), ("jittor", "npz")):
        trained = json.loads((args.epoch_dir / f"{source}-train.json").read_bytes())
        val = json.loads((args.epoch_dir / f"{source}-val.json").read_bytes())
        digest = sha(args.epoch_dir / f"{source}-ema.{ext}")
        if trained["checkpoint_sha256"] != digest or val["checkpoint_sha256"] != digest:
            raise ValueError(f"Checkpoint differs from the training or validation record for {source}")
        if trained["replay"] != manifest or trained["init_sha256"] != sha(args.init / "det.npz") or (
                trained["raw_text_sha256"] != sha(args.init / "raw-text.npy")):
            raise ValueError(f"Replay or initialization differs for {source}")
        records[source] = dict(checkpoint_sha256=digest, metrics={source: val})
    with tempfile.TemporaryDirectory(prefix="tp-ema-") as folder:
        temp = Path(folder)
        records["jittor"]["metrics"]["pytorch"] = torch_cross(args, temp)
        subprocess.run([args.jittor_python, "-m", "audits.tp_epoch_reload", *sys.argv[1:],
                        "--native-worker", str(temp)], check=True)
        records["pytorch"]["metrics"]["jittor"] = json.loads((temp / "metrics.json").read_bytes())
    for row in records.values():
        for val in row["metrics"].values():
            if val["seen"] != 200 or not np.isfinite(list(val["metrics"].values())).all():
                raise ValueError("Incomplete cross-validation")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(dict(replay=manifest, by_training_engine=records), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("init", "replay", "epoch-dir", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--jittor-python", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--native-worker", type=Path, help=argparse.SUPPRESS)
    run(parser.parse_args())
