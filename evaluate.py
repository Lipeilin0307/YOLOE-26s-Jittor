"""Validate a released COCO 20k checkpoint directly on a prepared COCO split."""
import argparse
import json
from pathlib import Path

import cv2
import jittor as jt
import numpy as np

from fetch_weights import ASSETS, PRESETS, ROOT, fetch
from native_data import NativeWorker, SEG_MASK_RATIO
from train import STAGES, YOLOE26, evaluate, stage_config


def run(args):
    jt.flags.use_cuda = int(args.device == "cuda")
    for key in PRESETS[args.stage]:
        fetch(key, check=True)
    cfg = stage_config(args, args.stage)
    parent = None if args.stage == "TP" else ROOT / ASSETS["TP"]["path"]
    model = YOLOE26(ROOT / "init", args.stage, parent=parent, checkpoint=ROOT / ASSETS[args.stage]["path"])
    worker = NativeWorker(cfg)
    try:
        metrics = {"best": evaluate(model, worker, cfg)}
        if args.stage == "PF":
            metrics["coco80"] = evaluate(model, worker, cfg, vocab=True)
    finally:
        worker.close()
    result = {"stage": args.stage, "images": cfg["nval"], "size": cfg["size"],
              "val_sha256": cfg["val_sha"], "weights_sha256": ASSETS[args.stage]["sha256"], "metrics": metrics}
    if args.stage == "SEG":
        result["mask_settings"] = dict(overlap_mask=False, mask_ratio=SEG_MASK_RATIO)
        result["scoring_versions"] = dict(opencv=cv2.__version__, numpy=np.__version__)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int)
    args = p.parse_args()
    args.out = Path(".")
    print(json.dumps(run(args), indent=2, allow_nan=False))
