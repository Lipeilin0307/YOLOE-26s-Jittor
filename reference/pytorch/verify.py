"""Reload and validate a four-stage training run or an individual SEG checkpoint."""
import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.yoloe.val import YOLOEDetectValidator, YOLOESegValidator
from ultralytics.nn.tasks import load_checkpoint

from train import STAGES, sha256


def validate_checkpoint(args, stage, variant, path, run, data, n_val, train_args):
    task = "segment" if stage == "SEG" else "detect"
    cls = (DetectionValidator if stage == "PF" else
           YOLOESegValidator if stage == "SEG" else YOLOEDetectValidator)
    options = dict(data=str(data / f"{task}.yaml"), model=str(path), task=task,
                   imgsz=train_args["imgsz"], batch=args.batch, workers=0, device=args.device,
                   nms=False, rect=False, verbose=False, plots=False, save_json=False,
                   single_cls=stage == "PF" and variant == "best")
    if stage == "SEG":
        # Older runs can omit these fields. YOLOETrainer uses independent instance masks.
        options.update(overlap_mask=train_args.get("overlap_mask", False),
                       mask_ratio=train_args.get("mask_ratio", 4))
    validator = cls(save_dir=run, args=options)
    kwargs = {"load_vp": True, "refer_data": str(data / "reference.yaml")} if stage == "VP" else {}
    result = validator(model=str(path), **kwargs)
    metrics = {k: float(v) for k, v in result.items() if k.startswith("metrics/")}
    required_ap = "metrics/mAP50-95(M)" if stage == "SEG" else "metrics/mAP50-95(B)"
    if validator.seen != n_val or required_ap not in metrics or not all(map(math.isfinite, metrics.values())):
        raise RuntimeError(f"Incomplete saved-model validation: {stage}/{variant}")
    check = dict(images=validator.seen, metrics=metrics)
    if stage == "SEG":
        check["size"] = validator.args.imgsz
        check["mask_settings"] = dict(overlap_mask=validator.args.overlap_mask, mask_ratio=validator.args.mask_ratio)
        check["scoring_versions"] = dict(opencv=cv2.__version__, numpy=np.__version__)
    return check


def verify_training_run(args, data, out, assets, n_val):
    stages = {}
    for stage in STAGES:
        run = out / stage
        record = json.loads((run / "verified.json").read_text())
        best = run / "weights/best.pt"
        parent = assets / "yolo26s-objv1-150.pt" if stage == "TP" else out / "TP/weights/best.pt"
        if sha256(best) != record["best_sha256"] or sha256(parent) != record["input_sha256"]:
            raise ValueError(f"Checkpoint identity mismatch: {stage}")
        last, ckpt = load_checkpoint(run / "weights/last.pt", device="cpu")
        if not all(p.isfinite().all() for p in last.parameters()):
            raise FloatingPointError(f"Invalid last.pt: {stage}")
        train_args = {**ckpt.get("train_args", {}), **yaml.safe_load((run / "args.yaml").read_text())}
        del last, ckpt
        variants = [("best", best)]
        if stage == "PF":
            vocab = run / "weights/prompt-free-coco80.pt"
            if sha256(vocab) != record["vocabulary_sha256"]:
                raise ValueError("PF vocabulary checkpoint identity mismatch")
            variants.append(("coco80", vocab))
        checks = {}
        for variant, path in variants:
            checks[variant] = validate_checkpoint(args, stage, variant, path, run, data, n_val, train_args)
            checks[variant]["weights"] = str(path.relative_to(out))
        stages[stage] = dict(epochs=record["epochs"], optimizer_steps=record["optimizer_steps"],
            changed_tensors=len(record["changed_parameters"]), train_seconds_including_validation=record["elapsed_seconds"],
            train_losses=record["train_losses"], initial_sha256=record["input_sha256"],
            best_sha256=record["best_sha256"], standalone_validation=checks)
    return stages


def evaluate(args):
    data, out, assets = (p.resolve() for p in (args.data, args.out, args.assets))
    weights = getattr(args, "seg_weights", None)
    if weights is not None:
        weights = weights.resolve()
    os.chdir(assets)
    split = json.loads((data / "split.json").read_text())
    n_val = split["splits"]["val"]["images"]
    if weights:
        out.mkdir(parents=True, exist_ok=True)
        model, ckpt = load_checkpoint(weights, device="cpu")
        train_args = ckpt["train_args"]
        del model, ckpt
        check = validate_checkpoint(args, "SEG", "best", weights, out, data, n_val, train_args)
        check["weights"] = weights.name
        stages = {"SEG": dict(best_sha256=sha256(weights), standalone_validation={"best": check})}
        path = out / "seg-summary.json"
    else:
        stages = verify_training_run(args, data, out, assets, n_val)
        path = out / "summary.json"
    summary = dict(ultralytics=ultralytics.__version__, torch=torch.__version__,
                   device=(torch.cuda.get_device_name(int(args.device)) if args.device != "cpu" else "CPU"),
                   split=split, stages=stages)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, path)
    print(f"Validated {', '.join(stages)}. Summary at {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "assets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seg-weights", type=Path, help="Validate one saved SEG checkpoint using its training settings")
    evaluate(parser.parse_args())
