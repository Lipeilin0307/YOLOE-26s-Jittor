"""Cross-score each engine's frozen predictions with the native and Ultralytics evaluators."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils import ops
from ultralytics.utils.metrics import SegmentMetrics

from audits.seg_predict import sample, validation_view
from lvis_tp import read_json, save_json
from native_data import collate
from native_metrics import Evaluator


ENGINES = ("pytorch", "jittor")
MODES = ("reference_exclusive", "reference_independent", "reference_native_targets")


def prepare_targets(dataset, index, native, validator, mismatches, name):
    batches = {}
    for overlap in (True, False):
        dataset.transforms.transforms[-1].mask_overlap = overlap
        batches[overlap] = dataset.collate_fn([dataset[index]])
    for label, key in (("pixels", "img"), ("boxes", "bboxes"), ("classes", "cls"), ("masks", "masks")):
        a, b = native[key], batches[False][key].numpy()
        equal = a.shape == b.shape and (np.allclose(a, b, atol=2e-7, rtol=0) if key == "bboxes" else np.array_equal(a, b))
        if not equal:
            mismatches[label].append(name)
    removed = int(batches[False]["masks"].sum() - (batches[True]["masks"] != 0).sum())
    targets = {}
    for mode in MODES:
        overlap = mode == "reference_exclusive"
        batch = dict(batches[overlap])
        for key in ("cls", "bboxes", "batch_idx", "masks"):
            value = torch.from_numpy(native[key]) if mode == "reference_native_targets" else batch[key]
            batch[key] = value.to(validator.device)
        validator.args.overlap_mask = overlap
        targets[mode] = validator._prepare_batch(0, batch)
    return targets, removed


def score(args):
    view, sha = validation_view(args.data)
    meta = {e: read_json(args.cache / e / "manifest.json") for e in ENGINES}
    for e, record in meta.items():
        if (record["engine"], record["images"], record["val_sha256"], record["size"]) != (e, len(view), sha, 640):
            raise ValueError(f"Wrong SEG cache for {e} or different validation split")
    names = dict(enumerate(view.names))
    settings = get_cfg(overrides=dict(task="segment", imgsz=640, rect=False, conf=.001, nms=False,
                                      save_json=False, plots=False, workers=0, batch=8, mask_ratio=4))
    ds = build_yolo_dataset(settings, str(args.data / "segment/images/val"), 8, dict(names=names),
                            mode="val", rect=False, stride=32)
    indices = {Path(p).name: i for i, p in enumerate(ds.im_files)}
    if set(indices) != {p.name for p in view.paths}:
        raise ValueError("PyTorch dataset and native image manifest differ")
    val = SegmentationValidator(save_dir=args.out, args=vars(settings))
    val.device = torch.device(args.device)
    val.nc, val.end2end, val.process = len(names), True, ops.process_mask
    native = {e: Evaluator(False, True) for e in ENGINES}
    reference = {(e, m): SegmentMetrics(names=names) for e in ENGINES for m in MODES}
    streams = {e: hashlib.sha256() for e in ENGINES}
    mismatches = {k: [] for k in ("pixels", "boxes", "classes", "masks")}
    affected = lost_pixels = 0
    for index, image in enumerate(view.paths):
        batch = collate([sample(view, index)])
        targets, removed = prepare_targets(ds, indices[image.name], batch, val, mismatches, image.name)
        affected += int(removed != 0)
        lost_pixels += removed
        for e in ENGINES:
            with np.load(args.cache / e / (image.stem + ".npz"), allow_pickle=False) as z:
                rows, proto = z["rows"][None], z["proto"][None]
            streams[e].update(image.name.encode() + rows.tobytes() + proto.tobytes())
            native[e].update(batch, (rows, proto))
            pred = val.postprocess((torch.as_tensor(rows, device=val.device), torch.as_tensor(proto, device=val.device)))[0]
            for mode, gt in targets.items():
                truth = gt["cls"].cpu().numpy()
                matches = val._process_batch(pred, gt)
                reference[e, mode].update_stats(dict(**matches, conf=pred["conf"].cpu().numpy(),
                    pred_cls=pred["cls"].cpu().numpy(), target_cls=truth, target_img=np.unique(truth), im_name=image.name))
        if (index + 1) % 100 == 0:
            print(f"Cross-scored {index+1}/{len(view)}", flush=True)
    matrix = {"native_independent": {e: 100 * native[e].result()["metrics"]["metrics/mAP50-95(M)"] for e in ENGINES}}
    for mode in MODES:
        matrix[mode] = {}
        for e in ENGINES:
            evaluator = reference[e, mode]
            evaluator.process(plot=False)
            matrix[mode][e] = 100 * float(evaluator.results_dict["metrics/mAP50-95(M)"])
    for e in ENGINES:
        if streams[e].hexdigest() != meta[e]["prediction_stream_sha256"]:
            raise ValueError(f"The cached prediction stream changed for {e}")
    for row in matrix.values():
        row["delta"] = row["jittor"] - row["pytorch"]
    return dict(images=len(view), val_sha256=sha, size=640, scoring_opencv=cv2.__version__, predictions=meta,
                mask_ap_points=matrix, native_vs_reference_independent_mismatches=mismatches,
                images_with_overlap_pixel_loss=affected, instance_pixels_removed_at_mask_resolution=lost_pixels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "cache", "out"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--coco-annotation", type=Path, help="Also score original-resolution masks against instances_val2017.json")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        result = score(args)
        if args.coco_annotation:
            from audits.coco_masks import coco_scores
            ids = [int(Path(s).stem) for s in (args.data / "val.txt").read_text().splitlines()]
            result["cocoapi"] = coco_scores(args.coco_annotation, args.cache, args.device, ids, ENGINES)
    save_json(args.out / "seg-cross.json", result)
    print(result["mask_ap_points"])
