"""Original-resolution COCO mask AP for exactly the same saved predictions."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils import ops



def image_predictions(validator, gt, cache, device, image_id):
    with np.load(cache / f"{image_id:012d}.npz", allow_pickle=False) as arrays:
        rows = torch.as_tensor(arrays["rows"], device=device)
        proto = torch.as_tensor(arrays["proto"], device=device)
    rows = rows[rows[:, 4] > .001][:300]
    h, w = gt.imgs[image_id]["height"], gt.imgs[image_id]["width"]
    gain = 640 / max(h, w)
    nh, nw = min(640, math.ceil(h*gain)), min(640, math.ceil(w*gain))
    px, py = (640-nw)//2, (640-nh)//2
    ratio_pad = ((nh/h, nw/w), (px, py))
    validator.jdict = []
    for chunk in rows.split(16):
        if len(chunk) == 0:
            continue
        masks = ops.process_mask_native(proto, chunk[:, 6:], chunk[:, :4], (640, 640))
        masks = ops.scale_masks(masks[None], (h, w), ratio_pad=ratio_pad)[0].byte()
        boxes = chunk[:, :4].clone()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - px) / (nw/w)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - py) / (nh/h)
        validator.pred_to_json(dict(masks=masks, bboxes=boxes, cls=chunk[:, 5], conf=chunk[:, 4]),
                               {"im_file": f"{image_id:012d}.jpg"})
    for detection in validator.jdict:
        del detection["bbox"]  # Let COCO compute area from the predicted mask.
    return validator.jdict


def score(gt, cache, device, engine, ids):
    cats = sorted(gt.getCatIds())
    validator = SegmentationValidator(save_dir=cache, args=dict(plots=False))
    validator.class_map = cats
    sums = np.zeros(3)
    counts = np.zeros(3, dtype=int)
    detections = 0
    # Per-category accumulation is independent in COCOeval. Spool by group to
    # bound RAM without changing detection ordering, ignore rules, or maxDets.
    with tempfile.TemporaryDirectory() as tmp:
        groups = [cats[start:start + 5] for start in range(0, len(cats), 5)]
        paths = [Path(tmp)/f"{i}.jsonl" for i in range(len(groups))]
        with contextlib.ExitStack() as handles:
            outputs = {}
            for group, path in zip(groups, paths):
                handle = handles.enter_context(path.open("w"))
                outputs.update(dict.fromkeys(group, handle))
            for i, image_id in enumerate(ids, 1):
                for d in image_predictions(validator, gt, cache / engine, device, image_id):
                    outputs[d["category_id"]].write(json.dumps(d, separators=(",", ":")) + "\n")
                    detections += 1
                if i % 500 == 0:
                    print(f"COCO RLE {engine} {i}/{len(ids)}", flush=True)
        for group, path in zip(groups, paths):
            with path.open() as f:
                rows = [json.loads(line) for line in f]
            with contextlib.redirect_stdout(io.StringIO()):
                if rows:
                    dt = gt.loadRes(rows)
                else:
                    dt = COCO()
                    dt.dataset = dict(images=gt.dataset["images"], categories=gt.dataset["categories"], annotations=[])
                    dt.createIndex()
                ev = COCOeval(gt, dt, "segm")
                ev.params.imgIds = ids
                ev.params.catIds = group
                ev.params.areaRng = [ev.params.areaRng[0]]
                ev.params.areaRngLbl = ["all"]
                ev.params.maxDets = [100]
                ev.evaluate()
                ev.accumulate()
            p = ev.eval["precision"][:, :, :, 0, 0]
            for i, values in enumerate((p, p[0], p[5])):
                valid = values[values > -1]
                sums[i] += valid.sum()
                counts[i] += len(valid)
            del ev, dt, rows
    return dict(detections=detections, **dict(zip(("AP", "AP50", "AP75"), 100*sums/counts)))


def coco_scores(annotation, cache, device, ids, engines):
    gt = COCO(str(annotation))
    if not set(ids).issubset(gt.imgs):
        raise ValueError("COCO annotations do not cover the validation split")
    return {engine: score(gt, cache, device, engine, ids) for engine in engines}
