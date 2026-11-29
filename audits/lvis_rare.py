"""Re-score paired LVIS minival bbox predictions and explain the difference in APr."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from lvis import LVIS

from lvis_tp import ASSETS, PROTOCOL, digest, fixed_ap_in_batches, rank_predictions, read_json, save_json

ROOT = Path(__file__).resolve().parents[1]


def first_hits(ev, category_index, area):
    pointers = ev.eval["dt_pointers"][category_index][area]
    hits = {}
    for index, threshold in enumerate(ev.params.iou_thrs):
        tp, fp = pointers["tps"][index], pointers["fps"][index]
        accepted = np.flatnonzero(tp | fp)
        matches = np.flatnonzero(tp[accepted])
        hit = None
        if matches.size:
            rank = int(matches[0])
            detection = ev.lvis_dt.anns[int(pointers["dt_ids"][accepted[rank]])]
            hit = dict(first_tp_rank=rank + 1, score=detection["score"], image_id=detection["image_id"])
        hits[f"{threshold:.2f}"] = hit
    return hits


def measure(gt, path, ids):
    with np.load(path, allow_pickle=False) as cache:
        rows, counts, saved_ids = (cache[k] for k in ("rows", "counts", "ids"))
    if (not np.array_equal(ids, saved_ids) or counts.shape != ids.shape or
            not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0) or
            np.any(counts > PROTOCOL["max_det"]) or rows.shape != (counts.sum(), 6)):
        raise ValueError(f"{path}: expected full minival predictions in author list order")
    classes = rows[:, 5]
    if (not np.isfinite(rows).all() or np.any(classes != np.floor(classes)) or
            np.any((classes < 0) | (classes >= 1203)) or
            np.any((rows[:, 4] < 0) | (rows[:, 4] > 1))):
        raise ValueError(f"{path}: invalid bbox, score or zero-based class index")
    per_class, ranks = {}, {}

    def collect(ev):
        area = ev.params.area_rng_lbl.index("all")
        for k, cid in enumerate(ev.params.cat_ids):
            precision = ev.eval["precision"][:, :, k, area]
            valid = precision[precision > -1]
            if valid.size:
                per_class[cid] = float(valid.mean() * 100)
                if gt.cats[cid]["frequency"] == "r":
                    ranks[cid] = first_hits(ev, k, area)

    ranked, split, scores = rank_predictions(rows)
    metrics, _, _ = fixed_ap_in_batches(gt, ids, ranked, split, scores, rows,
                                         np.repeat(ids, counts), 16, on_batch=collect)
    return per_class, ranks, metrics


def run(args):
    for name in ("minival.txt", "minival.json"):
        if digest(args.assets_dir / name) != ASSETS[name]:
            raise ValueError(f"Unexpected LVIS benchmark file: {name}")
    gt = LVIS(str(args.assets_dir / "minival.json"))
    ids = np.array([int(Path(s).stem) for s in (args.assets_dir / "minival.txt").read_text().splitlines()])
    if len(ids) != 4809 or set(ids) != set(gt.imgs):
        raise ValueError("Image IDs differ between annotation and author list")
    paths = {"pytorch": args.pytorch, "jittor": args.jittor}
    hashes = {name: digest(path) for name, path in paths.items()}
    release_keys = {"pytorch": "original_pytorch", "jittor": "repaired_native_jittor"}
    provenance = {release_keys[k]: v for k, v in hashes.items()}
    if args.check_release:
        expected = read_json(ROOT / "verification/lvis-rare-minival.json")
        if provenance != expected["prediction_hashes"]:
            raise ValueError("Prediction hashes differ from the archived COCO 20k runs")
    measured = {k: measure(gt, p, ids) for k, p in paths.items()}
    p, j = measured["pytorch"][0], measured["jittor"][0]
    if p.keys() != j.keys():
        raise ValueError("Evaluable categories differ between engines")
    instances, positive_images = Counter(), defaultdict(set)
    for ann in gt.anns.values():
        if not ann.get("ignore", 0) and not ann.get("iscrowd", 0):
            cid = ann["category_id"]
            instances[cid] += 1
            positive_images[cid].add(ann["image_id"])
    groups = {}
    for freq in ("r", "c", "f"):
        cats = [cid for cid in sorted(p) if gt.cats[cid]["frequency"] == freq]
        difference = sum(j[cid] - p[cid] for cid in cats)
        groups[freq] = dict(evaluated=len(cats), population=sum(c["frequency"] == freq for c in gt.cats.values()),
                            pytorch_ap=float(np.mean([p[c] for c in cats])), jittor_ap=float(np.mean([j[c] for c in cats])),
                            delta=difference / len(cats), contribution_to_overall_AP=difference / len(p))
    rare = []
    for c in sorted(p):
        if gt.cats[c]["frequency"] == "r":
            rare.append(dict(id=c, category=gt.cats[c]["name"], frequency="r", gt_instances=instances[c],
                             gt_images=len(positive_images[c]), pytorch_ap=p[c], jittor_ap=j[c], delta=j[c]-p[c],
                             contribution_to_APr=(j[c]-p[c])/groups["r"]["evaluated"]))
    rare.sort(key=lambda row: row["delta"])
    cases = {}
    for row in rare[:5] + rare[-2:]:
        cid = row["id"]
        cases[row["category"]] = dict(gt_images=sorted(positive_images[cid]),
                                     **{k: measured[k][1][cid] for k in paths})
    for engine, (_, _, metrics) in measured.items():
        np.testing.assert_allclose(groups["r"][engine + "_ap"], metrics["APr"], rtol=0, atol=1e-9)
        if args.check_release:
            target = read_json(ROOT / "verification/lvis-coco20k-release.json")[release_keys[engine]]["lvis"]
            for key, value in target.items():
                np.testing.assert_allclose(metrics[key], value, rtol=0, atol=1e-9)
    summary = dict(metric="LVIS bbox Fixed AP, per-category cap 10000, AP in points (0-100)",
                   images=len(ids), evaluable_categories=len(p), frequency_groups=groups,
                   prediction_hashes=provenance, improved=sum(r["delta"] > 1e-8 for r in rare),
                   declined=sum(r["delta"] < -1e-8 for r in rare), tied=sum(abs(r["delta"]) <= 1e-8 for r in rare),
                   both_zero=sum(r["pytorch_ap"] == r["jittor_ap"] == 0 for r in rare), selected_cases=cases)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "lvis-rare-classes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rare[0])
        writer.writeheader()
        writer.writerows(rare)
    save_json(args.out / "lvis-rare-minival.json", summary)
    print(f"{len(ids)} images, {len(rare)} rare classes, Jittor minus PyTorch APr {groups['r']['delta']:+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets-dir", "pytorch", "jittor", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-release", action="store_true", help="Check the archived prediction hashes and scores")
    run(parser.parse_args())
