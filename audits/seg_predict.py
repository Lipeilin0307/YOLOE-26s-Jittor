"""Save lossless YOLOE-26s SEG outputs on a prepared, pinned 200- or 5,000-image split."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from fetch_weights import ROOT, digest
from lvis_tp import read_json, save_json
from native_data import CocoView


def validation_view(data):
    manifest = (data / "val.txt").read_text()
    count = len(manifest.splitlines())
    pinned = {200: "val200.txt", 5000: "val2017-5k.txt"}.get(count)
    if not pinned or manifest != (ROOT / "splits" / pinned).read_text():
        raise ValueError("Prepare the repository smoke or full COCO validation split first")
    sha = hashlib.sha256(manifest.encode()).hexdigest()
    cfg = dict(data=data, stage="SEG", size=640, batch=2, val_sha=sha)
    return CocoView(cfg, "val", False), sha


def sample(view, index):
    return view.format(view.get_image_and_label(index), False, False, (640, 640), "SEG", False)


def pytorch_model(args, names):
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.nn.text_model import MobileCLIPTS

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    model, _ = load_checkpoint(args.weights, device=device)
    model = model.float().eval()
    model.clip_model = MobileCLIPTS(device, weight=str(args.text_model))
    with torch.inference_mode():
        model.set_classes(names, model.get_text_pe(names, cache_clip_model=True))
        model.fuse(verbose=False)
    if not model.end2end:
        raise ValueError("Expected an end-to-end YOLOE SEG checkpoint")

    @torch.inference_mode()
    def forward(rgb):
        detections, prototypes = model(torch.as_tensor(rgb, device=device).float() / 255.)[0]
        return detections.cpu().numpy(), prototypes.cpu().numpy()

    return forward


def jittor_model(args):
    import jittor as jt
    from train import YOLOE26, detections, image_tensor

    jt.flags.use_cuda = int(args.device == "cuda")
    model = YOLOE26(args.init, "SEG", parent=args.tp_weights, checkpoint=args.weights)
    model.training = False
    with jt.no_grad():
        text = model.text(model.raw[:, :80]).sync()

    def forward(rgb):
        with jt.no_grad():
            output = model.forward(image_tensor({"img": rgb}), pe=text, retrieve=False, both=False)
            return detections(output["one2one"], 640, 640)

    return forward


def run(args):
    view, val_sha = validation_view(args.data)
    names = read_json(ROOT / "init/names.json")
    if isinstance(names, dict):
        names = [names[str(i)] for i in range(80)]
    if names != view.names:
        raise ValueError("COCO class names or ordering differ from the model vocabulary")
    destination = args.cache / args.engine
    if destination.exists():
        raise FileExistsError(f"Use the completed cache for scoring or choose a new --cache: {destination}")
    metadata = dict(engine=args.engine, weights_sha256=digest(args.weights), val_sha256=val_sha,
                    images=len(view), size=640, batch=2, device=args.device, opencv=cv2.__version__)
    if args.engine == "jittor":
        metadata["tp_sha256"] = digest(args.tp_weights)
        forward = jittor_model(args)
    else:
        metadata["encoder_sha256"] = digest(args.text_model)
        forward = pytorch_model(args, names)
    args.cache.mkdir(parents=True, exist_ok=True)
    stream = hashlib.sha256()
    with TemporaryDirectory(dir=args.cache) as tmp:
        folder = Path(tmp) / args.engine
        folder.mkdir()
        for start in range(0, len(view), 2):
            rgb = np.stack([sample(view, i)["img"] for i in range(start, min(start + 2, len(view)))])
            rows, protos = forward(rgb)
            if (rows.shape != (len(rgb), 300, 38) or protos.shape != (len(rgb), 32, 160, 160)
                    or rows.dtype != np.float32 or protos.dtype != np.float32
                    or not np.isfinite(rows).all() or not np.isfinite(protos).all()):
                raise ValueError(f"Unexpected SEG outputs at image {start}")
            for image, row, proto in zip(view.paths[start:start+2], rows, protos):
                np.savez(folder / (image.stem + ".npz"), rows=row, proto=proto)
                stream.update(image.name.encode() + row.tobytes() + proto.tobytes())
            if (start+2) % 100 == 0:
                print(f"{args.engine}: {start+2}/{len(view)}", flush=True)
        metadata["prediction_stream_sha256"] = stream.hexdigest()
        save_json(folder / "manifest.json", metadata)
        folder.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("pytorch", "jittor"), required=True)
    for option in ("data", "cache", "weights"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--init", type=Path, default=ROOT / "init")
    p.add_argument("--tp-weights", type=Path, default=ROOT / "weights/tp-coco20k.npz")
    p.add_argument("--text-model", type=Path, default=ROOT / "mobileclip2_b.ts")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())
