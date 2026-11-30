"""Isolated CPU backend for audits.tp_migration. Run the coordinator for normal use."""
import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from native_metrics import Evaluator
from yoloe11.training_replay import batches, update_digest


def array(value):
    return np.asarray(value.detach().numpy())


def snapshot(values):
    return {name: array(value).copy() for name, value in values.items()}


def state_digest(state, shapes):
    digest = hashlib.sha256()
    for name in sorted(shapes):
        update_digest(digest, {name: logical_shape(array(state[name]), shapes[name])})
    return digest.hexdigest()


def logical_shape(value, shape):
    # Jittor represents rank-zero PyTorch parameters with one element.
    if shape == () and value.shape == (1,):
        return value.reshape(())
    if value.shape != shape:
        raise ValueError(f"Expected {shape}, received {value.shape}")
    return value


def save_step(args, step, outputs, loss, terms, grads, params, previous, shapes):
    buffers = {"loss.total": np.asarray(loss.item())}
    for name, value in terms.items():
        buffers["loss." + name.removesuffix("_loss")] = np.asarray(value.item())
    branches = outputs if "one2one" in outputs else {"head": outputs}
    for name, head in branches.items():
        for field in ("boxes", "scores"):
            buffers[f"forward.{name}.{field}"] = array(head[field])
    if set(grads) != set(params):
        raise ValueError("Incomplete gradient capture")
    for name, param in params.items():
        buffers["gradient." + name] = logical_shape(grads[name], shapes[name])
        buffers["update." + name] = logical_shape(array(param) - previous[name], shapes[name])
    np.savez(args.out / f"{args.engine}-{step}.npz", **buffers)


class Scores:
    """Score alternate evaluation policies on exactly the same inference rows."""

    def __init__(self, caps, model):
        self.policies = {}
        for cap in caps:
            config = dict(max_det=cap, confidence=0.001, nms_iou=0.7 if model == "11s" else None)
            self.policies[cap] = (config, Evaluator(single=False, segment=False))
        self.predictions = hashlib.sha256()
        self.inputs = hashlib.sha256()

    def add(self, batch, predictions):
        if len(batch["img"]) != len(predictions):
            raise ValueError("Missing predictions for one or more images")
        update_digest(self.inputs, batch)
        for rows in predictions:
            if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
                raise ValueError("Malformed detection rows")
            update_digest(self.predictions, {"rows": rows})
        for config, evaluator in self.policies.values():
            capped = [r[r[:, 4] > config["confidence"]][:config["max_det"]] for r in predictions]
            evaluator.update(batch, capped)

    def results(self):
        output = {}
        for cap, (config, evaluator) in self.policies.items():
            scores = evaluator.result()
            metrics = scores["metrics"]
            output[str(cap)] = dict(config=config, images=scores["seen"],
                                    detections=sum(len(row[1]) for row in evaluator.rows),
                                    ap50=100 * metrics["metrics/mAP50(B)"],
                                    ap=100 * metrics["metrics/mAP50-95(B)"],
                                    predictions_sha256=self.predictions.hexdigest())
        return output


def torch26_optimizer(args, shapes):
    import torch
    from check_tp_epoch import torch_model
    from ultralytics.engine.trainer import BaseTrainer

    model = torch_model(args)
    if args.weights:
        with np.load(args.weights) as ckpt, torch.no_grad():
            if set(ckpt) != set(shapes):
                raise ValueError("26s checkpoint keys differ from the TP model")
            state = model.state_dict()
            for name in ckpt:
                state[name].copy_(torch.from_numpy(ckpt[name]).reshape(state[name].shape))
    BaseTrainer._model_train(SimpleNamespace(model=model, freeze_layer_names=["model.23.savpe."]))
    for name, param in model.named_parameters():
        param.requires_grad_(".savpe." not in name)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    opt = BaseTrainer.build_optimizer(SimpleNamespace(), model, name="MuSGD", lr=.00125,
                                      momentum=.9, decay=.0007)
    return model, params, opt


def torch_run(args, shapes, train_hashes, scores):
    import torch
    import ultralytics
    from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
    from ultralytics.utils.nms import non_max_suppression

    torch.manual_seed(20261121)
    torch.set_num_threads(args.threads)
    is26 = args.model == "26s"
    if is26:
        model, params, opt = torch26_optimizer(args, shapes)
        criterion = E2ELoss(model)
    else:
        from yoloe11.export import check_asset, DETECT_SHA
        from yoloe11.train_reference import read_model
        check_asset(args.assets / "yoloe-11s-seg.pt", DETECT_SHA)
        keys = {k for k in shapes if not k.endswith(("running_mean", "running_var"))}
        model, params = read_model(args.assets, keys)
        model.train()
        opt = torch.optim.SGD(params.values(), lr=.00005, momentum=.9)
        criterion = v8DetectionLoss(model)
    initial = state_digest(model.state_dict(), shapes)
    raw = torch.from_numpy(np.load(args.init / "raw-text.npy"))
    for step, batch in enumerate(islice(batches(args.replay, "train"), args.steps), 1):
        train_hashes.append(batch_digest(batch))
        previous = snapshot(params)
        opt.zero_grad(set_to_none=True)
        labels = {k: torch.from_numpy(batch[k]) for k in ("cls", "bboxes", "batch_idx")}
        prompts = raw[0][torch.from_numpy(batch["text_ids"]).long()]
        out = model.predict(torch.from_numpy(batch["img"]).float() / 255., tpe=prompts)
        losses, terms = criterion(out, labels)
        loss = losses.sum()
        loss.backward()
        grads = snapshot({k: p.grad for k, p in params.items()})
        torch.nn.utils.clip_grad_norm_(params.values(), 10., error_if_nonfinite=True)
        opt.step()
        save_step(args, step, out, loss, terms, grads, params, previous, shapes)
        print(f"PyTorch {args.model} training step {step}", flush=True)
    model.eval()
    with torch.inference_mode():
        for batch in batches(args.replay, "val"):
            det, _ = model.predict(torch.from_numpy(batch["img"]).float() / 255., tpe=raw[:, :80])
            if is26:
                rows = det.numpy()
            else:
                head = det[0] if isinstance(det, tuple) else det
                rows = [d.numpy() for d in non_max_suppression(head[:, :84].contiguous(), .001, .7,
                        nc=80, multi_label=True, max_det=300)]
            scores.add(batch, rows)
    return dict(state_sha256=initial, trainable=len(params), torch=torch.__version__,
                ultralytics=ultralytics.__version__)


def jittor_run(args, shapes, train_hashes, scores):
    import jittor as jt
    from model import YOLOE26
    from objective import detections, objective
    from optimizer import Optimizer
    from train import image_tensor as image26
    from yoloe11.detector import YOLOE11TP, image_tensor as image11, suppress
    from yoloe11.train import clip_gradients

    jt.flags.use_cuda = 0
    jt.set_global_seed(20261121)
    is26 = args.model == "26s"
    model = YOLOE26(args.init, "TP", checkpoint=args.weights) if is26 else YOLOE11TP(args.init)
    model.training = True
    initial = state_digest(model.state, shapes)
    params = model.trainable
    if is26:
        opt = Optimizer(model, epochs=1, batch=4, batches=args.steps, smoke=True)
    else:
        opt = jt.optim.SGD(list(params.values()), lr=.00005, momentum=.9)
    for step, batch in enumerate(islice(batches(args.replay, "train"), args.steps), 1):
        train_hashes.append(batch_digest(batch))
        previous = snapshot(params)
        x = image26(batch) if is26 else image11(batch["img"])
        out = model.forward(x, raw=model.raw[0][jt.array(batch["text_ids"])])
        loss, terms = objective(out, batch, "TP", 0, 1) if is26 else model.loss(out, batch)
        # Materialize the forward pass before updating any live Jittor storage.
        heads = out.values() if is26 else (out,)
        jt.sync([loss, *terms.values(), *(head[k] for head in heads for k in ("boxes", "scores"))])
        if is26:
            grads = {}
            original_grad = jt.grad

            def capture(*values, **kwargs):
                result = original_grad(*values, **kwargs)
                jt.sync(result)
                grads.update(snapshot(dict(zip(params, result))))
                return result

            with patch.object(jt, "grad", capture):
                opt.backward(loss, 0, step - 1)
            if opt.steps != step:
                raise RuntimeError("MuSGD skipped a requested update")
        else:
            opt.backward(loss)
            grads = snapshot({k: opt.find_grad(p) for k, p in params.items()})
            clip_gradients(opt)
            opt.step()
        jt.sync_all()
        save_step(args, step, out, loss, terms, grads, params, previous, shapes)
        print(f"Jittor {args.model} training step {step}", flush=True)
    model.training = False
    with jt.no_grad():
        pe = model.text(model.raw[:, :80])
        for batch in batches(args.replay, "val"):
            if is26:
                x = image26(batch)
                out = model.forward(x, pe=pe, both=False)["one2one"]
                rows = detections(out, *x.shape[-2:])
            else:
                x = image11(batch["img"])
                out = model.head_outputs(model.image_features(x), pe)
                rows = suppress(*model.decoded(out, *x.shape[-2:]))
            scores.add(batch, rows)
    return dict(state_sha256=initial, trainable=len(params), jittor=jt.__version__)


def batch_digest(batch):
    digest = hashlib.sha256()
    update_digest(digest, batch)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("init", "replay", "out", "weights", "assets"):
        parser.add_argument("--" + key, type=Path, required=key in ("init", "replay", "out"))
    parser.add_argument("--model", choices=("26s", "11s"), required=True)
    parser.add_argument("--engine", choices=("pytorch", "jittor"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--caps", type=int, nargs="+", required=True)
    args = parser.parse_args()
    from check_tp_epoch import sha
    with np.load(args.init / "det.npz") as data:
        shapes = {name: data[name].shape for name in data if not name.endswith("num_batches_tracked")}
    train_hashes = []
    scores = Scores(args.caps, args.model)
    runner = torch_run if args.engine == "pytorch" else jittor_run
    record = runner(args, shapes, train_hashes, scores)
    record.update(train_hashes=train_hashes, val_sha256=scores.inputs.hexdigest(),
                  weights_sha256=sha(args.weights or args.init / "det.npz"),
                  graph_sha256=sha(args.init / "det.json"),
                  text_sha256=hashlib.sha256((args.init / "raw-text.npy").read_bytes()).hexdigest(),
                  evaluation=scores.results())
    (args.out / f"{args.engine}.json").write_text(json.dumps(record, indent=2, allow_nan=False))
