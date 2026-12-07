"""Train a head on Horus, on a frozen encoder (probing) or with parts of it (fine-tuning): one prediction per scan
(classification, regression) or one per voxel (segmentation, landmarks, regression on a map: dense tasks,
horus.dense).

    python -m horus.train --csv data.csv --task classification --out runs/age

CSV columns: `path` (a NIfTI scan), `label` and `split` (train, val or test). The label is a class or a number, or
for dense tasks a NIfTI map on the voxels of the scan. Options left unset follow the fingerprint of the training
split (horus.fingerprint, saved in <out>/fingerprint.json), or the defaults of the head (DEFAULTS). Validation every
--eval-every steps keeps the best checkpoint and stops after --patience validations without improvement; the test split
is scored once with it."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from .features import KINDS, EarlyStop, Resume, fit_pca, loader, optimizer, parse_layers, parse_list, read, splits, \
    summaries, unfreeze, warmup_cosine
from .fingerprint import dense, fingerprint
from .io import load
from .model import Horus

# the options left unset, per kind of head; the dense U-Net's follow nnU-Net (batch 2, 50 epochs of 250 steps, clip 12)
DEFAULTS = {"volume": {"max_steps": 5000, "eval_every": 100, "patience": 10, "weight_decay": 0.05, "head": "auto",
                       "batch": 16, "clip": 1.0},
            "probe": {"max_steps": 2000, "eval_every": 250, "patience": 5, "weight_decay": 0.01, "batch": 16,
                      "crops_per_scan": 4, "clip": 1.0, "postproc": False},
            "unet": {"max_steps": 12500, "eval_every": 2500, "patience": 0, "weight_decay": 1e-4, "batch": 2,
                     "crops_per_scan": 1, "clip": 12.0, "postproc": True}}


def load_row(row):
    return row[0], load(row[0]), row[1]


def args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="MICC-UniFi/Horus-1024-16", help="Hugging Face repo or local directory")
    ap.add_argument("--csv", required=True, help="columns path, label, split (train / val / test)")
    ap.add_argument("--task", choices=["classification", "regression", "segmentation", "landmarks"], required=True)
    ap.add_argument("--grains", help="cell sides in mm, comma-separated (default: fingerprint)")
    ap.add_argument("--layers", help="last, quartiles, all, or block numbers, 1-based (default: fingerprint)")
    ap.add_argument("--curves", default="hilbert", help="curves averaged per read (raster,morton,hilbert: the three of pretraining)")
    ap.add_argument("--summary", default="auto", help=f"volume-level: comma-separated of {', '.join(KINDS)}, or auto "
                                                      f"(each alone, chosen on validation; mean if the encoder trains)")
    ap.add_argument("--head", help="volume-level: linear, mlp or auto (default); dense: unet (default, a U-Net with "
                                   "Horus inside), or a probe on the token maps, linear or conv")
    ap.add_argument("--unfreeze", default="0", help="0 (frozen), n (last n blocks), embed, first:n, full; comma-separated")
    ap.add_argument("--encoder-lr", type=float, default=1e-5, help="learning rate of the trainable encoder parts")
    ap.add_argument("--head-first", type=int, default=0, help="steps that train the head alone before the encoder")
    ap.add_argument("--cache", help="directory keeping the frozen token maps across runs")
    ap.add_argument("--batch", type=int, help="scans (dense: tiles) per optimizer step, default 16 (dense 2, probe 16)")
    ap.add_argument("--max-steps", type=int, help="optimizer steps, default 5000 (dense 12500, probe 2000)")
    ap.add_argument("--epochs", type=float, help="the length in passes over the training scans instead of --max-steps")
    ap.add_argument("--eval-every", type=int, help="optimizer steps between validations, default 100 (dense 2500, "
                                                   "probe 250)")
    ap.add_argument("--patience", type=int, help="validations without improvement before stopping, default 10 (dense 0,"
                                                 " probe 5); 0: never")
    ap.add_argument("--lr", type=float, default=1e-3, help="head learning rate")
    ap.add_argument("--optimizer", default="AdamW", help="any torch.optim class, e.g. AdamW, SGD")
    ap.add_argument("--optimizer-args", default="{}", help='its other arguments, JSON, e.g. \'{"momentum": 0.99}\'')
    ap.add_argument("--weight-decay", type=float, help="default 0.05 (dense 1e-4, probe 0.01)")
    ap.add_argument("--clip", type=float, help="gradient norm clipping, default 1 (dense 12)")
    ap.add_argument("--workers", type=int, default=8, help="processes loading scans")
    ap.add_argument("--out", default="runs/train")
    ap.add_argument("--seed", type=int, default=0)
    d = ap.add_argument_group("dense tasks")
    d.add_argument("--channels", type=int, default=64, help="probe: channels each token map is projected to")
    d.add_argument("--probe-mm", type=float, default=2.0, help="probe: spacing of its grid")
    d.add_argument("--crop", type=int, default=80, help="probe: training crop side, in probe points")
    d.add_argument("--crops-per-scan", type=int, help="tiles of a batch taken from the same scan, default 1 (probe 4)")
    d.add_argument("--crop-read-below", type=float, default=8.0,
                   help="grains finer than this (mm) are read selectively, never on the whole scan")
    d.add_argument("--fine-box", type=float, default=48.0, help="side (mm) of the box read at the fine grains")
    d.add_argument("--fine-max", type=float, default=0.1,
                   help="at inference, largest share of the scan (before dilation) read at the fine grains")
    d.add_argument("--classes", help="segmentation: the label values that are classes, comma-separated, + joins "
                                     "values into one class (e.g. 1+2+4: whole tumor); default every value found")
    d.add_argument("--ignore", default="", help="segmentation: labels left out of the loss and the score (e.g. 2)")
    d.add_argument("--widths", help="channels of the U-Net's stages, fine to coarse; their number caps the stages "
                                    "(default 32,64,128,256,320,320)")
    d.add_argument("--augment", action="store_true",
                   help="random flips and intensity changes of the training tiles (nothing is resampled)")
    d.add_argument("--postproc", action=argparse.BooleanOptionalAction,
                   help="segmentation: per class, a probability threshold, a minimum component size or the largest "
                        "component only, each kept where it raises the validation Dice (default on, probe off)")
    d.add_argument("--sphere-mm", type=float, default=4.0, help="landmarks: radius of the training spheres")
    d.add_argument("--save-preds", action="store_true", help="save the test predictions as NIfTI")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = args(argv)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = splits(a.csv)
    assert {"train", "val"} <= set(data), f"{a.csv}: needs rows with split train and val, has {sorted(data)}"
    is_dense = dense(data) or a.task in ("segmentation", "landmarks")
    fp = fingerprint(data, a.task, parse_list(a.ignore, int))
    (out / "fingerprint.json").write_text(json.dumps(fp, indent=1))
    if is_dense and a.head is None:
        a.head = "unet"
    kind = ("unet" if a.head == "unet" else "probe") if is_dense else "volume"
    for k, v in {**DEFAULTS[kind], "grains": fp["grains"], "layers": fp["layers"]}.items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if a.epochs:   # scans per optimizer step: the batch (dense: its scans, crops_per_scan crops each)
        a.max_steps = math.ceil(a.epochs * len(data["train"]) / max(1, a.batch // (a.crops_per_scan or 1)))
    print(f"fingerprint {json.dumps(fp)}\nreading: grains {a.grains}, layers {a.layers}; {a.head} head, "
          f"{a.max_steps} steps", flush=True)
    if is_dense:
        from .dense import run
        return run(a, data, fp)
    volume_level(a, out, data)


def volume_level(a, out: Path, data: dict) -> None:
    data = {s: [(p, float(y)) for p, y in r] for s, r in data.items()}
    train, val, test = data["train"], data["val"], data.get("test", [])
    cls = a.task == "classification"
    n_out = int(max(y for _, y in train)) + 1 if cls else 1

    encoder = Horus.from_pretrained(a.model).cuda()
    enc_params = unfreeze(encoder, a.unfreeze)
    frozen = not enc_params
    grains, curves = parse_list(a.grains), parse_list(a.curves, str)
    layers = parse_layers(a.layers, len(encoder.blocks))
    auto = a.summary == "auto"
    kinds = (list(KINDS) if frozen else ["mean"]) if auto else parse_list(a.summary, str)
    heads = ((["linear", "mlp"] if frozen else ["linear"]) if a.head == "auto" else [a.head])
    cache = a.cache if frozen else None
    pca = fit_pca(encoder, [p for p, _ in train], grains, layers, curves, cache=cache) if "cov" in kinds else None

    def features(path, scan) -> dict:
        """{summary: [D]}, every grain and layer concatenated."""
        s = summaries(read(encoder, path, grains, layers, curves, cache, scan), layers, kinds, pca)
        return {k: torch.cat([v for n, v in s.items() if n.endswith("/" + k)]).float() for k in kinds}

    ys = torch.tensor([y for _, y in train])
    if cls:
        counts = torch.bincount(ys.long(), minlength=n_out).float()
        loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / counts.clamp_min(1) / n_out).cuda())   # class-balanced
        target = lambda y: y.long()
    else:
        mu, sd = ys.mean().item(), ys.std().item() or 1.0
        loss_fn = nn.MSELoss()
        target = lambda y: ((y - mu) / sd)[:, None]

    def table(rows, name) -> dict:
        """Features of a whole split without gradient: {summary: [N, D]}."""
        x = []
        with torch.no_grad():
            for i, (p, scan, _) in enumerate(loader(rows, load_row, a.workers)):
                x.append(features(p, scan))
                if i % 50 == 0:
                    print(f"features {name} {i + 1}/{len(rows)}", flush=True)
        return {k: torch.stack([f[k] for f in x]) for k in kinds}

    X = {"train": table(train, "train"), "val": table(val, "val")} if frozen else {}

    def metrics(p, rows):
        y = torch.tensor([v for _, v in rows], device=p.device)
        if cls:
            hit = (p.argmax(1) == y.long()).float()
            bal = torch.stack([hit[y.long() == c].mean() for c in y.long().unique()]).mean()
            return {"loss": loss_fn(p, y.long()).item(), "accuracy": hit.mean().item(), "balanced_accuracy": bal.item()}
        return {"loss": loss_fn(p, target(y)).item(), "mae": (p[:, 0] * sd + mu - y).abs().mean().item()}

    def fit(kind: list, head_type: str, run: Path) -> tuple:
        """Train one head (and the trainable encoder parts) on the summaries `kind`; -> (best val loss, head)."""
        run.mkdir(parents=True, exist_ok=True)
        dim = sum(X["train"][k].shape[1] if frozen else _width(k, encoder.dim) * len(grains) * len(layers) for k in kind)
        head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_out) if head_type == "linear" else
                             nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_out))).cuda()
        inp = lambda split, idx=slice(None): torch.cat([X[split][k][idx] for k in kind], 1)

        def logits(split, rows):
            head.eval()
            with torch.no_grad():
                p = head(inp(split) if split in X else torch.cat([table(rows, split)[k] for k in kind], 1))
            head.train()
            return p

        groups = [{"params": list(head.parameters()), "lr": a.lr}] + \
                 ([{"params": enc_params, "lr": a.encoder_lr}] if enc_params else [])
        trainable = [p for g in groups for p in g["params"]]
        opt = optimizer(groups, a.optimizer, a.weight_decay, a.optimizer_args)
        sched = warmup_cosine(opt, a.max_steps, hold=a.head_first)
        stop = EarlyStop(a.patience, higher_is_better=False)
        stream = None if frozen else iter(loader(train, load_row, a.workers, shuffle=True))
        ck = Resume(run, head, encoder, opt, sched, stop)
        start, done = ck.load()
        for step in range(start + 1, 0 if done else a.max_steps + 1):
            tick = time.time()
            if frozen:
                idx = random.choices(range(len(train)), k=a.batch)
                y = torch.tensor([train[i][1] for i in idx], device="cuda")
                loss = loss_fn(head(inp("train", idx)), target(y))
                loss.backward()
                loss = loss.item()
            else:   # one scan at a time, gradients accumulated
                loss = 0.0
                for _ in range(a.batch):
                    p, scan, y = next(stream)
                    f = features(p, scan)
                    li = loss_fn(head(torch.cat([f[k] for k in kind])[None]), target(torch.tensor([y], device="cuda")))
                    (li / a.batch).backward()
                    loss += li.item() / a.batch
            nn.utils.clip_grad_norm_(trainable, a.clip)
            opt.step(), opt.zero_grad(set_to_none=True), sched.step()
            ck.save(step)
            if not frozen and (step % 10 == 0 or step <= 3):
                print(f"step {step} loss {loss:.4f} {time.time() - tick:.1f} s/step", flush=True)
            if step % a.eval_every == 0 or step == a.max_steps:
                m = metrics(logits("val", val), val)
                better, done = stop.step(m["loss"])
                print(f"{run.name} step {step} train loss {loss:.4f} val {json.dumps(m)}{' *' if better else ''}",
                      flush=True)
                if better:
                    enc_state = {k: v.detach().cpu() for k, v in encoder.named_parameters() if v.requires_grad}
                    torch.save({"head": head.state_dict(), "encoder": enc_state, "args": vars(a), "n_out": n_out,
                                "summary": kind, "head_type": head_type, "pca": pca,
                                "target": None if cls else (mu, sd)}, run / "best.pt")
                    (run / "best.json").write_text(json.dumps({"step": step, **m}, indent=1))
                ck.save(step, done, now=True)
                if done:
                    print(f"{run.name}: early stop at step {step}", flush=True)
                    break
        best = torch.load(run / "best.pt")
        head.load_state_dict(best["head"])
        encoder.load_state_dict(best["encoder"], strict=False)
        return stop.best, head, logits

    # one run per candidate summary x head (one when both are given); the best on validation is tested
    cands = [([k], h) for k in kinds for h in heads] if auto else [(kinds, h) for h in heads]
    res = {f"{'+'.join(k)}_{h}": fit(k, h, out / f"{'+'.join(k)}_{h}" if len(cands) > 1 else out) for k, h in cands}
    name = min(res, key=lambda n: res[n][0])
    _, head, logits = res[name]
    (out / "selected.json").write_text(json.dumps({"selected": name, "val_loss": {n: r[0] for n, r in res.items()}},
                                                  indent=1))
    print(f"selected on validation: {name}", flush=True)
    if test:
        if len(cands) > 1:
            encoder.load_state_dict(torch.load(out / name / "best.pt")["encoder"], strict=False)
        p = logits("test", test)
        m = metrics(p, test)
        (out / "test.json").write_text(json.dumps({"selected": name, **m}, indent=1))
        with open(out / "test_predictions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", *([f"logit{c}" for c in range(n_out)] if cls else ["prediction"])])
            for (path, y), row in zip(test, p.cpu()):
                w.writerow([path, y, *(row.tolist() if cls else [row[0].item() * sd + mu])])
        print(f"test {json.dumps(m)}", flush=True)


def _width(kind: str, d: int, k: int = 64) -> int:
    return {"mean": d, "std": 2 * d, "cov": d + k * (k + 1) // 2}[kind]


if __name__ == "__main__":
    main()
