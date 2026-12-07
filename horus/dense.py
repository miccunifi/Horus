"""Dense tasks (run by horus.train when the labels are NIfTI maps): segmentation, landmarks or regression on a map.

Labels: integer labels (segmentation); landmark labels (landmarks: label i marks landmark i, a point or a small blob;
trained as spheres of --sphere-mm, scored by the distance between the most probable voxel and the landmark); or values
(regression).

The probe is light: each token map gets a LayerNorm, a BatchNorm and a 1x1 projection to
--channels; the maps are interpolated on one grid of --probe-mm and summed; a linear head (or --head conv) gives the
logits, interpolated to the voxels. It trains on crops of --crop probe points (one third centered on the target) and
is validated on whole scans by sliding windows of the same crops.

Reading. Grains of --crop-read-below mm or more are read on the whole scan (global context), once per scan with a
frozen encoder and kept on disk with --cache. Finer grains are read selectively and never stored: in training, on a
box of --fine-box mm at the center of each crop; at inference, a first pass without them marks where the target is
(at most --fine-max of the grid), and they are read only there (dilated by half a box), once per scan."""
from __future__ import annotations

import csv
import functools
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .features import EarlyStop, Resume, cached, loader, parse_layers, parse_list, read, unfreeze, warmup_cosine
from .io import load, load_target, save_like
from .model import Horus

def steps(spacing, mm: float) -> list[int]:
    return [max(1, round(mm / float(s))) for s in spacing]


def spheres(t: torch.Tensor, spacing, n: int, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Landmark labels -> (labels with a sphere of `radius` mm around each landmark, centers [n, 3] in voxels;
    NaN where a landmark is missing)."""
    sp = torch.tensor(spacing)
    lab, pts = torch.zeros_like(t), torch.full((n, 3), float("nan"))
    for i in range(1, n + 1):
        idx = (t == i).nonzero().float()
        if not len(idx):
            continue
        c = pts[i - 1] = idx.mean(0)
        lo = (c - radius / sp).floor().long().clamp_min(0)
        hi = torch.minimum((c + radius / sp).ceil().long() + 1, torch.tensor(t.shape))
        g = torch.stack(torch.meshgrid(*(torch.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1).float()
        box = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        box[((g - c) * sp).norm(dim=-1) <= radius] = i
    return lab, pts


def load_row(row, task: str, n_lm: int, sphere_mm: float, ignore=(), cache_of=None):
    """(path, target) -> (path, (volume, spacing), target map, landmark centers or None, cached maps); runs in loader
    workers. Labels in `ignore` become -1: left out of the loss and the score. cache_of: path -> the maps already in
    the cache (features.cached)."""
    path, target = row
    volume, spacing = load(path)
    t = load_target(target)
    assert t.shape == volume.shape, f"{target}: {tuple(t.shape)} voxels, its scan {tuple(volume.shape)}"
    if ignore:
        t[torch.isin(t, torch.tensor(ignore, dtype=t.dtype))] = -1
    pts = None
    if task == "landmarks":
        t, pts = spheres(t, spacing, n_lm, sphere_mm)
    return path, (volume, spacing), t, pts, cache_of(path) if cache_of else {}


class Probe(nn.Module):
    def __init__(self, n_maps: int, dim: int, n_out: int, head: str, width: int = 64):
        super().__init__()
        self.width = width
        self.proj = nn.ModuleList(nn.ModuleDict({"ln": nn.LayerNorm(dim), "bn": nn.BatchNorm1d(dim),
                                                 "fc": nn.Linear(dim, width)}) for _ in range(n_maps))
        conv = [] if head == "linear" else [m for _ in range(2) for m in
                                             (nn.Conv3d(width, width, 3, padding=1), nn.InstanceNorm3d(width), nn.LeakyReLU())]
        self.head = nn.Sequential(*conv, nn.Conv3d(width, n_out, 1))

    def forward(self, maps: list, lo, size, k2) -> torch.Tensor:
        """maps: (tokens [A, B, C, d], first cell [3], voxels per cell [3]) per map; the probe grid points
        lo .. lo + size (each k2 voxels) -> logits [n_out, *size]. A map adds only where its cells were read
        (non-zero tokens); its normalization statistics come from those cells only."""
        x = 0
        for p, (tok, origin, kg) in zip(self.proj, maps):
            shape, flat = tok.shape[:3], tok.reshape(-1, tok.shape[-1]).float()
            read = flat.abs().sum(-1) > 0
            h = flat.new_zeros(len(flat), self.width)
            if read.sum() > 1 or not self.training and read.any():
                h[read] = p["fc"](p["bn"](p["ln"](flat[read])))
            h = h.view(*shape, self.width).permute(3, 0, 1, 2)[None]
            axes = [((torch.arange(l, l + s, device=h.device) + 0.5) * a / g - 0.5 - o) / max(n - 1, 1) * 2 - 1
                    for l, s, a, g, o, n in zip(lo, size, k2, kg, origin, shape)]
            grid = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1)[None]   # x, y, z = last, middle, first
            x = x + F.grid_sample(h, grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        return self.head(x[None])[0]


class Dense:
    """Encoder + probe on a window of the probe grid."""

    def __init__(self, encoder: Horus, probe: Probe, a, layers):
        self.encoder, self.probe, self.layers = encoder, probe, layers
        self.grains, self.curves = parse_list(a.grains), parse_list(a.curves, str)
        self.whole = [g for g in self.grains if g >= a.crop_read_below]
        self.cache = None if any(p.requires_grad for p in encoder.parameters()) else a.cache
        self.probe_mm = a.probe_mm

    def logits(self, scan, whole: dict, lo, size, fine: torch.Tensor | None) -> torch.Tensor:
        """Logits [n_out, *size] on probe points lo .. lo + size. whole: the whole-scan maps (`read` of the grains
        in self.whole); fine: voxel mask where the finer grains may be read (None: nowhere)."""
        volume, spacing = scan
        k2 = steps(spacing, self.probe_mm)
        win = torch.zeros(volume.shape, dtype=torch.bool, device=volume.device)
        win[tuple(slice(l * a, (l + s) * a) for l, s, a in zip(lo, size, k2))] = True
        cells = win & fine if fine is not None else win & False   # one block: one sequence, not a cloud of islands
        maps = []
        for g in self.grains:
            kg = steps(spacing, g)
            if g in whole:
                tok, origin = whole[g]["tokens"], whole[g].get("origin", [0, 0, 0])
            elif cells.any():
                r = self.encoder.encode(volume, spacing, g, self.curves, cells, layers=self.layers, trim=True)
                tok, origin = r["tokens"], r["origin"]
            else:   # nothing to read here: an empty map
                tok, origin = torch.zeros(len(self.layers), 1, 1, 1, self.encoder.dim, device="cuda"), [0, 0, 0]
            maps += [(t, origin, kg) for t in tok]
        return self.probe(maps, lo, size, k2)


def run(a, data: dict) -> None:
    """Train, validate and test a dense probe; a: the options of horus.train, data {split: [(scan, label map)]}."""
    out = Path(a.out)
    # targets: classes, landmarks or value scale, from the training maps
    n_lm, mu, sd = 0, 0.0, 1.0
    if a.task == "regression":
        vals = torch.cat([load_target(t).flatten()[::97] for _, t in data["train"]])
        mu, sd = vals.mean().item(), vals.std().item() or 1.0
        n_out = 1
    else:
        ignore = parse_list(a.ignore, int)
        top = max(max((int(v) for v in load_target(t).unique() if int(v) not in ignore), default=0) for _, t in data["train"])
        n_lm = top if a.task == "landmarks" else 0
        n_out = top + 1
    print(f"task {a.task}: {n_out} outputs", flush=True)

    encoder = Horus.from_pretrained(a.model).cuda()
    enc_params = unfreeze(encoder, a.unfreeze)
    layers = parse_layers(a.layers, len(encoder.blocks))
    probe = Probe(len(parse_list(a.grains)) * len(layers), encoder.dim, n_out, a.head, a.channels).cuda()
    dense = Dense(encoder, probe, a, layers)
    fine_grains = [g for g in dense.grains if g not in dense.whole]
    cache_of = functools.partial(cached, dense.cache, grains=dense.whole, layers=layers, curves=dense.curves) \
        if dense.cache else None
    load_fn = functools.partial(load_row, task=a.task, n_lm=n_lm, sphere_mm=a.sphere_mm,
                                ignore=parse_list(a.ignore, int), cache_of=cache_of)
    fine_read = lambda scan, g, where: encoder.encode(*scan, g, dense.curves, where, layers=layers, trim=True)
    whole_maps = lambda path, scan, ready: read(encoder, path, dense.whole, layers, dense.curves, dense.cache, scan, ready)

    def loss_fn(logit, t):
        if a.task == "regression":
            return F.mse_loss(logit[0], (t - mu) / sd)
        t = t.long()
        ok = (t >= 0).float()
        ce = F.cross_entropy(logit[None], t[None], ignore_index=-1)
        p = logit.softmax(0)[1:] * ok
        oh = F.one_hot(t.clamp_min(0), n_out).permute(3, 0, 1, 2)[1:].float() * ok
        dice = 1 - ((2 * (p * oh).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + oh.sum((1, 2, 3)) + 1)).mean()
        return ce + dice

    def score(logit, t, pts, spacing) -> float:
        if a.task == "regression":
            return (logit[0] * sd + mu - t).abs().mean().item()
        if a.task == "landmarks":
            sp, err = torch.tensor(spacing), []
            for i in range(n_lm):
                if not torch.isnan(pts[i]).any():
                    at = torch.stack(torch.unravel_index(logit[i + 1].argmax().cpu(), logit.shape[1:])).float()
                    err.append(((at - pts[i]) * sp).norm().item())
            return sum(err) / max(len(err), 1)
        pred, dices, ok = logit.argmax(0), [], t >= 0
        for c in range(1, n_out):
            p, g = (pred == c) & ok, t == c
            if g.any() or p.any():
                dices.append((2 * (p & g).sum() / (p.sum() + g.sum())).item())
        return sum(dices) / max(len(dices), 1)

    def sliding(scan, whole, fine) -> torch.Tensor:
        """Logits [n_out, X, Y, Z] on the voxels, by windows of the crop size with half overlap."""
        volume, spacing = scan
        k2 = steps(spacing, a.probe_mm)
        grid = [math.ceil(n / q) for n, q in zip(volume.shape, k2)]
        size = [min(a.crop, n) for n in grid]
        starts = [sorted({*range(0, n - s + 1, max(1, s // 2)), n - s}) for n, s in zip(grid, size)]
        acc, cnt = torch.zeros(n_out, *grid, device="cuda"), torch.zeros(grid, device="cuda")
        for x in starts[0]:
            for y in starts[1]:
                for z in starts[2]:
                    sl = (slice(x, x + size[0]), slice(y, y + size[1]), slice(z, z + size[2]))
                    acc[(slice(None), *sl)] += dense.logits(scan, whole, [x, y, z], size, fine).float()
                    cnt[sl] += 1
        up = F.interpolate((acc / cnt)[None], scale_factor=tuple(float(q) for q in k2), mode="trilinear")[0]
        return up[:, :volume.shape[0], :volume.shape[1], :volume.shape[2]]

    def predict_scan(path, scan, ready) -> torch.Tensor:
        """Whole-scan logits; with fine grains, a coarse pass first marks where to read them."""
        whole = whole_maps(path, scan, ready)
        if not fine_grains:
            return sliding(scan, whole, None)
        volume, spacing = scan
        if a.task == "regression":
            where = torch.ones(volume.shape, dtype=torch.bool, device=volume.device)
        else:
            k2 = steps(spacing, a.probe_mm)
            fg = 1 - sliding(scan, whole, None).softmax(0)[0]              # probability of not background
            pg = F.max_pool3d(fg[None, None], k2, ceil_mode=True)           # on the probe grid
            top = torch.quantile(pg.flatten().float(), 1 - a.fine_max)     # at most --fine-max of the grid
            found = (pg >= max(0.5, top.item())).float()
            r = [max(1, round(a.fine_box / 2 / (q * float(s)))) for q, s in zip(k2, spacing)]
            on_grid = F.max_pool3d(found, [2 * x + 1 for x in r], 1, r)
            where = F.interpolate(on_grid, scale_factor=tuple(float(q) for q in k2))[0, 0] > 0
            where = where[:volume.shape[0], :volume.shape[1], :volume.shape[2]]
        fine = {g: fine_read(scan, g, where) for g in fine_grains}     # each selected fine cell read once per scan
        return sliding(scan, {**whole, **fine}, None)

    higher = a.task == "segmentation"
    metric = {"segmentation": "dice", "landmarks": "mre_mm", "regression": "mae"}[a.task]

    def evaluate(rows, save_dir=None) -> tuple[float, list]:
        probe.eval()
        per = []
        with torch.no_grad():
            for path, (volume, spacing), t, pts, ready in loader(rows, load_fn, a.workers):
                scan, t = (volume.cuda(), spacing), t.cuda()                   # everything on the GPU from here
                logit = predict_scan(path, scan, ready)
                per.append(score(logit, t.cuda(), pts, scan[1]))
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    pred = logit[0] * sd + mu if a.task == "regression" else logit.argmax(0).to(torch.int16)
                    save_like(pred, path, save_dir / (Path(path).name.split(".")[0] + "_pred.nii.gz"))
        probe.train()
        return sum(per) / max(len(per), 1), per

    def crop(volume, spacing, t):
        """A training crop: probe points lo .. lo + size, its voxels, and the fine box at its center."""
        k2 = steps(spacing, a.probe_mm)
        grid = [math.ceil(n / q) for n, q in zip(volume.shape, k2)]
        size = [min(a.crop, n) for n in grid]
        fgv = (t > 0) if a.task != "regression" else (volume > encoder.fg_threshold)
        if random.random() < 1 / 3 and fgv.any():
            idx = fgv.nonzero()
            c = idx[random.randrange(len(idx))].tolist()
            lo = [min(max(v // q - s // 2, 0), n - s) for v, q, s, n in zip(c, k2, size, grid)]
        else:
            lo = [random.randint(0, n - s) for n, s in zip(grid, size)]
        vox = tuple(slice(l * q, min((l + s) * q, n)) for l, s, q, n in zip(lo, size, k2, volume.shape))
        fine = torch.zeros(volume.shape, dtype=torch.bool, device=volume.device)
        h = [round(a.fine_box / 2 / float(sp)) for sp in spacing]
        mid = [(v.start + v.stop) // 2 for v in vox]
        fine[tuple(slice(max(m - r, 0), m + r) for m, r in zip(mid, h))] = True
        return lo, size, vox, k2, fine

    groups = [{"params": list(probe.parameters()), "lr": a.lr}] + ([{"params": enc_params, "lr": a.encoder_lr}] if enc_params else [])
    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    sched = warmup_cosine(opt, a.max_steps, hold=a.head_first)
    stop = EarlyStop(a.patience, higher)
    stream = iter(loader(data["train"], load_fn, a.workers, shuffle=True))
    print(f"{len(data['train'])} train / {len(data['val'])} val scans, grains {dense.grains} (whole scan: {dense.whole}, "
          f"selective: {fine_grains}), layers {layers}, {sum(p.numel() for p in enc_params) / 1e6:.1f}M encoder "
          f"parameters trainable", flush=True)
    ck = Resume(out, probe, encoder, opt, sched, stop)
    start, done = ck.load()
    for step in range(start + 1, 0 if done else a.max_steps + 1):
        tick = time.time()
        total = 0.0
        for _ in range(max(1, a.batch // a.crops_per_scan)):    # whole-scan maps read once per scan
            path, (volume, spacing), t, _, ready = next(stream)
            scan, t = (volume.cuda(), spacing), t.cuda()                       # everything on the GPU from here
            whole, loss = whole_maps(path, scan, ready), 0
            for _ in range(a.crops_per_scan):
                lo, size, vox, k2, fine = crop(*scan, t)
                logit = dense.logits(scan, whole, lo, size, fine)
                logit = F.interpolate(logit[None], scale_factor=tuple(float(q) for q in k2), mode="trilinear")[0]
                tt = t[vox]
                loss = loss + loss_fn(logit[:, :tt.shape[0], :tt.shape[1], :tt.shape[2]].float(), tt) / a.batch
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(), opt.zero_grad(set_to_none=True), sched.step()
        ck.save(step)
        if step % 10 == 0 or step <= 3:
            print(f"step {step} loss {total:.4f} {time.time() - tick:.1f} s/step", flush=True)
        if step % a.eval_every == 0 or step == a.max_steps:
            m, _ = evaluate(data["val"])
            better, done = stop.step(m)
            print(f"step {step} val {metric} {m:.4f}{' *' if better else ''}", flush=True)
            if better:
                enc_state = {k: v.detach().cpu() for k, v in encoder.named_parameters() if v.requires_grad}
                torch.save({"probe": probe.state_dict(), "encoder": enc_state, "args": vars(a), "n_out": n_out,
                            "target": (mu, sd)}, out / "best.pt")
                (out / "best.json").write_text(json.dumps({"step": step, metric: m}, indent=1))
            ck.save(step, done, now=True)
            if done:
                print(f"early stop at step {step}", flush=True)
                break

    if "test" in data:
        best = torch.load(out / "best.pt")
        probe.load_state_dict(best["probe"])
        encoder.load_state_dict(best["encoder"], strict=False)
        m, per = evaluate(data["test"], out / "test_predictions" if a.save_preds else None)
        (out / "test.json").write_text(json.dumps({metric: m}, indent=1))
        with open(out / "test_scores.csv", "w", newline="") as f:
            csv.writer(f).writerows([["path", metric], *[[p, s] for (p, _), s in zip(data["test"], per)]])
        print(f"test {metric} {m:.4f}", flush=True)
