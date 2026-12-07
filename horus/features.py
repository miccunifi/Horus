"""What to read from a scan and how to summarize it, shared by extract, train and dense.

A read is a set of grains (mm) x a set of blocks (layers). Each (grain, layer) gives a token map; a summary turns a
map into one vector (three summaries):
  mean  the mean foreground token                                                      [d]
  std   mean and per-channel standard deviation                                        [2d]
  cov   mean and the square root of the covariance on its 64 leading principal directions [d + 64*65/2]
The principal directions of `cov` are fitted once on a set of scans (`fit_pca`) and reused for every split."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .io import load

KINDS = ("mean", "std", "cov")


# ------------------------------------------------------------------ what to read
def parse_layers(spec, depth: int) -> list[int]:
    """'last', 'quartiles' (blocks at 1/4, 1/2, 3/4 and all of the depth), 'all', or block numbers '4,8' (1-based)."""
    spec = str(spec)
    if spec == "last":
        return [depth]
    if spec == "quartiles":
        return sorted({max(1, round(depth * q / 4)) for q in (1, 2, 3, 4)})
    if spec == "all":
        return list(range(1, depth + 1))
    return [int(x) for x in spec.split(",")]


def splits(path) -> dict:
    """A CSV with columns path, label (optional) and split (optional) -> {split: [(path, label)]}; rows without a
    split go to "all"."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r.get("split") or "all", []).append((r["path"], r.get("label")))
    return out


def parse_list(spec, cast=float) -> list:
    return [cast(x) for x in str(spec).split(",") if x]


def key(grain: float, layer: int | None = None, kind: str | None = None) -> str:
    return "/".join([f"{grain:g}mm"] + ([f"layer{layer}"] if layer else []) + ([kind] if kind else []))


def read(model, path, grains, layers, curves=("hilbert",), cache=None, scan=None, ready=None, ks=None) -> dict:
    """The token maps of a scan file at several grains, through Horus.encode:
    {grain: {"tokens": [L, X', Y', Z', d], "fg"}}. cache: a directory keeping each map (half precision, one file per
    scan and grain) to load it back next time; only reads without gradient are stored. scan: (volume, spacing) of
    `path` if already loaded; ready: what `cached` already loaded from the cache (e.g. in a loader worker).
    ks: {grain: voxels per cell [3]} for grains read on given cells (Horus.encode's k), the others round(grain / spacing)."""
    dev = next(model.parameters()).device
    ks = ks or {}
    ready = ready if ready is not None else cached(cache, path, grains, layers, curves, ks)
    out = {}
    for g in grains:
        if g in ready:
            out[g] = {"tokens": ready[g]["tokens"].to(dev).float(), "fg": ready[g]["fg"].to(dev)}
            continue
        f = _cache_file(cache, path, g, layers, curves, ks.get(g)) if cache else None
        scan = scan or load(path)
        k = ks.get(g)
        side = g if k is None else math.prod(a * float(s) for a, s in zip(k, scan[1])) ** (1 / 3)
        r = model.encode(*scan, side, curves, layers=layers, k=k)
        out[g] = {"tokens": r["tokens"], "fg": r["fg"]}
        if f is not None and not r["tokens"].requires_grad:
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"tokens": r["tokens"].half().cpu(), "fg": r["fg"].cpu()}, f)
    return out


def loader(items, fn, workers: int, shuffle: bool = False):
    """fn(item) for each item, in `workers` background processes (scan loading overlaps the GPU); shuffle: an
    endless random stream."""
    ds = _Apply(items, fn)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=1 << 40) if shuffle else None
    return torch.utils.data.DataLoader(ds, batch_size=None, sampler=sampler, num_workers=workers,
                                       collate_fn=lambda x: x, persistent_workers=shuffle and workers > 0)


class _Apply(torch.utils.data.Dataset):
    def __init__(self, items, fn):
        self.items, self.fn = items, fn

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.fn(self.items[i])


def cached(cache, path, grains, layers, curves=("hilbert",), ks=None) -> dict:
    """The maps of `read` already in the cache, on the CPU: {grain: {"tokens", "fg"}}."""
    ks = ks or {}
    files = {g: _cache_file(cache, path, g, layers, curves, ks.get(g)) for g in grains} if cache else {}
    return {g: torch.load(f) for g, f in files.items() if f.exists()}


def _cache_file(cache, path, grain, layers, curves, k=None) -> Path:
    key = f"{Path(path).resolve()}|{grain:g}|{list(layers)}|{curves}" + (f"|{list(k)}" if k is not None else "")
    return Path(cache) / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.pt"


# ------------------------------------------------------------------ summaries
def summarize(tokens: torch.Tensor, fg: torch.Tensor, kind: str, pca: torch.Tensor | None = None) -> torch.Tensor:
    """tokens [L, X', Y', Z', d] (or [L, N, d]), fg the foreground cells -> [L, D]. Cells that were not read
    (all-zero tokens) are left out. pca [L, d, k]: principal directions, needed by 'cov'."""
    x = tokens.flatten(1, -2)
    m = fg.reshape(-1).to(x.device) & (x[-1].abs().sum(-1) > 0)
    x = x[:, m if m.any() else x[-1].abs().sum(-1) > 0]                  # [L, n, d]
    mean = x.mean(1)
    if kind == "mean":
        return mean
    if kind == "std":
        return torch.cat([mean, x.std(1, correction=0)], -1)
    assert kind == "cov" and pca is not None, "summary 'cov' needs principal directions (fit_pca)"
    z = (x - mean[:, None]) @ pca.to(x)                                   # [L, n, k]
    c = z.mT @ z / max(len(z[0]) - 1, 1)
    k = c.shape[-1]
    e, v = torch.linalg.eigh(c.double() + 1e-8 * torch.eye(k, device=c.device, dtype=torch.float64))
    root = (v * e.clamp_min(0).sqrt()[..., None, :]) @ v.mT              # symmetric square root
    iu = torch.triu_indices(k, k, device=c.device)
    return torch.cat([mean, root[:, iu[0], iu[1]].to(mean)], -1)


def summaries(reads: dict, layers, kinds, pca: dict | None = None) -> dict:
    """reads of `read` -> {'16mm/layer8/mean': [D], ...}, one vector per grain, layer and summary."""
    out = {}
    for g, r in reads.items():
        for kind in kinds:
            s = summarize(r["tokens"], r["fg"], kind, pca[key(g)] if kind == "cov" else None)
            out.update({key(g, l, kind): v for l, v in zip(layers, s)})
    return out


@torch.no_grad()
def fit_pca(model, paths, grains, layers, curves=("hilbert",), k: int = 64, max_scans: int = 200, cache=None) -> dict:
    """Principal directions of the foreground tokens of up to `max_scans` scans: {'16mm': [L, d, k]}."""
    n, s, ss = {}, {}, {}
    step = max(1, math.ceil(len(paths) / max_scans))
    for i, p in enumerate(paths[::step]):
        for g, r in read(model, p, grains, layers, curves, cache).items():
            x = r["tokens"].flatten(1, -2)[:, r["fg"].reshape(-1)].double()
            kk = key(g)
            n[kk] = n.get(kk, 0) + x.shape[1]
            s[kk] = s.get(kk, 0) + x.sum(1)
            ss[kk] = ss.get(kk, 0) + x.mT @ x
        print(f"pca {i + 1}/{len(paths[::step])} {p}", flush=True)
    out = {}
    for kk in n:
        m = s[kk] / n[kk]
        e, v = torch.linalg.eigh(ss[kk] / n[kk] - m[..., :, None] * m[..., None, :])
        out[kk] = v[..., -k:].flip(-1).float().cpu()
    return out


# ------------------------------------------------------------------ training
def unfreeze(model, spec) -> list:
    """Make parts of the encoder trainable; returns the trainable parameters. spec, comma-separated:
      0        nothing (frozen encoder)          n        the last n blocks and the final norm
      embed    the tokenizer (continuous kernel)  first:n  the first n blocks
      full     everything
    Frozen blocks build no autograd graph unless a trainable part lies below them; blocks on the gradient path are
    checkpointed."""
    model.requires_grad_(False)
    depth = len(model.blocks)
    for part in str(spec).split(","):
        if part == "full":
            model.requires_grad_(True)
        elif part == "embed":
            model.patch_embed.requires_grad_(True)
        elif part.startswith("first:") or part.lstrip("-").isdigit():
            n = int(part.split(":")[-1])
            assert 0 <= n <= depth, f"--unfreeze {part}: the model has {depth} blocks"
            idx = range(n) if part.startswith("first:") else range(depth - n, depth)
            for i in idx:
                model.blocks[i].requires_grad_(True)
                if str(i) in model.cpe:
                    model.cpe[str(i)].requires_grad_(True)
            if n and not part.startswith("first:"):
                model.norm.requires_grad_(True)
        else:
            raise ValueError(f"--unfreeze {part}: expected 0, n, embed, first:n or full")
    model.grad_checkpoint = True
    return [p for p in model.parameters() if p.requires_grad]


def optimizer(groups, name: str = "AdamW", weight_decay: float = 0.01, extra: str = "{}"):
    """Any torch.optim class by name, e.g. AdamW, or SGD with extra '{"momentum": 0.99, "nesterov": true}'."""
    return getattr(torch.optim, name)(groups, weight_decay=weight_decay, **json.loads(extra or "{}"))


def warmup_cosine(opt, max_steps: int, warmup: float = 0.05, hold: int = 0):
    """Linear warmup then cosine decay. Groups after the first (the encoder) stay at 0 for `hold` steps and then warm
    up: the head first learns on the pretrained features, so its early random gradients do not distort them."""
    w = max(1, int(warmup * max_steps))
    cos = lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / max_steps)))
    head = lambda s: min(1.0, (s + 1) / w) * cos(s)
    enc = lambda s: 0.0 if s < hold else min(1.0, (s - hold + 1) / w) * cos(s)
    return torch.optim.lr_scheduler.LambdaLR(opt, [head] + [enc] * (len(opt.param_groups) - 1))


class EarlyStop:
    """Tracks a validation metric; `step(value)` -> (improved, stop after `patience` evaluations without one)."""

    def __init__(self, patience: int, higher_is_better: bool):
        self.patience, self.sign, self.best, self.bad = patience, 1 if higher_is_better else -1, None, 0

    def step(self, value: float) -> tuple[bool, bool]:
        if self.best is None or self.sign * (value - self.best) > 0:
            self.best, self.bad = value, 0
            return True, False
        self.bad += 1
        return False, self.patience > 0 and self.bad >= self.patience


class Resume:
    """`out/last.pt`, the whole training state, written at every validation and at least every 15 minutes: launched
    again with the same --out, a run cut by a time limit restarts where it was."""

    def __init__(self, out, head, encoder, opt, sched, stop: EarlyStop):
        self.path, self.head, self.encoder, self.opt, self.sched, self.stop = Path(out) / "last.pt", head, encoder, opt, sched, stop
        self.t = time.time()

    def load(self) -> tuple[int, bool]:
        """(last step done, early-stopped)."""
        if not self.path.exists():
            return 0, False
        s = torch.load(self.path, map_location="cuda", weights_only=False)
        self.head.load_state_dict(s["head"])
        self.encoder.load_state_dict(s["encoder"], strict=False)
        self.opt.load_state_dict(s["opt"]), self.sched.load_state_dict(s["sched"]), self.stop.__dict__.update(s["stop"])
        print(f"resumed from {self.path} at step {s['step']}{' (early-stopped)' if s['done'] else ''}", flush=True)
        return s["step"], s["done"]

    def save(self, step: int, done: bool = False, now: bool = False):
        if not now and time.time() - self.t < 900:
            return
        enc = {k: v.detach() for k, v in self.encoder.named_parameters() if v.requires_grad}
        torch.save({"step": step, "done": done, "head": self.head.state_dict(), "encoder": enc, "opt": self.opt.state_dict(),
                    "sched": self.sched.state_dict(), "stop": dict(vars(self.stop))}, self.path.with_suffix(".tmp"))
        self.path.with_suffix(".tmp").replace(self.path)    # a kill while writing keeps the previous one
        self.t = time.time()
