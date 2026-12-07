"""Dense tasks (run by horus.train when the labels are NIfTI maps): segmentation, landmarks or regression on a map.

Labels: integer labels (segmentation; --classes picks and merges them); landmark labels (landmarks: label i marks
landmark i, a point or a small blob; trained as spheres of --sphere-mm, scored by the distance between the most probable
voxel and the landmark); or values (regression).

Two heads.

The U-Net (--head unet, the default) with Horus inside. nnU-Net's plan of a U-Net (its rules on the median training
scan) is written in mm: every stage is a grid of cells of a fixed size in mm on the native voxels (stage 0 the voxels,
each stage a partition of the one below, `cells`), every convolution has a kernel continuous in mm (MMConv: the same
weights on every spacing) and every change of grid is a Nest. Nothing is resampled and the output is on the scan's own
voxels. Horus reads the scan on exactly the cells of the stages closest to --grains, and each token is added to the
U-Net's feature of its cell through a projection that starts at zero. It trains on tiles of nnU-Net's patch (one third
centered on a voxel of a random class present), snapped to the cells of the last stage, and predicts whole scans by
sliding windows with Gaussian weights.

The probe (--head linear or conv) is light: each token map gets a LayerNorm, a BatchNorm and a 1x1 projection to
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
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

from .features import (
    EarlyStop,
    Resume,
    cached,
    loader,
    optimizer,
    parse_layers,
    parse_list,
    read,
    unfreeze,
    warmup_cosine,
)
from .io import geometry, load, load_target, save_like
from .model import Horus, bspline_basis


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


def load_row(row, task: str, n_lm: int, sphere_mm: float, ignore=(), cache_of=None, classes=None):
    """(path, target) -> (path, (volume, spacing), target map, landmark centers or None, cached maps); runs in loader
    workers. classes: the label values of each class (class i = the values classes[i - 1], any other value 0). Labels in
    `ignore` become -1: left out of the loss and the score. cache_of(path, spacing): the maps already in the cache."""
    path, target = row
    volume, spacing = load(path)
    t = raw = load_target(target)
    assert t.shape == volume.shape, f"{target}: {tuple(t.shape)} voxels, its scan {tuple(volume.shape)}"
    if classes is not None:
        t = torch.zeros_like(raw)
        for i, c in enumerate(classes, 1):
            t[torch.isin(raw, torch.tensor(c, dtype=raw.dtype))] = i
    if ignore:
        t[torch.isin(raw, torch.tensor(ignore, dtype=raw.dtype))] = -1
    pts = None
    if task == "landmarks":
        t, pts = spheres(t, spacing, n_lm, sphere_mm)
    return path, (volume, spacing), t, pts, cache_of(path, spacing) if cache_of else {}


def cache_files(cache, grains, layers, curves, plan, stage, path, spacing) -> dict:
    """`cached` of a scan for a loader worker; with a U-Net plan, each grain on the cells of its stage."""
    ks = {g: cells(plan, spacing)[s] for g, s in stage.items()} if plan else None
    return cached(cache, path, grains, layers, curves, ks)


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


# ------------------------------------------------------------------ U-Net head (--head unet)
WIDTHS = "32,64,128,256,320,320"   # nnU-Net's channels per stage


def unet_plan(spacing, shape, stages: int) -> dict:
    """nnU-Net's plan (its rules, on the median training scan), in mm: the cell of every stage along each axis and the
    training tile. The tile is the median scan shaved to 160^3 voxels (its physically longest axis, 1/16 at a time); an
    axis halves while it is at most twice the finest and keeps >= 4 cells in the tile."""
    size = [int(n) for n in shape]
    while math.prod(size) > 160 ** 3:
        i = max(range(3), key=lambda j: size[j] * spacing[j])
        size[i] -= max(1, size[i] // 16)
    cur, cum = [float(s) for s in spacing], [[1, 1, 1]]
    while len(cum) < stages:
        st = [2 if c <= 2 * min(cur) and n // (2 * a) >= 4 else 1 for c, n, a in zip(cur, size, cum[-1])]
        if st == [1, 1, 1]:
            break
        cur, cum = [c * t for c, t in zip(cur, st)], cum + [[a * t for a, t in zip(cum[-1], st)]]
    return {"cell_mm": [[round(a * float(s), 4) for a, s in zip(c, spacing)] for c in cum],
            "tile_mm": [round(max(b, round(n / b) * b) * float(s), 4) for n, b, s in zip(size, cum[-1], spacing)]}


def cells(plan: dict, spacing) -> list[list[int]]:
    """Voxels per cell of every stage on a scan of this spacing, along each axis: stage 0 the voxel, each stage a whole
    multiple of the one below (cells nest exactly) and the closest to the plan's mm. Nothing is resampled."""
    ks = [[1, 1, 1]]
    for mm in plan["cell_mm"][1:]:
        ks.append([k * max(1, math.floor(m / (k * float(s)) + 0.5)) for k, m, s in zip(ks[-1], mm, spacing)])
    return ks


def grain_stages(plan: dict, grains) -> dict:
    """{grain: stage}: each grain goes to the stage (>= 1) whose cells are the closest in size, if within a factor 2;
    one grain per stage. Horus reads that grain on exactly the stage's cells."""
    sides = [math.prod(mm) ** (1 / 3) for mm in plan["cell_mm"]]
    out = {}
    for g in grains:
        s = min(range(1, len(sides)), key=lambda i: abs(math.log(sides[i] / g)), default=None)
        if s is not None and abs(math.log(sides[s] / g)) <= math.log(2) and s not in out.values():
            out[g] = s
    return out


def side(k, spacing) -> float:
    """The side (mm) of a cell of k voxels: what Horus.encode's grain scales the embedding with."""
    return math.prod(a * float(s) for a, s in zip(k, spacing)) ** (1 / 3)


@functools.lru_cache(maxsize=4096)
def _taps(s: float, radius: float, rank: int, dev) -> torch.Tensor:
    """[2J + 1, rank]: per voxel at offsets -J..J (spacing s mm), the integral of each cubic B-spline of the window
    [-radius, radius] mm over that voxel's part of it, divided by the window (midpoint rule on the window, 0.01 mm:
    the taps of every spacing sum to the same integrals)."""
    J = math.ceil((radius + s / 2) / s) - 1
    Q = max(64, math.ceil(2 * radius / 0.01))
    t = (torch.arange(Q, device=dev, dtype=torch.float64) + 0.5) * (2 * radius / Q) - radius
    idx = torch.floor((t + (J + 0.5) * s) / s).long().clamp(0, 2 * J)
    phi = bspline_basis((t + radius) / (2 * radius), rank)
    return torch.zeros(2 * J + 1, rank, device=dev, dtype=torch.float64).index_add_(0, idx, phi).float() / Q


@functools.lru_cache(maxsize=1024)
def _children(n: int, dev) -> torch.Tensor:
    """[n, 2]: the mean over each of n children of the two linear B-splines of the parent cell's own coordinate."""
    c = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n
    return torch.stack([1 - c, c], 1)


class MMConv(nn.Module):
    """A convolution with a kernel continuous in mm (cubic B-splines over a window of +-radius mm, separable), on a grid
    of any spacing: each tap is the kernel's integral over its cell, so the same weights act on every spacing (a
    constant input gives the same output) and a coarse axis gets fewer taps. Horus's tokenizer, as a convolution."""

    def __init__(self, cin: int, cout: int, radius: float, rank: int = 4):
        super().__init__()
        self.radius, self.rank = radius, rank
        self.G = nn.Parameter(torch.randn(cout, cin, rank, rank, rank) * rank ** 1.5 / cin ** 0.5)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x: torch.Tensor, spacing) -> torch.Tensor:
        P = [_taps(float(s), self.radius, self.rank, x.device) for s in spacing]
        with torch.autocast(x.device.type, enabled=False):
            w = torch.einsum("oiabc,xa,yb,zc->oixyz", self.G, *P)
        return F.conv3d(x, w.to(x.dtype), self.bias.to(x.dtype), padding=[(len(p) - 1) // 2 for p in P])


class Nest(nn.Module):
    """Between a grid of cells and the grid of their parents (r children per axis, any r): a kernel continuous over the
    parent cell (linear in its own coordinate), averaged over each child. Down: the children -> their parent (a
    convolution of stride r); up: the parent -> its children (the transposed one). The same weights for every r."""

    def __init__(self, cin: int, cout: int, up: bool):
        super().__init__()
        self.up = up
        self.G = nn.Parameter(torch.randn(*((cin, cout) if up else (cout, cin)), 2, 2, 2) * 8 ** 0.5 / cin ** 0.5)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x: torch.Tensor, r) -> torch.Tensor:
        P = [_children(int(n), x.device) for n in r]
        with torch.autocast(x.device.type, enabled=False):
            w = torch.einsum("ioabc,xa,yb,zc->ioxyz", self.G, *P)
        if self.up:
            return F.conv_transpose3d(x, w.to(x.dtype), self.bias.to(x.dtype), stride=tuple(r))
        return F.conv3d(x, (w / math.prod(r)).to(x.dtype), self.bias.to(x.dtype), stride=tuple(r))


class Block(nn.Module):
    """nnU-Net's conv, InstanceNorm, LeakyReLU; the conv an MMConv (on a spacing) or a Nest (on a ratio)."""

    def __init__(self, conv: nn.Module, cout: int):
        super().__init__()
        self.conv, self.norm = conv, nn.InstanceNorm3d(cout, affine=True)

    def forward(self, x: torch.Tensor, arg) -> torch.Tensor:
        return F.leaky_relu(self.norm(self.conv(x, arg)), 0.01)


class UNet(nn.Module):
    """nnU-Net's U-Net (two conv blocks per stage, deep supervision at stages 1 and 2) on the cell grids of a plan.
    tokens: {stage: number of token maps} (grains x blocks) added to the encoder's feature of that stage."""

    def __init__(self, plan: dict, widths, n_out: int, dim: int, tokens: dict):
        super().__init__()
        w = list(widths)[:len(plan["cell_mm"])]
        R = [1.5 * min(mm) for mm in plan["cell_mm"]]    # three cells across on the plan's finest axis: nnU-Net's 3^3
        conv = lambda s, a, b: Block(MMConv(a, b, R[s]), b)
        self.down = nn.ModuleList([nn.ModuleList([conv(0, 1, w[0]), conv(0, w[0], w[0])])] +
                                  [nn.ModuleList([Block(Nest(w[s - 1], w[s], False), w[s]), conv(s, w[s], w[s])])
                                   for s in range(1, len(w))])
        self.up = nn.ModuleList(Nest(w[s + 1], w[s], True) for s in range(len(w) - 1))
        self.dec = nn.ModuleList(nn.ModuleList([conv(s, 2 * w[s], w[s]), conv(s, w[s], w[s])]) for s in range(len(w) - 1))
        self.out = nn.Conv3d(w[0], n_out, 1)
        self.ds = nn.ModuleDict({str(s): nn.Conv3d(w[s], n_out, 1) for s in (1, 2) if s < len(w) - 1})
        self.tok = nn.ModuleDict({str(s): nn.Linear(n * dim, w[s]) for s, n in tokens.items() if 0 < s < len(w)})
        for p in self.tok.values():   # zero at the start: the U-Net alone, the tokens enter as they help
            nn.init.zeros_(p.weight), nn.init.zeros_(p.bias)

    def forward(self, x: torch.Tensor, spacing, ks, toks: dict) -> tuple[torch.Tensor, dict]:
        """x [B, 1, *T] voxels (T a multiple of ks[-1]); ks: voxels per cell of every stage; toks {stage: [M, B, *grid,
        d]}: token maps on the stage's cells of the tile, zero where not read -> logits [B, n_out, *T] and the deep
        supervision's {stage: [B, n_out, *grid]}."""
        sp = [[k * float(s) for k, s in zip(kk, spacing)] for kk in ks]
        ratio = lambda s: [q // p for p, q in zip(ks[s - 1], ks[s])]
        h, skips = x, []
        for s, (a, b) in enumerate(self.down):
            h = b(a(h, sp[0] if s == 0 else ratio(s)), sp[s])
            if str(s) in self.tok and s in toks:
                t = toks[s]
                read = (t.abs().sum(-1) > 0).any(0)[..., None]                     # [B, *grid, 1]
                t = F.layer_norm(t.float(), t.shape[-1:])                          # per map, as the probe's
                f = self.tok[str(s)](t.permute(1, 2, 3, 4, 0, 5).flatten(-2)) * read
                h = h + f.permute(0, 4, 1, 2, 3).to(h.dtype)
            skips.append(h)
        ds = {}
        for s in range(len(self.dec) - 1, -1, -1):
            h = torch.cat([self.up[s](h, ratio(s + 1)), skips[s]], 1)
            h = self.dec[s][1](self.dec[s][0](h, sp[s]), sp[s])
            if str(s) in self.ds:
                ds[s] = self.ds[str(s)](h)
        return self.out(h), ds


def window(v: torch.Tensor, lo, n, dim: int = 0, fill: float = 0.0) -> torch.Tensor:
    """The box lo .. lo + n of v's three axes from `dim` (lo may be negative, the box may pass the end): `fill` outside."""
    out = v.new_full((*v.shape[:dim], *n, *v.shape[dim + 3:]), fill)
    src = [slice(max(l, 0), min(l + m, s)) for l, m, s in zip(lo, n, v.shape[dim:dim + 3])]
    if all(a.stop > a.start for a in src):
        dst = tuple(slice(a.start - l, a.stop - l) for a, l in zip(src, lo))
        out[(slice(None),) * dim + dst] = v[(slice(None),) * dim + tuple(src)]
    return out


def pool_labels(t: torch.Tensor, k, n: int) -> torch.Tensor:
    """Labels [*T] (-1 ignored) -> one per cell of k voxels: its most frequent foreground class if it holds any (small
    structures survive), else background if it holds any, else -1."""
    k, best, cnt = tuple(k), None, None
    for c in range(1, n):
        f = F.avg_pool3d((t == c).float()[None, None], k, k)[0, 0]
        best = torch.where(f > cnt, c, best) if best is not None else torch.where(f > 0, c, 0)
        cnt = torch.maximum(cnt, f) if cnt is not None else f
    bg = F.avg_pool3d((t == 0).float()[None, None], k, k)[0, 0] > 0
    return torch.where(cnt > 0, best, torch.where(bg, 0, -1))


def gaussian(ext, dev) -> torch.Tensor:
    """nnU-Net's sliding-window weights: a Gaussian of sigma 1/8 of the window per axis, peak 1."""
    ax = [torch.exp(-0.5 * ((torch.arange(e, device=dev) - (e - 1) / 2) / (e / 8)) ** 2) for e in ext]
    return (ax[0][:, None, None] * ax[1][None, :, None] * ax[2][None, None]).clamp_min(1e-3)


def jitter(x: torch.Tensor) -> torch.Tensor:
    """nnU-Net's intensity augmentations, each with probability 0.15: brightness, contrast, gamma, Gaussian noise."""
    if random.random() < 0.15:
        x = x * random.uniform(0.75, 1.25)
    if random.random() < 0.15:
        m = x.mean()
        x = (x - m) * random.uniform(0.75, 1.25) + m
    if random.random() < 0.15:
        lo, hi = x.min(), x.max()
        x = ((x - lo) / (hi - lo).clamp_min(1e-6)) ** random.uniform(0.7, 1.5) * (hi - lo) + lo
    if random.random() < 0.15:
        x = x + torch.randn_like(x) * random.uniform(0, 0.1)
    return x


class UNetDense:
    """Encoder + U-Net head on tiles of the native voxels, snapped to the last stage's cells (so every cell of every
    stage lies whole in its tile, and the tile's tokens are an exact slice of the whole-scan read)."""

    def __init__(self, encoder: Horus, net: UNet, a, layers, stage: dict, n_out: int):
        self.encoder, self.net, self.layers, self.plan, self.stage, self.n_out = encoder, net, layers, a.plan, stage, n_out
        self.grains, self.curves = list(stage), parse_list(a.curves, str)
        self.whole = [g for g in self.grains if g >= a.crop_read_below]
        self.cache = None if any(p.requires_grad for p in encoder.parameters()) else a.cache
        self.fine_box, self.augment, self.task = a.fine_box, a.augment, a.task

    def ks(self, spacing) -> dict:
        """{grain: voxels per cell of its stage} on a scan of this spacing."""
        k = cells(self.plan, spacing)
        return {g: k[s] for g, s in self.stage.items()}

    def tile(self, volume, spacing, t=None):
        """(cells per stage, tile corner and size in last-stage cells): random, or with probability 1/3 (t given)
        centered on a voxel of a random class present (regression: of the foreground)."""
        ks = cells(self.plan, spacing)
        kS = ks[-1]
        grid = [math.ceil(n / k) for n, k in zip(volume.shape, kS)]
        size = [min(max(1, round(m / (k * float(s)))), n) for m, k, s, n in zip(self.plan["tile_mm"], kS, spacing, grid)]
        lo = [random.randint(0, n - s) for n, s in zip(grid, size)]
        if t is not None and random.random() < 1 / 3:
            if self.task == "regression":
                idx = (volume > self.encoder.fg_threshold).nonzero()
            else:
                present = t.unique()
                present = present[present > 0]
                idx = (t == present[random.randrange(len(present))]).nonzero() if len(present) else present[:0, None]
            if len(idx):
                v = idx[random.randrange(len(idx))].tolist()
                lo = [min(max(p // k - s // 2, 0), n - s) for p, k, s, n in zip(v, kS, size, grid)]
        return ks, lo, size

    def logits(self, scan, z, maps: dict, ks, lo, size, fine: bool = False, flips=(), aug: bool = False):
        """Logits [n_out, *T] on the tile's voxels and the deep supervision's {stage: [n_out, *grid]}. z: the scan
        z-scored; maps: token maps read on the stages' cells (`read` with ks; whole-scan, or trimmed with an origin);
        fine: read the other grains on a box of --fine-box mm at the tile's center (training)."""
        volume, spacing = scan
        v0 = [l * k for l, k in zip(lo, ks[-1])]
        ext = [s * k for s, k in zip(size, ks[-1])]
        toks = {}
        for g, s in self.stage.items():
            if g in maps:
                tok, origin = maps[g]["tokens"], maps[g].get("origin", [0, 0, 0])
            elif fine:
                mid = [min(v + e // 2, n - 1) for v, e, n in zip(v0, ext, volume.shape)]
                h = [max(1, round(self.fine_box / 2 / float(sp))) for sp in spacing]
                box = torch.zeros(volume.shape, dtype=torch.bool, device=volume.device)
                box[tuple(slice(max(m - r, 0), m + r) for m, r in zip(mid, h))] = True
                r = self.encoder.encode(volume, spacing, side(ks[s], spacing), self.curves, box, layers=self.layers,
                                        trim=True, k=ks[s])
                tok, origin = r["tokens"], r["origin"]
            else:
                continue
            c0 = [v // k - o for v, k, o in zip(v0, ks[s], origin)]
            toks[s] = window(tok, c0, [e // k for e, k in zip(ext, ks[s])], dim=1)[:, None]   # [M, 1, *grid, d]
        x = window(z, v0, ext)[None, None]
        if aug:
            x = jitter(x)
        for ax in flips:
            x, toks = x.flip(2 + ax), {s: t.flip(2 + ax) for s, t in toks.items()}
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            o, ds = self.net(x, spacing, ks, toks)
        return o[0].float(), {s: d[0].float() for s, d in ds.items()}

    def loss(self, scan, t, maps, loss_fn) -> torch.Tensor:
        """One training tile: the loss of the output plus nnU-Net's deep supervision (0.5, 0.25)."""
        volume, spacing = scan
        z = (volume - volume.mean()) / volume.std().clamp_min(1e-6)
        ks, lo, size = self.tile(volume, spacing, t)
        flips = [ax for ax in range(3) if self.augment and random.random() < 0.5]
        o, ds = self.logits(scan, z, maps, ks, lo, size, fine=True, flips=flips, aug=self.augment)
        pad = float("nan") if self.task == "regression" else -1                 # past the scan: left out of the loss
        tt = window(t, [l * k for l, k in zip(lo, ks[-1])], [s * k for s, k in zip(size, ks[-1])], fill=pad)
        for ax in flips:
            tt = tt.flip(ax)
        loss = loss_fn(o, tt)
        if self.task != "regression":
            for s, d in ds.items():
                loss = loss + 0.5 ** s * loss_fn(d, pool_labels(tt, [q // p for p, q in zip(ks[0], ks[s])], self.n_out))
        return loss

    @torch.no_grad()
    def sliding(self, scan, maps) -> torch.Tensor:
        """Logits [n_out, X, Y, Z] on the scan's voxels: windows of the tile with half overlap, Gaussian weights."""
        volume, spacing = scan
        z = (volume - volume.mean()) / volume.std().clamp_min(1e-6)
        ks, _, size = self.tile(volume, spacing)
        kS = ks[-1]
        grid = [math.ceil(n / k) for n, k in zip(volume.shape, kS)]
        ext = [s * k for s, k in zip(size, kS)]
        w = gaussian(ext, volume.device)
        acc = torch.zeros(self.n_out, *[n * k for n, k in zip(grid, kS)], device=volume.device)
        cnt = torch.zeros(acc.shape[1:], device=volume.device)
        starts = [sorted({*range(0, n - s + 1, max(1, s // 2)), n - s}) for n, s in zip(grid, size)]
        for lo in itertools.product(*starts):
            o, _ = self.logits(scan, z, maps, ks, list(lo), size)
            box = tuple(slice(l * k, l * k + e) for l, k, e in zip(lo, kS, ext))
            acc[(slice(None), *box)] += o * w
            cnt[box] += w
        return (acc / cnt)[:, :volume.shape[0], :volume.shape[1], :volume.shape[2]]


# post-processing of a segmentation, chosen per class on the validation scans as nnU-Net does, extended: a threshold
# on the class probability (up to 8 outputs), components smaller than the 1st / 5th percentile of the training ones
# (in mm^3: the voxels differ from scan to scan), or only the largest component; 26-connected
TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def class_mask(sel, prob, tau=None, smin: float = 0.0, largest: bool = False, vox: float = 1.0) -> np.ndarray:
    """The voxels kept for a class. sel: argmax == the class; prob: its uint8 probability (needed with tau), which
    replaces sel by prob >= tau; then components of >= smin mm^3 only, or the largest only; vox: mm^3 per voxel."""
    m = prob >= round(tau * 255) if tau is not None else sel
    if smin or largest:
        cc, n = ndimage.label(m, np.ones((3, 3, 3)))
        if n:
            sz = np.bincount(cc.ravel())[1:]
            m = np.concatenate([[False], np.arange(n) == sz.argmax() if largest else sz * vox >= smin])[cc]
    return m


def postproc(lab, q, rule: dict, vox: float) -> np.ndarray:
    """Apply {class: [tau, smin, largest]} to an argmax map; q: uint8 probabilities [n_out, ...] or None."""
    out = lab.copy()
    for c, (tau, smin, largest) in sorted(rule.items()):
        m = class_mask(lab == c, None if q is None else q[c], tau, smin, largest, vox)
        out[(out == c) & ~m] = 0
        out[m] = c
    return out


def class_crop(sel, prob, gt, ok, vox):
    """What choosing a class's rule needs from one scan, in the box of all it could keep or score (None if empty)."""
    u = sel | gt if prob is None else sel | gt | (prob >= round(TAUS[0] * 255))
    if not u.any():
        return None
    box = []
    for i in range(3):
        nz = np.flatnonzero(u.any(tuple(j for j in range(3) if j != i)))
        box.append(slice(nz[0], nz[-1] + 1))
    box = tuple(box)
    return sel[box], None if prob is None else prob[box], gt[box], ok[box], vox


def component_sizes(rows, classes, n: int = 20) -> dict:
    """{class: mm^3 of each of its 26-connected components} in the first n training label maps."""
    sizes = {c: [] for c in range(1, len(classes) + 1)}
    for _, target in rows[:n]:
        raw, vox = load_target(target).numpy(), float(np.prod(geometry(target)[1]))
        for c, vals in enumerate(classes, 1):
            cc, k = ndimage.label(np.isin(raw, vals), np.ones((3, 3, 3)))
            sizes[c] += (np.bincount(cc.ravel())[1:] * vox).tolist() if k else []
    return sizes


def choose_postproc(crops: dict, sizes: dict) -> dict:
    """crops {class: [class_crop of each val scan]}, sizes from component_sizes -> {class: [tau, smin, largest]} where
    it raises the pooled val Dice of the class."""
    def dice(rows, tau, smin, largest):
        tp = p = g = 0
        for sel, prob, gt, ok, vox in rows:
            m = class_mask(sel, prob, tau, smin, largest, vox) & ok
            tp, p, g = tp + (m & gt).sum(), p + m.sum(), g + (gt & ok).sum()
        return float(2 * tp / max(p + g, 1))

    rule = {}
    for c, rows in sorted(crops.items()):
        mins = sorted({0.0, *np.percentile(sizes[c], [1, 5]).tolist()}) if sizes.get(c) else [0.0]
        taus = [None, *TAUS] if rows[0][1] is not None else [None]
        cands = [(t, s, False) for t in taus for s in mins] + [(t, 0.0, True) for t in taus]   # [0]: nothing changed
        base, (d, best) = dice(rows, *cands[0]), max(((dice(rows, *x), x) for x in cands[1:]), key=lambda r: r[0])
        if d > base + 1e-4:
            rule[c] = list(best)
            print(f"post-processing class {c}: {best} val Dice {base:.4f} -> {d:.4f}", flush=True)
    return rule


def run(a, data: dict, fp: dict) -> None:
    """Train, validate and test a dense head; a: the options of horus.train, data {split: [(scan, label map)]},
    fp: the fingerprint of the training split."""
    out = Path(a.out)
    unet = a.head == "unet"
    # targets: classes, landmarks or value scale, from the training maps
    n_lm, mu, sd, classes = 0, 0.0, 1.0, None
    ignore = parse_list(a.ignore, int)
    if a.task == "regression":
        vals = torch.cat([load_target(t).flatten()[::97] for _, t in data["train"]])
        mu, sd = vals.mean().item(), vals.std().item() or 1.0
        n_out = 1
    else:
        found = sorted({int(v) for _, t in data["train"] for v in load_target(t).unique().tolist()} - {0, *ignore})
        if a.task == "landmarks":
            n_lm = max(found, default=0)
            n_out = n_lm + 1
        else:
            classes = [[int(v) for v in c.split("+")] for c in a.classes.split(",")] if a.classes else [[v] for v in found]
            n_out = len(classes) + 1
    print(f"task {a.task}: {n_out} outputs" + (f", classes {classes}" if classes else ""), flush=True)

    encoder = Horus.from_pretrained(a.model).cuda()
    enc_params = unfreeze(encoder, a.unfreeze)
    layers = parse_layers(a.layers, len(encoder.blocks))
    if unet:
        widths = parse_list(a.widths or WIDTHS, int)
        a.plan = a.plan if getattr(a, "plan", None) else unet_plan(fp["median_spacing_mm"], fp["median_shape"], len(widths))
        stage = grain_stages(a.plan, parse_list(a.grains))
        dropped = [g for g in parse_list(a.grains) if g not in stage]
        probe = UNet(a.plan, widths, n_out, encoder.dim, {s: len(layers) for s in stage.values()}).cuda()
        dense = UNetDense(encoder, probe, a, layers, stage, n_out)
        print(f"U-Net plan: cells {a.plan['cell_mm']} mm, tile {a.plan['tile_mm']} mm, widths {widths[:len(a.plan['cell_mm'])]}"
              f"; Horus at stages {stage}" + (f" (grains {dropped} match no stage)" if dropped else ""), flush=True)
    else:
        probe = Probe(len(parse_list(a.grains)) * len(layers), encoder.dim, n_out, a.head, a.channels).cuda()
        dense = Dense(encoder, probe, a, layers)
    ks = dense.ks if unet else lambda spacing: None
    fine_grains = [g for g in dense.grains if g not in dense.whole]
    cache_of = functools.partial(cache_files, dense.cache, dense.whole, layers, dense.curves,
                                 a.plan if unet else None, dense.stage if unet else None) if dense.cache else None
    load_fn = functools.partial(load_row, task=a.task, n_lm=n_lm, sphere_mm=a.sphere_mm, ignore=ignore,
                                cache_of=cache_of, classes=classes)

    def fine_read(scan, g, where):
        k = (ks(scan[1]) or {}).get(g)
        return encoder.encode(*scan, g if k is None else side(k, scan[1]), dense.curves, where, layers=layers,
                              trim=True, k=k)

    whole_maps = lambda path, scan, ready: read(encoder, path, dense.whole, layers, dense.curves, dense.cache, scan,
                                                ready, ks(scan[1]))

    def loss_fn(logit, t):
        if a.task == "regression":
            ok = ~t.isnan()
            return F.mse_loss(logit[0][ok], ((t - mu) / sd)[ok])
        t = t.long()
        ok = (t >= 0).float()
        ce = F.cross_entropy(logit[None], t[None], ignore_index=-1)
        p = logit.softmax(0)[1:] * ok
        oh = F.one_hot(t.clamp_min(0), n_out).permute(3, 0, 1, 2)[1:].float() * ok
        dice = 1 - ((2 * (p * oh).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + oh.sum((1, 2, 3)) + 1)).mean()
        return ce + dice

    def score(logit, t, pts, spacing, pred=None) -> float:
        if a.task == "regression":
            return (logit[0] * sd + mu - t).abs().mean().item()
        if a.task == "landmarks":
            sp, err = torch.tensor(spacing), []
            for i in range(n_lm):
                if not torch.isnan(pts[i]).any():
                    at = torch.stack(torch.unravel_index(logit[i + 1].argmax().cpu(), logit.shape[1:])).float()
                    err.append(((at - pts[i]) * sp).norm().item())
            return sum(err) / max(len(err), 1)
        pred, dices, ok = logit.argmax(0) if pred is None else pred, [], t >= 0
        for c in range(1, n_out):
            p, g = (pred == c) & ok, t == c
            if g.any() or p.any():
                dices.append((2 * (p & g).sum() / (p.sum() + g.sum())).item())
        return sum(dices) / max(len(dices), 1)

    def sliding(scan, whole, fine) -> torch.Tensor:
        """Logits [n_out, X, Y, Z] on the voxels, by windows of the crop size with half overlap."""
        if unet:
            return dense.sliding(scan, whole)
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
    raw_label = torch.tensor([0] + [c[0] for c in classes]) if classes else None   # class -> a label value

    def evaluate(rows, save_dir=None, rule=None, crops=None) -> tuple[float, list]:
        """Mean and per-scan scores. rule: a post-processing ({} for none), then each scan scores (post-processed,
        raw) and the mean is of the first; crops: a dict to fill with each class's class_crop, to choose one."""
        probe.eval()
        per = []
        with torch.no_grad():
            for path, (volume, spacing), t, pts, ready in loader(rows, load_fn, a.workers):
                scan, t = (volume.cuda(), spacing), t.cuda()                   # everything on the GPU from here
                logit = predict_scan(path, scan, ready)
                per.append(score(logit, t, pts, scan[1]))
                pred = logit.argmax(0) if a.task != "regression" else None
                if rule is not None or crops is not None:                     # on the CPU, as uint8 probabilities
                    lab, vox = pred.cpu().numpy(), float(np.prod(spacing))
                    q = (logit.softmax(0) * 255).round().byte().cpu().numpy() if n_out <= 8 else None
                    if crops is not None:
                        tt = t.cpu().numpy()
                        for c in range(1, n_out):
                            r = class_crop(lab == c, None if q is None else q[c], tt == c, tt >= 0, vox)
                            if r is not None:
                                crops.setdefault(c, []).append(r)
                    if rule is not None:
                        pred = torch.from_numpy(postproc(lab, q, rule, vox)).to(t.device)
                        per[-1] = (score(logit, t, pts, scan[1], pred), per[-1])
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    if a.task == "regression":
                        pred = logit[0] * sd + mu
                    else:
                        pred = pred.cpu()
                        pred = (raw_label[pred] if raw_label is not None else pred).to(torch.int16)
                    save_like(pred, path, save_dir / (Path(path).name.split(".")[0] + "_pred.nii.gz"))
        probe.train()
        first = [p if rule is None else p[0] for p in per]
        return sum(first) / max(len(first), 1), per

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
    opt = optimizer(groups, a.optimizer, a.weight_decay, a.optimizer_args)
    sched = warmup_cosine(opt, a.max_steps, hold=a.head_first)
    stop = EarlyStop(a.patience, higher)
    stream = iter(loader(data["train"], load_fn, a.workers, shuffle=True))
    print(f"{len(data['train'])} train / {len(data['val'])} val scans, grains {dense.grains} (whole scan: {dense.whole}, "
          f"selective: {fine_grains}), layers {layers}, {sum(p.numel() for p in probe.parameters()) / 1e6:.1f}M head and "
          f"{sum(p.numel() for p in enc_params) / 1e6:.1f}M encoder parameters trainable; {a.max_steps} steps of "
          f"{a.batch} crops, {type(opt).__name__} lr {a.lr:g}, weight decay {a.weight_decay:g}", flush=True)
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
                if unet:
                    loss = loss + dense.loss(scan, t, whole, loss_fn) / a.batch
                    continue
                lo, size, vox, k2, fine = crop(*scan, t)
                logit = dense.logits(scan, whole, lo, size, fine)
                logit = F.interpolate(logit[None], scale_factor=tuple(float(q) for q in k2), mode="trilinear")[0]
                tt = t[vox]
                loss = loss + loss_fn(logit[:, :tt.shape[0], :tt.shape[1], :tt.shape[2]].float(), tt) / a.batch
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(trainable, a.clip)
        opt.step(), opt.zero_grad(set_to_none=True), sched.step()
        ck.save(step)
        if step % 10 == 0 or step <= 3:
            print(f"step {step} loss {total:.4f} {time.time() - tick:.1f} s/step, peak "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
        if step % a.eval_every == 0 or step == a.max_steps:
            tick = time.time()
            m, _ = evaluate(data["val"])
            better, done = stop.step(m)
            print(f"step {step} val {metric} {m:.4f}{' *' if better else ''} ({time.time() - tick:.0f} s)", flush=True)
            if better:
                enc_state = {k: v.detach().cpu() for k, v in encoder.named_parameters() if v.requires_grad}
                torch.save({"probe": probe.state_dict(), "encoder": enc_state, "args": vars(a), "n_out": n_out,
                            "target": (mu, sd), "classes": classes}, out / "best.pt")
                (out / "best.json").write_text(json.dumps({"step": step, metric: m}, indent=1))
            ck.save(step, done, now=True)
            if done:
                print(f"early stop at step {step}", flush=True)
                break

    if "test" in data:
        best = torch.load(out / "best.pt", weights_only=False)
        probe.load_state_dict(best["probe"])
        encoder.load_state_dict(best["encoder"], strict=False)
        rule, cols = None, [metric]
        if a.postproc and a.task == "segmentation":
            tick, crops = time.time(), {}
            evaluate(data["val"], crops=crops)
            rule, cols = choose_postproc(crops, component_sizes(data["train"], classes)), [metric, metric + "_raw"]
            (out / "postproc.json").write_text(json.dumps(rule, indent=1))
            print(f"post-processing chosen on val: {rule or 'none'} ({time.time() - tick:.0f} s)", flush=True)
        _, per = evaluate(data["test"], out / "test_predictions" if a.save_preds else None, rule)
        per = [list(s) if rule is not None else [s] for s in per]
        means = {k: sum(s[i] for s in per) / max(len(per), 1) for i, k in enumerate(cols)}
        (out / "test.json").write_text(json.dumps(means, indent=1))
        with open(out / "test_scores.csv", "w", newline="") as f:
            csv.writer(f).writerows([["path", *cols], *[[p, *s] for (p, _), s in zip(data["test"], per)]])
        print("test " + ", ".join(f"{k} {v:.4f}" for k, v in means.items()), flush=True)
