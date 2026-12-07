"""Horus encoder: a continuous kernel embeds cubic cells of native voxels (any spacing, any cell size), and a hybrid
stack of Gated DeltaNet-2 and attention blocks reads them along space-filling curves."""
from __future__ import annotations

import math

import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .curves import keys

CHUNK = 1 << 16   # tokens per chunk of the token-wise layers at inference (caps the MLP's peak memory)


def _gdn2():
    """GatedDeltaNet2 from the official package, without running `lit_gpt/__init__` (it imports the language-model
    stack: lightning, flash-attn, tokenizers); gdn2.py itself needs only torch, einops and flash-linear-attention."""
    import importlib.util
    import sys
    import types

    try:
        if "lit_gpt" not in sys.modules and (spec := importlib.util.find_spec("lit_gpt")) is not None:
            pkg = types.ModuleType("lit_gpt")
            pkg.__path__ = list(spec.submodule_search_locations)
            sys.modules["lit_gpt"] = pkg
        from lit_gpt.gdn2 import GatedDeltaNet2
    except ImportError as e:
        raise ImportError("Horus needs the official Gated DeltaNet-2 (NVlabs/GatedDeltaNet-2, NVIDIA Source Code "
                          "License-NC) on the Python path; see README, Installation.") from e
    _fla_fixes()
    return GatedDeltaNet2


_FIXED = []


def _fla_fixes() -> None:
    """FLA 0.4.2 recompiles and re-benchmarks some Triton kernels for every new sequence length (an autotune key that
    the kernels never read) and recomputes chunk indices several times per block. Pinned and cached here: same values,
    one compile per width instead of one per scan."""
    if _FIXED:
        return
    import sys
    import weakref

    from fla.modules import fused_norm_gate, l2norm
    from fla.modules.conv.triton import kernels
    from fla.ops.utils import index
    from triton.runtime.autotuner import Autotuner, Heuristics

    old, cache = index.prepare_chunk_indices, {}

    def prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
        key = (id(cu_seqlens), chunk_size)
        if (hit := cache.get(key)) is not None and hit[0]() is cu_seqlens:
            return hit[1]
        n = (cu_seqlens[1:] - cu_seqlens[:-1] + chunk_size - 1) // chunk_size
        tot, dev = int(n.sum()), n.device
        seq = torch.repeat_interleave(torch.arange(len(n), device=dev), n, output_size=tot)
        out = torch.stack([seq, torch.arange(tot, device=dev) - (n.cumsum(0) - n)[seq]], 1).to(cu_seqlens)
        if len(cache) > 4096:
            cache.clear()
        cache[key] = (weakref.ref(cu_seqlens), out)
        return out

    for m in list(sys.modules.values()):
        if getattr(m, "prepare_chunk_indices", None) is old:
            m.prepare_chunk_indices = prepare_chunk_indices
    for mod in (kernels, fused_norm_gate, l2norm):
        for name, h in list(vars(mod).items()):
            if isinstance(h, Autotuner) and "NB" in h.keys:
                h = Heuristics(h, h.arg_names, {})
                setattr(mod, name, h)
            if isinstance(h, Heuristics) and isinstance(h.fn, Autotuner) and "NB" in h.fn.keys:
                h.values["NB"] = lambda _: 1
    _FIXED.append(True)


def bspline_basis(u: torch.Tensor, m: int, p: int = 3) -> torch.Tensor:
    """[n] points in [0, 1] -> [n, m] clamped B-splines of degree p on uniform knots (Cox-de Boor)."""
    inner = torch.linspace(0, 1, m - p + 1, device=u.device)[1:-1]
    t = torch.cat([u.new_zeros(p + 1), inner, u.new_ones(p + 1)])
    u = u.clamp(0, 1 - 1e-6)
    B = ((t[None, :-1] <= u[:, None]) & (u[:, None] < t[None, 1:])).float()
    for q in range(1, p + 1):
        lo, hi = t[: len(t) - q - 1], t[q: len(t) - 1]
        left = torch.where(hi > lo, (u[:, None] - lo) / (hi - lo).clamp_min(1e-12), u.new_zeros(()))
        lo2, hi2 = t[1: len(t) - q], t[q + 1:]
        right = torch.where(hi2 > lo2, (hi2 - u[:, None]) / (hi2 - lo2).clamp_min(1e-12), u.new_zeros(()))
        B = left * B[:, :-1] + right * B[:, 1:]
    return B


class KernelEmbed(nn.Module):
    """Cell embedding: a learned continuous kernel K, separable in cubic B-splines of the cell's own coordinate,
    integrated over the physical extent of each native voxel:

        token = b + (1000 / c^3) * sum_voxels v * integral_voxel K,   c = cell side in mm.

    One set of parameters for every spacing and every cell size; nothing is resampled."""

    def __init__(self, d: int, rank: int = 16, quad_mm: float = 0.02):
        super().__init__()
        self.rank, self.quad_mm = rank, quad_mm
        self.G_unit = nn.Parameter(torch.randn(d, rank, rank, rank) * (0.5 * rank ** 1.5 / 1000))
        self.bias = nn.Parameter(torch.zeros(d))

    def weights(self, spacing, k, cell_mm: float) -> torch.Tensor:
        """spacing [3] mm, k [3] voxels per cell axis -> W [k0*k1*k2, d] (the voxel order of `patchify`)."""
        dev = self.G_unit.device
        with torch.autocast(dev.type, enabled=False):
            px, py, pz = [self._axis(float(s), int(n), dev) for s, n in zip(spacing, k)]
            w = torch.einsum("dabc,xa,yb,zc->xyzd", self.G_unit.float(), px, py, pz)
        return w.reshape(-1, self.G_unit.shape[0]) * (1000 / cell_mm ** 3)

    def _axis(self, s: float, n: int, dev) -> torch.Tensor:
        """[n, rank]: integral of the basis over each voxel of one axis (midpoint rule on quad_mm sub-intervals)."""
        q = max(1, math.ceil(s / self.quad_mm))
        t = (torch.arange(n * q, device=dev, dtype=torch.float32) + 0.5) * (s / q)
        return bspline_basis(t / (n * s), self.rank).view(n, q, self.rank).mean(1) * s

    def forward(self, cells: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """[N, P] native voxel values -> [N, d] (fp32)."""
        with torch.autocast(cells.device.type, enabled=False):
            return cells.float() @ w.float() + self.bias.float()


class TokenConv3D(nn.Module):
    """Depthwise 3x3x3 convolution over each sequence's tokens on their cell grid (a conditional positional encoding
    before every attention block); neighbours found by coordinate, absent ones count as 0."""

    def __init__(self, d: int):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.zeros(27, d)), nn.Parameter(torch.zeros(d))
        off = torch.stack(torch.meshgrid(*(torch.arange(-1, 2),) * 3, indexing="ij"), -1).view(-1, 3)
        self.register_buffer("off", off, persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        """x [T, d], pos [T, 3] cell coordinates, cu int32 [n+1] sequence offsets -> the update [T, d]."""
        T, dev = len(x), x.device
        seq = torch.searchsorted(cu[1:].long(), torch.arange(T, device=dev), right=True)
        p = pos.long() + 1
        M = int(p.max()) + 2
        key = lambda q: ((seq * M + q[..., 0]) * M + q[..., 1]) * M + q[..., 2]
        sk, order = key(p).sort()
        nk = key(p + self.off[:, None])                                     # [27, T]
        i = torch.searchsorted(sk, nk).clamp(max=T - 1)
        nbr = torch.where(sk[i] == nk, order[i], T)                          # T: no neighbour
        return _NbrConv.apply(x, nbr, self.w.to(x.dtype), self.b.to(x.dtype))


class _NbrConv(torch.autograd.Function):
    """out = b + sum_j x[nbr_j] * w_j, saving only x and the indices for backward (not 27 [T, d] products)."""

    @staticmethod
    def forward(ctx, x, nbr, w, b):
        xp = torch.cat([x, x.new_zeros(1, x.shape[1])])
        out = b.expand_as(x).clone()
        for j in range(len(nbr)):
            out.add_(xp[nbr[j]] * w[j])
        ctx.save_for_backward(x, nbr, w)
        return out

    @staticmethod
    def backward(ctx, g):
        x, nbr, w = ctx.saved_tensors
        xp = torch.cat([x, x.new_zeros(1, x.shape[1])])
        gx, gw = torch.zeros_like(xp), torch.empty_like(w)
        for j in range(len(nbr)):
            gx.index_add_(0, nbr[j], g * w[j])
            gw[j] = (xp[nbr[j]] * g).float().sum(0).to(w.dtype)
        return gx[:-1], None, gw, g.sum(0)


def _mlp(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """x + MLP(norm(x)); in chunks of tokens when no gradient flows (peak memory of 4d channels per chunk)."""
    if x.requires_grad or x.shape[-2] <= CHUNK:
        return x + block.ffn(block.ffn_norm(x))
    return torch.cat([c + block.ffn(block.ffn_norm(c)) for c in x.split(CHUNK, -2)], -2)


class GDN2Block(nn.Module):
    """Pre-norm Gated DeltaNet-2 token mixer + MLP; `rev` (an index reversing each sequence) reads it backwards."""

    def __init__(self, d: int, head_dim: int, num_heads: int, layer_idx: int):
        super().__init__()
        self.norm, self.ffn_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mix = _gdn2()(hidden_size=d, head_dim=head_dim, num_heads=num_heads, mode="chunk",
                           use_short_conv=True, layer_idx=layer_idx)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, cu: torch.Tensor, rev: torch.Tensor | None) -> torch.Tensor:
        y = self.norm(x)
        if torch.is_autocast_enabled(y.device.type):
            y = y.to(torch.get_autocast_dtype(y.device.type))
        if rev is None:
            m = self.mix(y, cu_seqlens=cu)[0]
        else:
            m = self.mix(y.index_select(1, rev), cu_seqlens=cu)[0].index_select(1, rev)
        return _mlp(self, x + m)


class AttnBlock(nn.Module):
    """Pre-norm full softmax attention within each sequence, output-gated, + MLP. No position encoding: the order comes
    from the GDN-2 blocks around it and the 3D position from the convolution before it."""

    def __init__(self, d: int, head_dim: int, num_heads: int):
        super().__init__()
        self.h, self.hd = num_heads, head_dim
        self.norm, self.ffn_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.g, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, cu: torch.Tensor, rev=None) -> torch.Tensor:
        y = self.norm(x[0])
        if torch.is_autocast_enabled(y.device.type):
            y = y.to(torch.get_autocast_dtype(y.device.type))
        T = len(y)
        q, k, v = self.qkv(y).view(1, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)    # [1, h, T, hd] each
        # one call per sequence, 4D so that a flash / memory-efficient kernel is used (memory linear in T)
        a = torch.cat([F.scaled_dot_product_attention(q[..., s:e, :], k[..., s:e, :], v[..., s:e, :])
                       for s, e in zip(cu[:-1].tolist(), cu[1:].tolist())], 2)
        x = x + self.o(torch.sigmoid(self.g(y)) * a[0].transpose(0, 1).reshape(T, -1))[None]
        return _mlp(self, x)


class Horus(nn.Module, PyTorchModelHubMixin, library_name="horus", repo_url="https://github.com/miccunifi/Horus",
            license="cc-by-nc-sa-4.0", tags=["mri", "medical-imaging", "3d", "foundation-model", "feature-extraction"]):
    """The Horus encoder. `encode` reads a scan at any grain (cell side in mm); `forward` reads token sequences.

    Hybrid stack: every `attn_every`-th block is attention, the others Gated DeltaNet-2. One stream, read in both
    directions: every other GDN-2 block reads its sequence backwards (`alternate_gdn`), or every odd block
    (`alternate`, the 1024-wide models)."""

    def __init__(self, d_model: int = 1024, depth: int = 16, head_dim: int = 64, num_heads: int = 16,
                 attn_every: int = 4, bidir: str = "alternate", rank: int = 16, curves: tuple = ("raster", "morton", "hilbert"),
                 fg_threshold: float = 0.05):
        super().__init__()
        assert bidir in ("alternate", "alternate_gdn"), bidir
        self.dim, self.curves, self.fg_threshold = d_model, list(curves), fg_threshold
        self.grad_checkpoint = False
        self.patch_embed = KernelEmbed(d_model, rank)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        attn = [(i + 1) % attn_every == 0 for i in range(depth)]
        self.blocks = nn.ModuleList(AttnBlock(d_model, head_dim, num_heads) if a else GDN2Block(d_model, head_dim, num_heads, i)
                                    for i, a in enumerate(attn))
        if bidir == "alternate":
            self.reads_back = [i % 2 == 1 for i in range(depth)]
        else:
            self.reads_back = [not a and sum(not b for b in attn[:i]) % 2 == 1 for i, a in enumerate(attn)]
        self.cpe = nn.ModuleDict({str(i): TokenConv3D(d_model) for i, a in enumerate(attn) if a})
        self.norm = nn.LayerNorm(d_model)

    # ------------------------------------------------------------------ sequences
    def forward(self, x: torch.Tensor, pos: torch.Tensor, cu: torch.Tensor, layers=None) -> torch.Tensor:
        """x [T, d] cell tokens of n sequences back to back in curve order, pos [T, 3] their cell coordinates,
        cu int32 [n+1] offsets -> [T, d] normed output of the last block, or [L, T, d] of the blocks in `layers`
        (1-based, one pass)."""
        total = len(x)
        want = [len(self.blocks)] if layers is None else [int(l) for l in layers]
        assert all(1 <= l <= len(self.blocks) for l in want), f"layers {want}: the model has {len(self.blocks)} blocks"
        if pad := max(65 - total, 0):   # GDN-2 switches kernel at <= 64 tokens: pad with a dummy sequence
            x, pos = F.pad(x, (0, 0, 0, pad)), torch.cat([pos, pos.new_zeros(pad, 3)])
            cu = torch.cat([cu, cu[-1:] + pad])
        k, c = torch.arange(len(x), device=x.device), cu.long()
        s = torch.searchsorted(c[1:], k, right=True)
        rev = c[s] + c[s + 1] - 1 - k                          # reverses each sequence in place
        h, kept = x[None], {}
        for i, blk in enumerate(self.blocks[:max(want)]):
            def step(h, i=i, blk=blk):
                if str(i) in self.cpe:
                    h = h + self.cpe[str(i)](h[0], pos, cu)[None]
                return blk(h, cu, rev if self.reads_back[i] else None)
            trains = torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in blk.parameters()))
            h = checkpoint(step, h, use_reentrant=False) if self.grad_checkpoint and trains else step(h)
            if i + 1 in want:
                kept[i + 1] = self._norm(h[0, :total])
        out = torch.stack([kept[l] for l in want])
        return out[0] if layers is None else out

    def _norm(self, h: torch.Tensor) -> torch.Tensor:
        if h.requires_grad or self.norm.weight.requires_grad and torch.is_grad_enabled():
            return self.norm(h)
        return torch.cat([self.norm(c) for c in h.split(CHUNK)])

    # ------------------------------------------------------------------ scans
    def encode(self, volume: torch.Tensor, spacing, grain: float = 16.0, curves=("hilbert",),
               cells: torch.Tensor | None = None, layers=None, trim: bool = False, k=None) -> dict:
        """Read a scan at `grain` mm: the one entry point to the model (every option is a parameter).

        volume [X, Y, Z] float values (horus.load), spacing [3] mm. Returns
          tokens [X', Y', Z', d] on the cell grid (zero where not read), fg [X', Y', Z'] foreground cells, and
          mean [d], the mean token over the foreground cells (the volume-level feature).
        layers: blocks to read (1-based), in one pass: tokens [L, X', Y', Z', d] and mean [L, d] (default: the last
        block, without the L axis).
        curves: the space-filling curves whose reads are averaged (default: Hilbert only; `model.curves`, the three
        curves of pretraining, at 3x the cost).
        cells: a boolean mask of the cells to read, on any grid: a voxel mask [X, Y, Z] (a region of
        interest) or a cell map of another grain (e.g. `fg` of a coarser read); a cell is read if the mask touches it.
        Each 26-connected group of cells is read as its own sequence (selective fine reading, or less memory).
        trim: return tokens and fg only on the bounding box of the cells read, which starts at cell `origin` [3].
        k: voxels per cell along each axis (default round(grain / spacing)), for grids that must nest exactly (the U-Net
        head); `grain` then only scales the embedding, so pass the cells' side, (prod k * spacing)^(1/3)."""
        dev = next(self.parameters()).device
        volume = volume.to(dev, torch.float32)
        k = [max(1, round(grain / float(s))) for s in spacing] if k is None else [int(v) for v in k]
        vox, grid = patchify(volume, k)
        fg = vox.mean(1) > self.fg_threshold
        xyz = torch.stack(torch.meshgrid(*(torch.arange(n, device=dev) for n in grid), indexing="ij"), -1).view(-1, 3)
        if cells is None:
            sel, lab = torch.arange(len(vox), device=dev), torch.zeros(len(vox), dtype=torch.long, device=dev)
        else:
            lab_grid = components(to_grid(cells.to(dev), grid))
            sel = lab_grid.view(-1).nonzero()[:, 0]
            lab = lab_grid.view(-1)[sel] - 1
        w = self.patch_embed.weights(spacing, k, grain)
        t = torch.cat([self.patch_embed(c, w) for c in vox[sel].split(CHUNK)])        # only the cells read
        q, out = xyz[sel], 0
        dims = torch.tensor(grid, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for c in curves:
                kk = keys(c, q, dims)
                o = (lab * (int(kk.max()) + 1) + kk).argsort()                  # group after group, each along c
                cu = F.pad(torch.bincount(lab).cumsum(0), (1, 0)).int()
                h = self(t[o], q[o], cu, layers).float()
                out = out + h[..., o.argsort(), :] / len(curves)
        lo = q.min(0).values if trim else torch.zeros(3, dtype=torch.long, device=dev)
        box = (q.max(0).values + 1 - lo).tolist() if trim else grid
        at = (((q - lo)[:, 0] * box[1]) + (q - lo)[:, 1]) * box[2] + (q - lo)[:, 2]
        tokens = out.new_zeros(*out.shape[:-2], box[0] * box[1] * box[2], self.dim).index_copy(-2, at, out)
        fg = fg.view(grid)[lo[0]:lo[0] + box[0], lo[1]:lo[1] + box[1], lo[2]:lo[2] + box[2]].reshape(-1)
        f = fg if cells is None else fg & torch.zeros_like(fg).index_fill_(0, at, True)
        f = f if f.any() else torch.zeros_like(fg).index_fill_(0, at, True)
        res = {"tokens": tokens.view(*out.shape[:-2], *box, -1), "fg": fg.view(box), "mean": tokens[..., f, :].mean(-2)}
        return {**res, "origin": lo.tolist()} if trim else res


def patchify(vol: torch.Tensor, k) -> tuple[torch.Tensor, list]:
    """[X, Y, Z] -> cells [N, k0*k1*k2] of k voxels per axis in raster order of the cell grid (ends zero-padded),
    and the grid [3]."""
    vol = F.pad(vol, [p for n, q in zip(reversed(vol.shape), reversed(k)) for p in (0, -n % q)])
    (gx, gy, gz), (a, b, c) = [n // q for n, q in zip(vol.shape, k)], k
    return vol.reshape(gx, a, gy, b, gz, c).permute(0, 2, 4, 1, 3, 5).reshape(gx * gy * gz, a * b * c), [gx, gy, gz]


def components(mask: torch.Tensor) -> torch.Tensor:
    """26-connected components of a boolean grid, on its device: labels 1..n (0 outside the mask). The largest
    index of each component spreads by 3x3x3 max-pooling until nothing changes."""
    m = mask.double()[None, None]
    lab = torch.arange(1, mask.numel() + 1, device=mask.device, dtype=torch.float64).view_as(m) * m
    while True:
        for _ in range(8):
            lab = F.max_pool3d(lab, 3, 1, 1) * m
        nxt = F.max_pool3d(lab, 3, 1, 1) * m
        if torch.equal(nxt, lab):
            break
        lab = nxt
    flat = lab.view(-1).long()
    inv = torch.unique(flat, return_inverse=True)[1]
    return (inv if (flat == 0).any() else inv + 1).view(mask.shape)


def to_grid(mask: torch.Tensor, grid) -> torch.Tensor:
    """A boolean mask on any grid covering the scan -> [*grid]: a cell is True if the mask is True anywhere in it.
    ponytail: grids are matched by index proportion, so a cell edge can be off by a fraction of a cell (the grids pad
    their ends differently); exact physical overlap if a use needs sub-cell precision."""
    m = mask.float()[None, None]
    m = F.interpolate(m, size=[max(a, b) for a, b in zip(m.shape[2:], grid)], mode="nearest")
    return F.adaptive_max_pool3d(m, list(grid))[0, 0] > 0
