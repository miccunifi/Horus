"""Multi-grain LeJEPA, the pretraining objective of Horus.

Each scan gives 2 global boxes (50-100% of its foreground box, read at 16 mm) and 6 local boxes (3-8 cells per side,
read at the grain of the iteration). Each box gives two views (A, B), each with its own box jitter, space-filling
curve, cube symmetry and intensity augmentation; with probability view_resample, views B read a copy of the scan
resampled to another spacing (rand_resample); view A is also masked in aligned cubes of cells. Embeddings are aligned
at four levels, each with its own projection head and SIGReg:
  view    the two views of a box;
  cube    the same 2^3 or 4^3 cells in A and B, where all of A's foreground cells there are masked;
  volume  every view of a scan against the mean of its global views;
  session every view of a session's scans against the mean of their global views.
loss = sum_l w_l [(1 - lam) I_l + lam S_l], I_l a mean squared distance, S_l SIGReg.
"""
from __future__ import annotations

import math
import torch
import torch.distributed as dist
import torch.distributed.nn
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .curves import keys, symmetries, transform
from .model import Horus, patchify


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regularization (Balestriero and LeCun, LeJEPA, 2025): Epps-Pulley statistic of
    random 1D projections against N(0, 1), averaged over directions."""

    def __init__(self, slices: int = 256, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.slices = slices
        t = torch.linspace(0, t_max, knots)
        w = torch.full((knots,), 2 * t_max / (knots - 1))
        w[[0, -1]] /= 2                                   # trapezoid on [0, t_max], doubled for the symmetric half
        phi = torch.exp(-t.square() / 2)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("w", w * phi, persistent=False)

    def forward(self, z: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """z [..., M, D] -> scalar; a test statistic, so it grows with M (rescaled by the caller)."""
        with torch.autocast(z.device.type, enabled=False):
            a = torch.randn(z.shape[-1], self.slices, device=z.device, generator=gen)
            a = a / a.norm(dim=0)
            xt = (z.double() @ a.double()).float().unsqueeze(-1) * self.t   # [..., M, S, T]
            err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()
            return ((err @ self.w) * z.shape[-2]).mean()


class Projector(nn.Sequential):
    """2d -> hidden -> hidden -> out, BatchNorm on batch statistics only (the loss is defined on them), in fp32."""

    def __init__(self, d_in: int, hidden: int, d_out: int):
        bn = lambda: nn.BatchNorm1d(hidden, track_running_stats=False)
        super().__init__(nn.Linear(d_in, hidden), bn(), nn.GELU(), nn.Linear(hidden, hidden), bn(), nn.GELU(),
                         nn.Linear(hidden, d_out))

    def forward(self, x):
        # ponytail: the whole head in fp32 (the released runs: bf16 linears, fp32 BatchNorm); a few small matmuls
        with torch.autocast(x.device.type, enabled=False):
            return super().forward(x.float())


def gather_rows(x: torch.Tensor) -> torch.Tensor:
    """Differentiable all-gather along dim -2 of tensors whose dim -2 differs per rank."""
    n = torch.tensor([x.shape[-2]], device=x.device)
    counts = [torch.zeros_like(n) for _ in range(dist.get_world_size())]
    dist.all_gather(counts, n)
    m = int(max(counts))
    parts = torch.distributed.nn.functional.all_gather(F.pad(x, (0, 0, 0, m - x.shape[-2])))
    return torch.cat([p[..., : int(c), :] for p, c in zip(parts, counts)], -2)


def cell_ids(p: torch.Tensor, grid: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Cell coords p [T,3] in grids [T,3] -> id of the aligned cube of c [T] cells per side holding each cell."""
    gc = (grid + c[:, None] - 1) // c[:, None]
    q = p // c[:, None]
    return (q[:, 0] * gc[:, 1] + q[:, 1]) * gc[:, 2] + q[:, 2]


def rand_resample(v: torch.Tensor, spacing, gen) -> tuple[torch.Tensor, list]:
    """A random acquisition of the same scan: trilinear to an isotropic spacing of 0.8-1.5 mm, in a quarter of the
    draws with one axis at 3-5 mm; at most about twice the native voxels. -> (volume, its spacing)."""
    sp = [float(z) for z in spacing]
    u = lambda lo, hi: float(torch.rand((), device=v.device, generator=gen)) * (hi - lo) + lo
    t = [u(0.8, 1.5)] * 3
    if u(0, 1) < 0.25:
        t[int(torch.randint(3, (), device=v.device, generator=gen))] = u(3.0, 5.0)
    f = math.prod(z / x for z, x in zip(sp, t)) ** (1 / 3)
    t = [x * max(1.0, f / 2 ** (1 / 3)) for x in t]           # finer targets coarsened to <= ~2x the voxels
    size = [max(1, round(n * z / x)) for n, z, x in zip(v.shape, sp, t)]
    out = F.interpolate(v.float()[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
    return out, [z * n / m for z, n, m in zip(sp, v.shape, size)]


class LeJEPA(nn.Module):
    def __init__(self, encoder: Horus, n_global: int = 2, n_local: int = 6, global_frac=(0.5, 1.0),
                 local_edge=(3, 8), jitter: float = 0.25, max_view_tokens: int = 4096, global_mm: float = 16.0,
                 view_resample: float = 0.5, mask_ratio=(0.2, 0.5), mask_cells=(1, 2),
                 gamma: float = 0.19, scale: float = 0.063, shift: float = 0.032, noise: float = 0.013,
                 levels=(2, 4), proj_hidden: int = 1024, proj_dim: int = 64, tokens_per_volume: int = 32,
                 lam: float = 0.076, sigreg_slices: int = 256, sigreg_knots: int = 17, sigreg_samples: int = 768,
                 weights: dict | None = None, max_packed_tokens: int = 262144, embed_chunk_voxels: int = 1 << 24):
        super().__init__()
        self.encoder = encoder
        self.n_global, self.n_local, self.global_frac, self.local_edge = n_global, n_local, global_frac, local_edge
        self.jitter, self.max_view_tokens, self.global_mm = jitter, max_view_tokens, float(global_mm)
        self.view_resample, self.mask_ratio = view_resample, mask_ratio
        self.aug = (gamma, scale, shift, noise)
        self.levels, self.tokens_per_volume, self.lam = [int(c) for c in levels], tokens_per_volume, lam
        self.sigreg_samples, self.max_packed_tokens, self.embed_chunk_voxels = sigreg_samples, max_packed_tokens, embed_chunk_voxels
        names = ["view", *(f"cube{c}" for c in self.levels), "volume", "session"]
        w = weights or {"view": 0.63, **{f"cube{c}": 1.0 for c in self.levels}, "volume": 0.63, "session": 0.63}
        self.weights = {n: w[n] / sum(w[m] for m in names) for n in names}   # 0.16 and 0.26 in the released runs
        # the heads read [h, h] (2d), a remnant of a two-stream encoder, kept so the recipe is the same
        self.heads = nn.ModuleDict({n: Projector(2 * encoder.dim, proj_hidden, proj_dim) for n in names})
        self.sigreg = SIGReg(sigreg_slices, sigreg_knots)
        perms, flips = symmetries()
        self.register_buffer("perms", perms, persistent=False)
        self.register_buffer("flips", flips, persistent=False)
        self.register_buffer("mask_cells", torch.tensor(mask_cells), persistent=False)

    # ------------------------------------------------------------------ views
    def cut(self, vol: torch.Tensor, spacing, mm: float, memo: dict) -> dict:
        """A scan read at cells of mm: cells [N, P], grid [3], voxels per cell k, kernel weights w, foreground fg [N]."""
        k = [max(1, round(mm / s)) for s in spacing]
        cells, grid = patchify(vol, k)
        key = (*spacing, *k, mm)
        if key not in memo:
            memo[key] = self.encoder.patch_embed.weights(spacing, k, mm)
        return {"cells": cells, "grid": torch.tensor(grid, device=vol.device), "k": k, "spacing": spacing,
                "w": memo[key], "fg": cells.mean(1) > self.encoder.fg_threshold}

    def _u(self, shape, lo, hi, gen):
        return torch.rand(shape, device=self.perms.device, generator=gen) * (hi - lo) + lo

    def _cap(self, e: torch.Tensor) -> torch.Tensor:
        """Box sides [..., 3] shrunk, aspect kept, to at most max_view_tokens cells."""
        s = (self.max_view_tokens / e.prod(-1, keepdim=True)).clamp(max=1) ** (1 / 3)
        return torch.where(s < 1, (e * s).floor().clamp_min(1), e)

    def views(self, scan: dict, n: int, glob: bool, gen) -> tuple[torch.Tensor, torch.Tensor]:
        """n boxes centred on foreground cells, two jittered views each -> corner, side [2n, 3] (A, B interleaved)."""
        g, fg = scan["grid"], scan["fg"]
        if glob:   # a fraction (in volume) of the foreground's bounding box
            f = fg.view(*g.tolist())
            ax = [f.any(2).any(1), f.any(2).any(0), f.any(1).any(0)]
            ext = torch.stack([x.nonzero()[[0, -1], 0].diff()[0] + 1 if x.any() else gg for x, gg in zip(ax, g)])
            e = self._cap((ext * self._u((n, 1), *self.global_frac, gen) ** (1 / 3)).round())
        else:      # per-axis log-uniform sides
            e = self._u((n, 3), *torch.tensor(self.local_edge, dtype=torch.float).log().tolist(), gen).exp().round()
        e = e.clamp_min(1).minimum(g).long()
        j = torch.multinomial(fg.float() + 1e-6, n, replacement=True, generator=gen)
        centre = torch.stack([j // (g[1] * g[2]), j // g[2] % g[1], j % g[2]], -1)
        corner = (centre - e // 2).clamp(min=0).minimum(g - e)
        # two views per box: side scaled by e^u and corner shifted by u * side, |u| <= jitter
        e2 = (e[:, None] * self._u((n, 2, 3), -self.jitter, self.jitter, gen).exp()).round().clamp_min(1)
        e2 = self._cap(e2).minimum(g).long()
        c2 = corner[:, None] + (self._u((n, 2, 3), -self.jitter, self.jitter, gen) * e[:, None]).round().long()
        return c2.clamp(min=0).minimum(g - e2).view(-1, 3), e2.view(-1, 3)

    def _embed(self, cells, rows, view, w, aug, seed):
        """Cells `rows` augmented with their view's parameters -> tokens. Checkpointed (memory follows tokens, not
        voxels); the noise comes from `seed`, so the recomputation is identical."""
        gamma, scale, shift, noise = (a[view][:, None] for a in aug)
        v = cells[rows]
        v = v.sign() * v.abs() ** gamma * scale + shift
        v = v + torch.randn(v.shape, device=v.device, generator=torch.Generator(v.device).manual_seed(seed)) * noise
        return self.encoder.patch_embed(v, w)

    def read(self, scans: list[dict], vol: torch.Tensor, corner: torch.Tensor, side: torch.Tensor, gen) -> dict:
        """Views (scan vol [V], box corner and side [V, 3]; a scan's views contiguous, A, B interleaved) -> per token,
        views packed one after the other, each along its curve: view tv, cell coords pxyz, its scan's grid, foreground,
        mask, and the encoder output bi [T, 2d]."""
        dev, nv = corner.device, len(corner)
        n = side.prod(-1)
        lens = n.tolist()
        tot = sum(lens)
        tv = torch.repeat_interleave(torch.arange(nv, device=dev), n, output_size=tot)
        j, e = torch.arange(tot, device=dev) - (n.cumsum(0) - n)[tv], side[tv]
        box = torch.stack([j // (e[:, 1] * e[:, 2]), j // e[:, 2] % e[:, 1], j % e[:, 2]], -1)
        sym = torch.randint(len(self.perms), (nv,), device=dev, generator=gen)[tv]
        curve = torch.randint(len(self.encoder.curves), (nv,), device=dev, generator=gen)[tv]
        local, dims = transform(box, e, self.perms[sym], self.flips[sym])
        key = torch.zeros_like(j)
        for i, name in enumerate(self.encoder.curves):
            key = torch.where(curve == i, keys(name, local, dims), key)
        order = key.argsort()
        order = order[tv[order].argsort(stable=True)]           # views kept in place, each along its curve
        local, pxyz = local[order], corner[tv] + box[order]
        grid = torch.stack([s["grid"] for s in scans])[vol[tv]]
        idx = (pxyz[:, 0] * grid[:, 1] + pxyz[:, 1]) * grid[:, 2] + pxyz[:, 2]
        base = torch.tensor([0] + [len(s["fg"]) for s in scans], device=dev).cumsum(0)
        fgv = torch.cat([s["fg"] for s in scans])[base[vol[tv]] + idx]
        g, s, sh, nz = self.aug
        aug = (self._u(nv, -g, g, gen).exp(), self._u(nv, 1 - s, 1 + s, gen), self._u(nv, -sh, sh, gen),
               self._u(nv, 0, nz, gen))
        # mask of views A: aligned cubes of one of mask_cells per view (<= half its shortest side), a ratio per view
        ok = self.mask_cells[None] <= (side.amin(-1, keepdim=True) // 2).clamp_min(1)
        c = self.mask_cells[torch.rand(ok.shape, device=dev, generator=gen).masked_fill(~ok, -1).argmax(1)]
        cube = torch.unique(tv * int(grid.prod(1).max()) + cell_ids(pxyz, grid, c[tv]), return_inverse=True)[1]
        draw = torch.rand(int(cube.max()) + 1, device=dev, generator=gen)[cube]
        mask = (tv % 2 == 0) & fgv & (draw < self._u(nv, *self.mask_ratio, gen)[tv])
        host = torch.cat([vol, torch.randint(1 << 40, (1,), device=dev, generator=gen)]).tolist()
        vol_h, seed = host[:nv], host[-1]
        offs = [0]
        for ln in lens:
            offs.append(offs[-1] + ln)
        parts = []
        for b, sc in enumerate(scans):   # one scan at a time: its voxels per cell and kernel weights
            vs = [i for i in range(nv) if vol_h[i] == b]
            if not vs:
                continue
            s0, s1 = offs[vs[0]], offs[vs[-1] + 1]
            step = max(1, self.embed_chunk_voxels // sc["cells"].shape[1])
            for lo in range(s0, s1, step):
                hi = min(lo + step, s1)
                parts.append(checkpoint(self._embed, sc["cells"], idx[lo:hi], tv[lo:hi], sc["w"], aug, seed + lo,
                                        use_reentrant=False))
        t = torch.cat(parts)
        # views B of a scan with a resampled copy read the copy: each cell -> the copy's cell holding its centre
        rows, embs = [], []
        for i in range(1, nv, 2):
            q = scans[vol_h[i]].get("copy")
            if q is None:
                continue
            lo, hi, sc = offs[i], offs[i + 1], scans[vol_h[i]]
            cell = torch.tensor(sc["k"], device=dev) * torch.tensor(sc["spacing"], device=dev)
            cell2 = torch.tensor(q["k"], device=dev) * torch.tensor(q["spacing"], device=dev)
            p2 = torch.minimum(((pxyz[lo:hi] + 0.5) * cell / cell2).long().clamp_min(0), q["grid"] - 1)
            idx2 = (p2[:, 0] * q["grid"][1] + p2[:, 1]) * q["grid"][2] + p2[:, 2]
            embs.append(checkpoint(self._embed, q["cells"], idx2, tv[lo:hi], q["w"], aug, seed + nv + i,
                                   use_reentrant=False))
            rows.append(torch.arange(lo, hi, device=dev))
        if rows:
            t = t.index_copy(0, torch.cat(rows), torch.cat(embs).to(t.dtype))
        t = torch.where(mask[:, None], self.encoder.mask_token.to(t.dtype), t)
        cu, out, a = F.pad(n.cumsum(0), (1, 0)), [], 0
        while a < nv:   # encoder calls of <= max_packed_tokens (whole views)
            b = a + 1
            while b < nv and offs[b + 1] - offs[a] <= self.max_packed_tokens:
                b += 1
            out.append(self.encoder(t[offs[a]:offs[b]], local[offs[a]:offs[b]], (cu[a:b + 1] - cu[a]).int()))
            a = b
        h = torch.cat(out)
        return {"tv": tv, "pxyz": pxyz, "grid": grid, "fg": fgv, "mask": mask, "bi": torch.cat([h, h], -1)}

    # ------------------------------------------------------------------ levels
    def cubes(self, r: dict, c: int, n_cells: int, head: nn.Module):
        """Per aligned cube of c cells per side: projected mean foreground token of A where all of A's foreground
        cells are masked, of B at the same cubes, of B at every cube it holds, and the group of the latter."""
        tv, sel, bi = r["tv"], r["fg"], r["bi"]
        cid = cell_ids(r["pxyz"], r["grid"], torch.full_like(tv, c))
        pair, isa = tv // 2 * n_cells + cid, tv % 2 == 0
        sa, sb = sel & isa, sel & ~isa
        u, inv = torch.unique(torch.cat([pair[sa], pair[sb]]), return_inverse=True)
        ia, ib = inv[: int(sa.sum())], inv[int(sa.sum()):]
        n_a, n_b = torch.bincount(ia, minlength=len(u)), torch.bincount(ib, minlength=len(u))
        mean = lambda x, i, cnt: x.new_zeros(len(u), x.shape[-1]).index_add_(0, i, x) / cnt.clamp_min(1)[:, None]
        m_a, m_b = mean(bi[sa].float(), ia, n_a), mean(bi[sb].float(), ib, n_b)
        full = (torch.bincount(ia, weights=r["mask"][sa].float(), minlength=len(u)) == n_a) & (n_a > 0)
        ok, has_b = full & (n_b > 0), n_b > 0
        z = head(torch.cat([m_a[ok], m_b[has_b]]))   # one call: the same BatchNorm statistics
        z_a, z_b = z[: int(ok.sum())], z[int(ok.sum()):]
        return z_a, z_b[(has_b.cumsum(0) - 1)[ok]], z_b, u[has_b] // n_cells

    def _sample(self, vol: torch.Tensor, b: int, gen) -> torch.Tensor:
        """tokens_per_volume rows per volume, with replacement (a volume with none: any rows)."""
        cnt = torch.bincount(vol, minlength=b)
        order = vol.argsort(stable=True)
        r = torch.rand(b, self.tokens_per_volume, device=vol.device, generator=gen)
        j = torch.where(cnt[:, None] > 0, (cnt.cumsum(0) - cnt)[:, None] + (r * cnt[:, None]).long().clamp_max(cnt[:, None] - 1),
                        (r * len(vol)).long().clamp_max(len(vol) - 1))
        return order[j.flatten()]

    def sig(self, z: torch.Tensor, gen) -> torch.Tensor:
        """SIGReg over every rank's samples, rescaled to sigreg_samples samples whatever their count."""
        z = gather_rows(z) if dist.is_initialized() else z
        return self.sigreg(z, gen) * (self.sigreg_samples / z.shape[-2])

    def forward(self, scans: list, session: torch.Tensor, grain: float, gen: torch.Generator) -> dict:
        """scans [(volume [X, Y, Z] on the device, spacing)], session [B] ids, grain of the local views in mm."""
        memo, b = {}, len(scans)
        on = (torch.rand(b, device=session.device, generator=gen) < self.view_resample).tolist()
        copies = [rand_resample(v, s, gen) if c else None for (v, s), c in zip(scans, on)]   # read by views B
        fine = [self.cut(v, s, grain, memo) for v, s in scans]
        coarse = fine if grain == self.global_mm else [self.cut(v, s, self.global_mm, memo) for v, s in scans]
        for part, mm in ((fine, grain), (coarse, self.global_mm)):
            for sc, c in zip(part, copies):
                if c is not None and "copy" not in sc:
                    sc["copy"] = self.cut(*c, mm, memo)
        zv, tops = [], []
        cz = {c: ([], [], [], []) for c in self.levels}
        for part, n, glob in ((coarse, self.n_global, True), (fine, self.n_local, False)):
            corner, side = map(torch.cat, zip(*(self.views(s, n, glob, gen) for s in part)))
            vol = torch.arange(b, device=corner.device).repeat_interleave(2 * n)
            r = self.read(part, vol, corner, side, gen)
            tv, nv = r["tv"], len(corner)
            has = torch.zeros(nv, device=tv.device).index_add_(0, tv, r["fg"].float()) > 0
            w = (r["fg"] | ~has[tv]).float()                           # foreground cells (all, if none)
            top = torch.zeros(nv, r["bi"].shape[-1], device=tv.device).index_add_(0, tv, r["bi"].float() * w[:, None]) \
                / torch.zeros(nv, device=tv.device).index_add_(0, tv, w)[:, None]
            zv.append(self.heads["view"](top).view(b, n, 2, -1))
            tops.append(top.view(b, 2 * n, -1))
            n_cells = max(len(s["fg"]) for s in part)
            for c in self.levels:
                for acc, x in zip(cz[c], self.cubes(r, c, n_cells, self.heads[f"cube{c}"])):
                    acc.append(x)
                cz[c][3][-1] = vol[::2][cz[c][3][-1]]                   # group -> scan
        inv, sig = {}, {}
        zv = torch.cat(zv, 1)                                          # [B, G, 2, D]
        inv["view"] = (zv - zv.mean(2, keepdim=True)).square().mean()
        sig["view"] = self.sig(zv.permute(2, 0, 1, 3).reshape(2, -1, zv.shape[-1]), gen)
        for c in self.levels:
            p, q, z, v = map(torch.cat, cz[c])
            inv[f"cube{c}"] = (p - q).square().mean(-1).sum() / max(len(p), 1) / 4   # = squared distance to the pair mean
            sig[f"cube{c}"] = self.sig(z[self._sample(v, b, gen)][None], gen)
        tops = torch.cat(tops, 1)                                      # [B, V, 2d], global views first
        groups = {"volume": torch.arange(b, device=tops.device), "session": session.unique(return_inverse=True)[1]}
        for name, grp in groups.items():
            ng = int(grp.max()) + 1
            z = self.heads[name](tops.flatten(0, 1)).view(b, tops.shape[1], -1)
            cnt = torch.bincount(grp, minlength=ng).clamp_min(1)[:, None]
            centre = z.new_zeros(ng, z.shape[-1]).index_add_(0, grp, z[:, : 2 * self.n_global].mean(1)) / cnt
            inv[name] = (z - centre[grp][:, None]).square().mean()
            per = z.new_zeros(ng, *z.shape[1:]).index_add_(0, grp, z) / cnt[..., None]   # one sample per group
            sig[name] = self.sig(per.transpose(0, 1), gen)                                # per view slot
        loss = sum(w * ((1 - self.lam) * inv[n] + self.lam * sig[n]) for n, w in self.weights.items())
        return {"loss": loss, **{f"inv_{n}": v for n, v in inv.items()}, **{f"sigreg_{n}": v for n, v in sig.items()}}
