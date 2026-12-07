"""Pretrain Horus with multi-grain LeJEPA.

    python -m horus.pretrain configs/pretrain.yaml                          # one GPU
    torchrun --nproc_per_node 4 -m horus.pretrain configs/pretrain.yaml     # DDP
    python -m horus.pretrain configs/pretrain.yaml train.lr=2e-4 data.batch_scans=48   # any key changed on the line

The CSV of `data.csv` lists the scans: a column `path` (NIfTI files) and, optionally, `session` (scans of one imaging
session share it; each scan is batched with another scan of its session). A run in `train.out` resumes from its
`state.pt`. Encoders are saved with `Horus.save_pretrained` (load them with `Horus.from_pretrained(dir)`).
"""
from __future__ import annotations

import csv
import itertools
import math
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from .io import load
from .lejepa import LeJEPA
from .model import Horus

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # scans of very different sizes


# ---------------------------------------------------------------------------------------------------------- data
class Scans(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        vol, spacing = load(self.paths[i])
        return vol, spacing, i


def n_cells(path: str, mm: float = 16.0) -> int:
    """Cells of a scan at mm, from its header only."""
    img = nib.load(path)
    return math.prod(-(-n // max(1, round(mm / float(z)))) for n, z in zip(img.shape[:3], img.header.get_zooms()[:3]))


class Batches:
    """An endless stream of shuffled batches of whole scans, up to `max_scans` scans and `budget` cells of 16 mm
    (a larger scan gets a batch of its own); each scan comes with a random other scan of its session. Rank r of
    `world` takes batches r, r + world, ...; the first `start` batches are skipped (resume)."""

    def __init__(self, sizes: list[int], sessions: list[int], budget: int, max_scans: int, seed: int, rank: int,
                 world: int):
        self.sizes, self.budget, self.max_scans, self.seed, self.rank, self.world = sizes, budget, max_scans, seed, rank, world
        self.start = 0
        self.groups = {}
        for i, s in enumerate(sessions):
            self.groups.setdefault(s, []).append(i)
        self.sessions = sessions

    def epoch(self, e: int):
        g = torch.Generator().manual_seed(self.seed + e)
        batch, total = [], 0
        for i in torch.randperm(len(self.sizes), generator=g).tolist():
            mates = [m for m in self.groups[self.sessions[i]] if m != i]
            m = mates[int(torch.randint(len(mates), (), generator=g))] if mates else None
            unit = [i, m] if m is not None and self.sizes[i] + self.sizes[m] <= self.budget else [i]
            size = sum(self.sizes[j] for j in unit)
            if batch and (total + size > self.budget or len(batch) + len(unit) > self.max_scans):
                yield batch
                batch, total = [], 0
            batch += unit
            total += size

    def __iter__(self):
        stream = itertools.chain.from_iterable(self.epoch(e) for e in itertools.count())
        return itertools.islice(stream, self.start + self.rank, None, self.world)


def batches(plan: Batches, paths: list[str], workers: int):
    """The plan's batches as lists of (volume, spacing, row): workers load single scans (host memory follows the
    scans in flight, and their reads overlap), regrouped here."""
    order = itertools.chain.from_iterable(plan)
    loader = DataLoader(Scans(paths), sampler=order, batch_size=None, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
    scans = iter(loader)
    for b in plan:
        yield [next(scans) for _ in b]


# ---------------------------------------------------------------------------------------------------- optimizer
class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al. 2024): Nesterov momentum orthogonalised by 5 quintic Newton-Schulz steps (bf16), scaled by
    0.2 sqrt(max(fan_out, fan_in)) so that its RMS matches AdamW's (Liu et al. 2025): AdamW's lr and decoupled weight
    decay carry over. ponytail: torch.optim.Muon(adjust_lr_fn="match_rms_adamw") is the same update (torch >= 2.9)."""

    def __init__(self, params, lr: float, weight_decay: float, momentum: float = 0.95):
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum})

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                m.mul_(g["momentum"]).add_(p.grad)
                x = p.grad.add(m, alpha=g["momentum"]).bfloat16()
                if tall := x.shape[0] > x.shape[1]:
                    x = x.T
                x = x / (x.norm() + 1e-7)
                for _ in range(5):
                    s = x @ x.T
                    x = 3.4445 * x + (-4.7750 * s + 2.0315 * s @ s) @ x
                p.mul_(1 - g["lr"] * g["weight_decay"]).add_((x.T if tall else x).to(p.dtype),
                                                             alpha=-g["lr"] * 0.2 * max(p.shape) ** 0.5)


def optimizers(net: nn.Module, lr: float, wd: float) -> list[torch.optim.Optimizer]:
    """Muon on the weight matrices of the encoder blocks, AdamW on the rest; no decay on biases, norms, the mask
    token and GDN-2's decay-gate parameters."""
    muon, decay, keep = [], [], []
    for name, p in net.named_parameters():
        if p.ndim < 2 or getattr(p, "_no_weight_decay", False):
            keep.append(p)
        else:
            (muon if p.ndim == 2 and ".blocks." in f".{name}" else decay).append(p)
    return [Muon(muon, lr, wd), torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                                                  {"params": keep, "weight_decay": 0.0}], lr=lr)]


# ------------------------------------------------------------------------------------------------ grain schedule
class GrainSchedule:
    """Each iteration takes one grain from the cycle of the current stage. A stage ends when the mean loss of its
    finest grain's iterations over the last `window` iterations, against the same mean `gap` iterations earlier,
    falls by less than `rate` per 1000 iterations, at `patience` checks in a row (one check every `every`). After the
    last stage the same rule on the loss of every iteration cuts the lr by `lr_factor`, `lr_cuts` times; then done."""

    def __init__(self, stages, window, gap, every, rate, patience, lr_factor, lr_cuts):
        self.stages, self.window, self.gap, self.every = [[float(m) for m in s] for s in stages], window, gap, every
        self.rate, self.patience, self.lr_factor, self.lr_cuts = rate, patience, lr_factor, lr_cuts
        self.stage, self.cuts, self.start, self.hits, self.done, self.history = 0, 0, 0, 0, False, []

    def grain(self, step: int, seed: int) -> float:
        c = self.stages[self.stage]
        return c[(seed * 1_000_003 + step) % len(c)]

    @property
    def lr_scale(self) -> float:
        return self.lr_factor ** self.cuts

    def update(self, step: int, mm: float, loss: float) -> str | None:
        self.history = [r for r in self.history if r[0] > step - self.gap - self.window] + [(step, mm, loss)]
        if self.done or step % self.every or step - self.start < self.window + self.gap:
            return None
        watch = min(self.stages[self.stage]) if self.cuts == 0 else None

        def mean(a, b):
            v = [x for s, m, x in self.history if a < s <= b and (watch is None or m == watch)]
            return sum(v) / len(v) if len(v) >= 5 else None
        now, before = mean(step - self.window, step), mean(step - self.gap - self.window, step - self.gap)
        if now is None or before is None:
            return None
        rate = (before - now) / before * 1000 / self.gap
        self.hits = self.hits + 1 if rate < self.rate else 0
        if self.hits < self.patience:
            return None
        self.hits, self.start = 0, step
        if self.cuts == 0 and self.stage < len(self.stages) - 1:
            self.stage += 1
            return f"stage {self.stage}: grains {self.stages[self.stage]}"
        if self.cuts < self.lr_cuts:
            self.cuts += 1
            return f"lr cut {self.cuts}: x{self.lr_scale:.3g}"
        self.done = True
        return "done"

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("stage", "cuts", "start", "hits", "done", "history")}

    def load_state_dict(self, d: dict) -> None:
        vars(self).update(d)


# ------------------------------------------------------------------------------------------------------- training
def main(config: str, overrides=()) -> None:
    """config: the YAML recipe; overrides: `section.key=value` (value in YAML) replacing its keys."""
    cfg = yaml.safe_load(Path(config).read_text())
    for o in overrides:
        k, v = o.split("=", 1)
        *path, last = k.split(".")
        node = cfg
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(v)
    d, t = cfg["data"], cfg["train"]
    if "WORLD_SIZE" in os.environ:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True   # SIGReg stays fp64/fp32
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    out, seed = Path(t["out"]), int(t["seed"])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    with open(d["csv"], newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [r["path"] for r in rows]
    sessions = [r.get("session") or f"scan{i}" for i, r in enumerate(rows)]
    # ponytail: every header read at start (one pass over the files); cache n_cells in the CSV for very large pools
    sizes = [n_cells(p) for p in paths]
    assert d["batch_scans"] % world == 0, f"batch_scans {d['batch_scans']} on {world} GPUs"
    plan = Batches(sizes, sessions, d["batch_cells"] // world, d["batch_scans"] // world, seed, rank, world)
    ids = {s: i for i, s in enumerate(dict.fromkeys(sessions))}
    session_id = torch.tensor([ids[s] for s in sessions])

    encoder = Horus(**cfg["model"])
    encoder.grad_checkpoint = True
    net = LeJEPA(encoder, **cfg["objective"]).to(dev)
    if world > 1:   # the heads' BatchNorm on the global batch, as SIGReg
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    opts = optimizers(net, t["lr"], t["weight_decay"])
    sched = GrainSchedule(**t["schedule"])
    step, consumed = 0, 0
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(st["model"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        sched.load_state_dict(st["schedule"])
        step, consumed = st["step"], st["consumed"]
        log(f"[pretrain] resumed {out / 'state.pt'} at step {step}")
    elif t.get("init_from"):   # weights of another run's state.pt (encoder and heads); what does not fit is dropped
        r = net.load_state_dict(torch.load(t["init_from"], map_location="cpu", weights_only=False)["model"], strict=False)
        log(f"[pretrain] init from {t['init_from']}: missing {r.missing_keys}, dropped {len(r.unexpected_keys)} tensors")
    plan.start = consumed
    model = DistributedDataParallel(net, device_ids=[dev.index]) if world > 1 else net
    log(f"[pretrain] {len(paths)} scans, {world} GPUs, encoder {sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M "
        f"parameters, stage {sched.stage} {sched.stages[sched.stage]}")

    def save_state():
        torch.save({"model": net.state_dict(), "opts": [o.state_dict() for o in opts], "schedule": sched.state_dict(),
                    "step": step, "consumed": consumed}, out / "state.tmp")
        os.replace(out / "state.tmp", out / "state.pt")

    gen = torch.Generator(dev)
    data, t0, first, skipped = batches(plan, paths, d["workers"]), time.time(), step, 0
    model.train()
    while not sched.done and step < t["steps"]:
        step += 1
        lr = t["lr"] * min(1.0, step / t["warmup"]) * sched.lr_scale   # linear warmup, then constant x cuts
        for o in opts:
            for g in o.param_groups:
                g["lr"] = lr
        mm = sched.grain(step, seed)
        batch = next(data)
        scans = [(v.to(dev, non_blocking=True), s) for v, s, _ in batch]
        ses = session_id[[i for _, _, i in batch]].to(dev)
        gen.manual_seed((seed * 1_000_003 + step) * 4096 + rank)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(scans, ses, mm, gen)
        for o in opts:
            o.zero_grad(set_to_none=True)
        res["loss"].backward()
        gnorm = nn.utils.clip_grad_norm_(net.parameters(), t["grad_clip"])
        if torch.isfinite(gnorm):   # a non-finite step would poison the weights and the moments
            for o in opts:
                o.step()
        else:
            skipped += 1
        consumed += world
        loss = res["loss"].detach()
        if world > 1:
            dist.all_reduce(loss)
            loss /= world
        event = sched.update(step, mm, float(loss))   # the same decision on every rank
        if step % t["log_every"] == 0 or event or step == 1:
            log(f"[pretrain] step {step} grain {mm:g} lr {lr:.3g} loss {float(loss):.4f} "
                + " ".join(f"{k} {v.item():.4g}" for k, v in res.items() if k != "loss")
                + f" grad_norm {float(gnorm):.3g} skipped {skipped} s/step {(time.time() - t0) / (step - first):.2f}"
                f" peak_GB {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f}")
        if event:
            log(f"[pretrain] step {step}: {event}")
        if rank == 0 and (step % t["save_every"] == 0 or event):
            encoder.save_pretrained(out / f"encoder_step{step:06d}")
        if rank == 0 and (step % t["state_every"] == 0 or event):
            save_state()
    if rank == 0:
        encoder.save_pretrained(out / "encoder")
        save_state()
        log(f"[pretrain] done at step {step}: {out / 'encoder'}")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
