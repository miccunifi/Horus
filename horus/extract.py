"""Frozen Horus features of a list of scans: one vector per scan for volume-level models, and with --maps the token
maps for dense ones.

    python -m horus.extract --csv data.csv --out feats/ --grains 16,8 --layers quartiles --summary mean,std,cov

CSV column `path` (NIfTI files) and, optionally, `split`. Saves <out>/features.pt:
  {"paths", "splits", "grains", "layers", "curves", "features": {"16mm/layer8/mean": [N, D], ...}, "pca"}
one matrix per grain, layer and summary (see horus.features). 'cov' projects on principal directions fitted on the
rows of split train (all rows without a split column). --maps keeps each token map in <out>/maps (half precision): the
--cache of horus.train."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .features import KINDS, fit_pca, loader, parse_layers, parse_list, read, splits, summaries
from .io import load
from .model import Horus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="MICC-UniFi/Horus-1024-16", help="Hugging Face repo or local directory")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="features", help="output directory")
    ap.add_argument("--grains", default="16", help="cell sides in mm, comma-separated")
    ap.add_argument("--layers", default="quartiles", help="last, quartiles, all, or block numbers (1-based)")
    ap.add_argument("--summary", default="mean", help=f"comma-separated, of {', '.join(KINDS)}")
    ap.add_argument("--pca-scans", type=int, default=200, help="scans the principal directions are fitted on")
    ap.add_argument("--curves", default="hilbert", help="curves averaged per read (raster,morton,hilbert: the three of pretraining)")
    ap.add_argument("--workers", type=int, default=4, help="processes loading scans")
    ap.add_argument("--maps", action="store_true", help="also keep the token maps in <out>/maps")
    a = ap.parse_args()

    data = splits(a.csv)
    paths = [p for rows in data.values() for p, _ in rows]
    split = [s for s, rows in data.items() for _ in rows]
    model = Horus.from_pretrained(a.model).cuda().eval()
    grains, kinds, curves = parse_list(a.grains), parse_list(a.summary, str), parse_list(a.curves, str)
    layers = parse_layers(a.layers, len(model.blocks))
    assert set(kinds) <= set(KINDS), kinds
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "maps" if a.maps else None
    pca = None
    if "cov" in kinds:
        fit_on = [p for p, _ in data.get("train", data.get("all", []))]
        pca = fit_pca(model, fit_on, grains, layers, curves, max_scans=a.pca_scans, cache=cache)
    feats = {}
    for i, (p, scan) in enumerate(loader(paths, lambda p: (p, load(p)), a.workers)):
        with torch.no_grad():
            reads = read(model, p, grains, layers, curves, cache, scan)
            for k, v in summaries(reads, layers, kinds, pca).items():
                feats.setdefault(k, []).append(v.cpu())
        grid = {f"{g:g}mm": list(r["tokens"].shape[1:4]) for g, r in reads.items()}
        print(f"{i + 1}/{len(paths)} {p} grids {grid}", flush=True)
    torch.save({"paths": paths, "splits": split, "grains": grains, "layers": layers, "curves": curves,
                "features": {k: torch.stack(v) for k, v in feats.items()}, "pca": pca}, out / "features.pt")
    print(f"saved {out / 'features.pt'}: " + ", ".join(f"{k} {list(v[0].shape)}" for k, v in feats.items()), flush=True)


if __name__ == "__main__":
    main()
