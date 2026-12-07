"""Dataset fingerprint: what the training split looks like, and the reading it calls for (fixed rules).

Volume-level tasks are read at 16 and 8 mm, blocks at the depth quartiles; the summary and the head are chosen on
validation (train --summary auto --head auto). Dense tasks are read at 16 and 8 mm on the whole scan, plus 4 and
2 mm where the target is thin: when the structure that holds the median target voxel is thinner than two 8 mm cells.
Its thickness is the diameter of the largest sphere inside it (twice the maximum of its distance transform, per
26-connected component, the median weighted by component volume), measured on up to `n` training labels."""
from __future__ import annotations

import nibabel as nib
import numpy as np
from scipy import ndimage

from .io import geometry

THIN_MM = 16.0     # thinner than two 8 mm cells: read at 4 and 2 mm too


def thickness(paths, ignore=(), n: int = 8) -> float:
    """Typical thickness (mm) of the targets of up to `n` label maps (evenly spread over `paths`)."""
    d, w = [], []
    for p in paths[::max(1, len(paths) // n)][:n]:
        img = nib.load(p)
        lab = np.asanyarray(img.dataobj).astype(np.int32)
        lab[np.isin(lab, list(ignore))] = 0
        sp = [float(x) for x in img.header.get_zooms()[:3]]
        m = lab > 0
        if not m.any():
            continue
        cc, k = ndimage.label(m, np.ones((3, 3, 3)))
        idx = np.arange(1, k + 1)
        d += list(2 * np.asarray(ndimage.maximum(ndimage.distance_transform_edt(m, sampling=sp), cc, idx)))
        w += list(np.asarray(ndimage.sum(m, cc, idx)) * float(np.prod(sp)))
    if not d:
        return float("inf")
    d, w = np.asarray(d), np.asarray(w)
    o = np.argsort(d)
    return float(d[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])


def fingerprint(rows: dict, task: str, ignore=()) -> dict:
    """rows {split: [(path, label)]} -> the fingerprint and the reading it suggests: {"grains", "layers", ...}."""
    train = rows["train"]
    fp = {"task": task, "scans": {s: len(r) for s, r in rows.items()}}
    geo = [geometry(p) for p, _ in train]                           # headers only, in the axis order of horus.load
    fp["median_spacing_mm"] = np.median([g[1] for g in geo], 0).round(3).tolist()
    fp["median_shape"] = np.median([g[0] for g in geo], 0).astype(int).tolist()
    if task in ("classification", "regression") and not dense(rows):
        ys = np.array([float(y) for _, y in train])
        fp["label"] = ({"classes": np.bincount(ys.astype(int)).tolist()} if task == "classification"
                       else {"mean": round(float(ys.mean()), 3), "std": round(float(ys.std()), 3)})
        return {**fp, "grains": "16,8", "layers": "quartiles"}
    if task == "landmarks":
        fp["thickness_mm"] = 0.0    # points
    elif task == "regression":
        fp["thickness_mm"] = None   # a value everywhere: no structure to measure
    else:
        fp["thickness_mm"] = round(thickness([t for _, t in train], ignore), 1)
    thin = fp["thickness_mm"] is not None and fp["thickness_mm"] < THIN_MM
    return {**fp, "grains": "16,8,4,2" if thin else "16,8", "layers": "last"}


def dense(rows: dict) -> bool:
    """Labels are label maps (NIfTI paths), not one value per scan."""
    y = str(rows["train"][0][1])
    return y.endswith(".nii") or y.endswith(".nii.gz")
