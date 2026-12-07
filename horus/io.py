"""Reading a scan as Horus sees it: native voxels, closest-to-RAS axis order (permutations and flips only), values
divided by the 99th percentile of the positive voxels. Nothing is resampled or clipped."""
from __future__ import annotations

import nibabel as nib
import nibabel.orientations as nio
import numpy as np
import torch

RAS = np.array([[0, 1], [1, 1], [2, 1]])


def _image(path):
    return path if isinstance(path, nib.spatialimages.SpatialImage) else nib.load(str(path))


def _oriented(img, frame: int | None, dtype) -> tuple[np.ndarray, tuple[float, float, float]]:
    ornt = nio.io_orientation(img.affine)
    raw = np.asanyarray(img.dataobj, dtype=dtype)        # header scaling applied
    if raw.ndim > 3:
        raw = raw.reshape(*raw.shape[:3], -1)
        if frame is None and raw.shape[3] > 1:
            raise ValueError(f"{img.get_filename()}: {raw.shape[3]} volumes, pass `frame`")
        raw = raw[..., frame or 0]
    spacing = [0.0] * 3
    for i, z in enumerate(img.header.get_zooms()[:3]):
        spacing[int(ornt[i, 0])] = float(z)
    return nio.apply_orientation(raw, ornt), tuple(spacing)


def geometry(path) -> tuple[list[int], list[float]]:
    """(shape [3], spacing [3] mm) of a NIfTI file in the axis order of `load`, from its header only."""
    img = _image(path)
    ornt, shape, spacing = nio.io_orientation(img.affine), [0] * 3, [0.0] * 3
    for i, (n, z) in enumerate(zip(img.shape[:3], img.header.get_zooms()[:3])):
        shape[int(ornt[i, 0])], spacing[int(ornt[i, 0])] = int(n), float(z)
    return shape, spacing


def load(path, frame: int | None = None) -> tuple[torch.Tensor, tuple[float, float, float]]:
    """A NIfTI file (or a loaded nibabel image) -> (volume [X, Y, Z] float32, spacing in mm [3]).
    4D files: pass `frame`, the index of the 3D volume to read."""
    raw, spacing = _oriented(_image(path), frame, np.float32)
    v = raw.reshape(-1)[::4]                             # percentile on every 4th voxel: same value, 4x less memory
    fg = v[v > 0]
    scale = max(float(np.percentile(fg if fg.size else v, 99)), 1e-6)
    return torch.from_numpy(np.ascontiguousarray(raw / scale, dtype=np.float32)), spacing


def load_target(path, frame: int | None = None) -> torch.Tensor:
    """A label or target map (NIfTI) on the voxels of its scan -> [X, Y, Z] float32 in the axis order of `load`,
    values unchanged."""
    return torch.from_numpy(np.ascontiguousarray(_oriented(_image(path), frame, np.float32)[0]))


def save_like(array, reference, out) -> None:
    """Save a map [X, Y, Z] in the axis order of `load` as a NIfTI file on the voxel grid of `reference` (a scan
    path or image): the axis permutation and flips of `load` are undone, the reference affine is kept."""
    ref = _image(reference)
    a = array.detach().cpu().numpy() if torch.is_tensor(array) else np.asarray(array)
    back = nio.ornt_transform(RAS, nio.io_orientation(ref.affine))
    nib.save(nib.Nifti1Image(np.ascontiguousarray(nio.apply_orientation(a, back)), ref.affine), str(out))
