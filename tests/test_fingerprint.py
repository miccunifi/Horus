import nibabel as nib
import numpy as np

from horus.features import splits
from horus.fingerprint import thickness


def test_thickness(tmp_path):
    """A 6 mm-thick slab is thin (fine grains), a ball of 40 mm is not; spacing is taken into account."""
    slab = np.zeros((64, 64, 32), np.uint8)
    slab[10:50, 10:50, 10:13] = 1                       # 3 slices of 2 mm: 6 mm thick
    nib.save(nib.Nifti1Image(slab, np.diag([1, 1, 2, 1])), tmp_path / "slab.nii.gz")
    g = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing="ij"), -1)
    ball = (np.linalg.norm(g - 32, axis=-1) <= 20).astype(np.uint8)
    nib.save(nib.Nifti1Image(ball, np.eye(4)), tmp_path / "ball.nii.gz")
    assert 4 < thickness([str(tmp_path / "slab.nii.gz")]) <= 8
    assert 38 < thickness([str(tmp_path / "ball.nii.gz")]) < 44


def test_splits(tmp_path):
    (tmp_path / "d.csv").write_text("path,label,split\na.nii.gz,1,train\nb.nii.gz,0,val\nc.nii.gz,1,train\n")
    assert splits(tmp_path / "d.csv") == {"train": [("a.nii.gz", "1"), ("c.nii.gz", "1")], "val": [("b.nii.gz", "0")]}
