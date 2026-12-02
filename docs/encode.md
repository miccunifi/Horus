# Reading a scan: `encode`

`model.encode(volume, spacing, grain=16, curves=("hilbert",), cells=None, layers=None, trim=False)` is the only
entry point to the model: every script of the repository goes through it, and every option is one of its parameters.

| Parameter | Meaning | Default |
|---|---|---|
| `grain` | cell side in mm | `16` |
| `curves` | space-filling curves whose reads are averaged; `model.curves` = raster, Morton, Hilbert, the pretraining curves (3x the cost) | Hilbert |
| `cells` | boolean mask of the cells to read (see below) | all |
| `layers` | blocks to return, 1-based, in one pass: `tokens` `[L, X', Y', Z', d]`, `mean` `[L, d]` | last block |
| `trim` | return `tokens` and `fg` only on the bounding box of the cells read, starting at cell `origin` | `False` |

Outputs: `tokens` (one token per cell, zero where not read), `fg` (foreground cells), `mean` (mean token over the
foreground cells read).

## Loading

`horus.load` reads a NIfTI file as Horus was trained: native voxels in the closest-to-RAS axis order (permutations and
flips only), values divided by the 99th percentile of the positive voxels. No resampling, registration, skull
stripping or bias correction is needed. `horus.io.save_like(array, reference, out)` writes a map in that axis order
back on the voxels and affine of the reference scan.

## Grains

`grain` is any size in mm; the models were pretrained at 16, 8, 4 and 2 mm. A head scan is about 2.5k cells at
16 mm, 20k at 8 mm, 150k at 4 mm and 1.2M at 2 mm. Along an axis whose spacing is coarser than the grain, a cell is
one voxel thick.

## Reading only some cells

`cells` reads only the cells a boolean mask touches, each 26-connected group as its own sequence: selective fine
reading, and a way to fit fine grains in a small GPU. The mask can be a voxel mask of the scan (a region
of interest) or the cell map of another read:

```python
coarse = model.encode(volume, spacing, grain=8)
fine = model.encode(volume, spacing, grain=2, cells=coarse["fg"])    # 2 mm, foreground only
roi = model.encode(volume, spacing, grain=2, cells=my_mask)          # 2 mm, inside a voxel mask (axis order of `load`)
```

A group is read without the context outside it: read a box around a structure rather than the structure alone.

## Memory and time

A coarser grain or a subset of cells shortens the sequence; token-wise layers run in chunks at inference, so memory
grows linearly with the number of cells read. Weights are loaded with memory mapping (safetensors), so RAM holds one
copy of them.

| Horus-1024/16, one curve, head scan | 16 mm | 8 mm | 4 mm |
|---|---|---|---|
| Cells | 2.6k | 18.5k | 180k |
| Peak GPU memory (weights 0.9 GB included) | 1.5 GB | 2.3 GB | 10.7 GB |
