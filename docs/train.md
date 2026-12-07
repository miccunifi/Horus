# Training on a task: every option

```bash
python -m horus.train --model MICC-UniFi/Horus-1024-16 --csv data.csv --task classification --out runs/age
```

One script for every task, with a frozen encoder (probing) or parts of it trained (fine-tuning). The task and the
labels decide what is trained:

| `--task` | `label` | Head | Loss | Score |
|---|---|---|---|---|
| `classification` | a class (0, 1, ...) | on the scan summary | class-balanced cross-entropy | accuracy, balanced accuracy |
| `regression` | a number | on the scan summary | MSE (standardized) | MAE |
| `segmentation` | a NIfTI label map | dense probe, or a U-Net (`--head unet`) | cross-entropy + Dice | Dice |
| `landmarks` | a NIfTI map, label i = landmark i (a point or a small blob) | dense probe, on spheres of `--sphere-mm` | as segmentation | distance (mm) of the most probable voxel |
| `regression` | a NIfTI map of values | dense probe | MSE | MAE |

The CSV has one row per scan: `path`, `label`, `split` (`train`, `val`, `test`; `test` is optional). Label maps lie on
the voxels of their scan.

## Outputs

| File | Content |
|---|---|
| `fingerprint.json` | the fingerprint of the training split and the reading it chose |
| `best.pt`, `best.json` | the best checkpoint on validation: head, trained encoder parameters, options |
| `last.pt` | the whole training state (see [resuming](#resuming)) |
| `selected.json` | volume-level, `--summary auto` / `--head auto`: validation loss of every candidate |
| `postproc.json` | segmentation with `--postproc`: the post-processing of each class, chosen on validation |
| `test.json`, `test_predictions.csv` (`test_scores.csv` for dense tasks) | the test split, scored once with the best checkpoint |
| `test_predictions/` | dense tasks with `--save-preds`: one NIfTI per test scan, on its voxels (post-processed) |

## Fingerprint: the reading chosen from the data

Options left unset are chosen from the training split by fixed rules (`horus/fingerprint.py`):

| | Grains | Blocks (`--layers`) | Summary, head |
|---|---|---|---|
| Volume-level | 16, 8 | depth quartiles | chosen on validation: `mean`, `std`, `cov` x `linear`, `mlp` (6 heads on the same features; `mean`, `linear` when the encoder trains) |
| Dense | 16, 8, and 4, 2 if the target is thin | last | linear head |

A target is thin when the structure that holds its median voxel is thinner than two 8 mm cells (16 mm). Thickness is
the diameter of the largest sphere inside a structure (twice the maximum of its distance transform, per 26-connected
component), the median weighted by volume, on 8 training labels. Landmarks are points, so always thin. On the published
benchmark this selects the fine grains for white matter hyperintensities, MS lesions, metastases, the Circle of
Willis, vestibular schwannoma and prostate lesions (8 to 14 mm), not for glioma, HIE, prostate zones or bladder
tumor (25 to 32 mm).

## What else changes the result

Everything that changes what is read, or how, changes the output: grains, blocks, curves, the summary, the head, the
width of the dense probe (`--channels`), the crop, the learning rates. The fingerprint fixes the reading; the rest
has fixed defaults that were not tuned per task. On a new task, compare a few runs on validation before
trusting one, for example:

| Volume-level | Dense |
|---|---|
| `--layers last` vs `quartiles` | `--layers last` vs `quartiles` |
| `--grains 16` vs `16,8` | `--head linear` vs `conv` |
| `--curves hilbert` vs `raster,morton,hilbert` | `--channels 32`, `64`, `128` |

With a frozen encoder these runs are cheap: the token maps are read once and kept with `--cache`.

## Training the encoder

`--unfreeze` chooses what trains besides the head (comma-separated):

| Value | Trains |
|---|---|
| `0` | the head only: features computed once (kept across runs with `--cache DIR`) |
| `n` | the last n blocks |
| `embed` | the tokenizer (the continuous kernel) |
| `first:n` | the first n blocks |
| `full` | the whole encoder |

The encoder learns at `--encoder-lr` (1e-5), the head at `--lr` (1e-3). `--head-first N` trains the head alone for N
steps before the encoder starts: a random head sends large gradients into the encoder and distorts the pretrained
features in a few steps. Blocks below the first trainable part build no autograd graph; the others are checkpointed.
Training `embed` or the first blocks sends the gradient through the whole stack, so it costs about as much memory as
`full`.

> [!NOTE]
> All the published results use frozen encoders. On small datasets (hundreds of scans) a trained encoder overfits
> quickly; compare it with `--unfreeze 0` on validation.

## Dense tasks

The dense probe is light, in the style of Probe3D, so that the score reflects the features. Each token map (a grain x block) gets a LayerNorm,
a BatchNorm and a 1x1 projection to `--channels` (64); the maps are interpolated on one grid of `--probe-mm` (2 mm)
and summed; a linear head (or `--head conv`, two 3x3x3 convolutions before it) gives the logits, interpolated to the
voxels.

| Option | Meaning | Default |
|---|---|---|
| `--crop` | training crop side, in probe points (one crop in three is centered on the target) | `80` |
| `--crops-per-scan` | crops of a batch taken from one scan, whose whole-scan maps are read once | `4` |
| `--crop-read-below` | grains finer than this are read selectively | `8` |
| `--fine-box` | side (mm) of the box read at the fine grains around each training crop's center | `48` |
| `--fine-max` | at inference, largest share of the probe grid read at the fine grains | `0.1` |
| `--classes` | segmentation: the label values that are classes; `+` joins values into one class (`1+2+4`: whole tumor) | every value found |
| `--ignore` | segmentation labels left out of the loss and the score | none |
| `--sphere-mm` | landmarks: radius of the training spheres | `4` |
| `--save-preds` | save the test predictions as NIfTI on the voxels of their scans | off |

Validation and test run on whole scans by sliding windows of the crop size with half overlap.

**Selective reading.** Grains of 8 mm and coarser are read on the whole scan, so the probe keeps the global context;
with a frozen encoder they are read once per scan and, with `--cache`, kept on disk. Finer grains are read only where
they are needed and never stored:

- in training, on a box of `--fine-box` mm read as one sequence at the center of each crop;
- at inference, a first pass without them finds the target, and they are read only there (dilated by half a box),
  once per scan; `--fine-max` caps that selection at the most likely 10% of the grid.

A training crop reads at most 14k cells at 2 mm; at inference the fine cost follows the size of the target, not of
the scan. Reading 4 and 2 mm everywhere scores higher on some tasks: raise `--fine-max`
to 1 for that, at the cost of time.

## The U-Net head

`--head unet` trains a U-Net that sees the image itself, with Horus inside it: for when the score matters more than
what it says about the features. It is nnU-Net's U-Net written in millimeters, so it never resamples a scan:

- **The plan.** nnU-Net's rules, run on the median training scan (from the fingerprint), give the stages: the cell
  of each stage along each axis, in mm (an axis halves while it is at most twice the finest), and the training tile
  (the median scan shaved to 160^3 voxels).
- **Stages are cells on the native voxels.** On every scan, stage 0 is its voxels and each stage groups a whole number
  of cells of the one below, as close as possible to the plan's mm: the cells nest exactly and nothing is
  interpolated. A 3 mm slice stays one cell until the plan's cells pass it.
- **Kernels in mm.** Every convolution has a kernel continuous in mm (cubic B-splines over a window of three cells of
  the plan, integrated over each voxel or cell, as Horus's tokenizer): the same weights on every spacing, fewer taps
  on a coarse axis. Every change of grid (down and up) is a kernel over the parent cell averaged on each child.
- **Horus inside.** Each grain of `--grains` goes to the stage whose cells are closest in size (within a factor 2).
  Horus reads the scan on exactly that stage's cells, and each token is added to the U-Net's feature of its cell
  through a projection that starts at zero: the training starts from the U-Net alone. Coarse grains are read on the
  whole scan, so every token carries the context of the whole scan into the tile; finer ones (below
  `--crop-read-below`) are read selectively, as for the probe.
- **The output is on the scan's own voxels**, predicted by sliding windows with half overlap and Gaussian weights.

The rest follows nnU-Net: two convolutions per stage with InstanceNorm and LeakyReLU, deep supervision at stages 1
and 2, input z-scored per scan, one tile in three centered on a voxel of a random class present.

**Post-processing**, as nnU-Net's and extended. After training, each class gets the change that most raises its Dice
on the validation scans, if any: a threshold on its probability (0.1 to 0.7, up to 8 outputs), dropping the
components smaller than the 1st or 5th percentile of the training ones (in mm^3, so scans of any spacing compare), or
keeping only the largest component (26-connected). The rules are saved in `postproc.json` and applied to the test
split; `test.json` and `test_scores.csv` give the Dice with them and without (`dice_raw`).

| Option | Meaning | Default |
|---|---|---|
| `--widths` | channels of the stages, fine to coarse; their number caps the stages | `32,64,128,256,320,320` |
| `--grains` | where Horus enters; `''`: the U-Net alone | fingerprint |
| `--augment` | random flips and nnU-Net's intensity changes of the training tiles (nothing is resampled) | off |
| `--postproc` | the post-processing chosen on validation (also for the probe) | on (probe: off) |
| `--batch`, `--max-steps`, `--eval-every` | | `2`, `12500` (50 nnU-Net epochs), `2500` |
| `--weight-decay`, `--clip` | | `1e-4`, `12` |

With `--unfreeze`, the encoder trains through the same reads.

## Caching

`--cache DIR` keeps the token maps of a frozen encoder (half precision, one file per scan, grain, blocks and curves)
and loads them in the `--workers` with the scans. It is the `--maps` directory of [extraction](extract.md#token-maps-for-dense-models).
Fine grains of dense tasks are never cached.

## Training loop

| Option | Default (volume-level / dense) |
|---|---|
| `--batch` | 16 scans / 16 crops per optimizer step (U-Net: 2) |
| `--max-steps` | 5000 / 2000 |
| `--eval-every` | 100 / 250 |
| `--patience` | 10 / 5 validations without improvement (0: never stop) |
| `--epochs` | instead of `--max-steps`: passes over the training scans |
| `--weight-decay` | 0.05 / 0.01 (U-Net: 1e-4) |
| `--optimizer`, `--optimizer-args` | `AdamW`, `{}`: any `torch.optim` class and its other arguments, e.g. `SGD '{"momentum": 0.99, "nesterov": true}'` |
| `--clip` | gradient norm clipping, 1 (U-Net: 12) |
| `--workers` | 8 processes loading scans while the GPU trains |

Warmup over 5% of the steps, then cosine decay.

## Resuming

`<out>/last.pt` holds the whole training state (head, trained encoder parameters, optimizer, schedule, early
stopping), written at every validation and at least every 15 minutes. Launched again with the same `--out`, a run
restarts where it stopped: on a cluster, a job cut by its time limit is simply submitted again.
