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
| `segmentation` | a NIfTI label map | dense | cross-entropy + Dice | Dice |
| `landmarks` | a NIfTI map, label i = landmark i (a point or a small blob) | dense, on spheres of `--sphere-mm` | as segmentation | distance (mm) of the most probable voxel |
| `regression` | a NIfTI map of values | dense | MSE | MAE |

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
| Dense | 16, 8, and 4, 2 if the target is thin | last | U-Net |

A target is thin when the structure that holds its median voxel is thinner than two 8 mm cells (16 mm). Thickness is
the diameter of the largest sphere inside a structure (twice the maximum of its distance transform, per 26-connected
component), the median weighted by volume, on 8 training labels. Landmarks are points, so always thin. On the published
benchmark this selects the fine grains for white matter hyperintensities, MS lesions, metastases, the Circle of
Willis, vestibular schwannoma and prostate lesions (8 to 14 mm), not for glioma, HIE, prostate zones or bladder
tumor (25 to 32 mm).

## What else changes the result

Everything that changes what is read, or how, changes the output: grains, blocks, curves, the summary, the head, the
learning rates. The fingerprint fixes the reading; the rest has fixed defaults that were not tuned per task. On a new task, compare a few runs on validation before
trusting one, for example:

| Volume-level | Dense |
|---|---|
| `--layers last` vs `quartiles` | `--layers last` vs `quartiles` |
| `--grains 16` vs `16,8` | `--grains 16,8` vs `16,8,4,2` |
| `--curves hilbert` vs `raster,morton,hilbert` | `--augment` |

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

The head is a U-Net with Horus inside. nnU-Net's plan, from the median training scan, is written in mm: each stage
is a grid of cells of fixed size in mm on the native voxels, nested exactly, and each kernel is continuous in mm, so
no scan is resampled and the output is on the scan's own voxels. Horus reads each scan on exactly the cells of the
stages closest to `--grains`, and its tokens are added to the U-Net's features there through a projection that
starts at zero; `--grains ''` trains the U-Net alone. The rest follows nnU-Net: InstanceNorm, LeakyReLU, deep
supervision, input z-scored per scan, sliding windows with Gaussian weights, and a post-processing chosen per class
on validation (a probability threshold, a minimum component size in mm^3 or the largest component, saved in
`postproc.json`; `test.json` also gives `dice_raw`, without it).

`--head linear` (or `conv`) trains a light probe on the token maps instead, in the style of Probe3D, so that the
score reflects the features: each map gets a LayerNorm, a BatchNorm and a 1x1 projection to `--channels` (64), the
maps are summed on one grid of `--probe-mm` (2 mm) and a linear layer (`conv`: two 3x3x3 convolutions before it) gives
the logits. All the published dense results use it.

| Option | Meaning | Default |
|---|---|---|
| `--widths` | channels of the U-Net's stages, fine to coarse | `32,64,128,256,320,320` |
| `--augment` | random flips and intensity changes of the training tiles (nothing is resampled) | off |
| `--postproc` | the post-processing chosen on validation | on (probe: off) |
| `--crop` | probe: training crop side, in probe points | `80` |
| `--crops-per-scan` | tiles of a batch from one scan, whose whole-scan maps are read once | `1` (probe: `4`) |
| `--crop-read-below` | grains finer than this are read selectively | `8` |
| `--fine-box` | side (mm) of the box read at the fine grains around each training tile's center | `48` |
| `--fine-max` | at inference, largest share of the scan read at the fine grains | `0.1` |
| `--classes` | segmentation: the label values that are classes; `+` joins values into one class (`1+2+4`: whole tumor) | every value found |
| `--ignore` | segmentation labels left out of the loss and the score | none |
| `--sphere-mm` | landmarks: radius of the training spheres | `4` |
| `--save-preds` | save the test predictions as NIfTI on the voxels of their scans | off |

**Selective reading.** Grains of 8 mm and coarser are read on the whole scan, so the head keeps the global context;
with a frozen encoder they are read once per scan and, with `--cache`, kept on disk. Finer grains are read only where
they are needed and never stored: in training, on a box of `--fine-box` mm at the center of each tile; at inference,
a first pass without them finds the target, and they are read only there (dilated by half a box), once per scan.
Reading 4 and 2 mm everywhere scores higher on some tasks: raise `--fine-max` to 1 for that, at the cost of time.

## Caching

`--cache DIR` keeps the token maps of a frozen encoder (half precision, one file per scan, grain, blocks and curves)
and loads them in the `--workers` with the scans. For the probe it is the `--maps` directory of
[extraction](extract.md#token-maps-for-dense-models); the U-Net reads its own cells. Fine grains of dense tasks are
never cached.

## Training loop

| Option | Default (volume-level / dense) |
|---|---|
| `--batch` | 16 scans / 2 tiles per optimizer step (probe: 16 crops) |
| `--max-steps` | 5000 / 12500 (probe: 2000) |
| `--eval-every` | 100 / 2500 (probe: 250) |
| `--patience` | 10 / 0 (probe: 5) validations without improvement (0: never stop) |
| `--epochs` | instead of `--max-steps`: passes over the training scans |
| `--weight-decay` | 0.05 / 1e-4 (probe: 0.01) |
| `--optimizer`, `--optimizer-args` | `AdamW`, `{}`: any `torch.optim` class and its other arguments, e.g. `SGD '{"momentum": 0.99, "nesterov": true}'` |
| `--clip` | gradient norm clipping, 1 / 12 (probe: 1) |
| `--workers` | 8 processes loading scans while the GPU trains |

Warmup over 5% of the steps, then cosine decay.

## Resuming

`<out>/last.pt` holds the whole training state (head, trained encoder parameters, optimizer, schedule, early
stopping), written at every validation and at least every 15 minutes. Launched again with the same `--out`, a run
restarts where it stopped: on a cluster, a job cut by its time limit is simply submitted again.
