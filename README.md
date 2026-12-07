<div align="center">

# Horus

### A Foundation Model for MRI at Any Grain and Any Scale

Francesco Correnti<sup>1</sup>, Vincenzo Yuto Civale<sup>1</sup>, Andrew D. Bagdanov<sup>1</sup>, Alberto Magi<sup>1</sup>, Pietro Pala<sup>1</sup>, Niccolò Biondi<sup>2</sup>

<sup>1</sup>University of Florence &nbsp;&nbsp; <sup>2</sup>University of Trento

[![arXiv](https://img.shields.io/badge/arXiv-2612.04594-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.04594)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107)](https://huggingface.co/collections/MICC-UniFi/horus)
[![Code license](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](LICENSE)
[![Weights license](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE_WEIGHTS)
<br>
[![Python](https://img.shields.io/badge/python-3.11-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76b900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

<img src="assets/teaser.png" width="100%" alt="Horus">

</div>

Horus reads an MRI scan at a chosen **grain**: it divides the scan into cubic cells of that side in millimeters and
turns each cell into one token. One set of weights serves every cell size and every scan spacing, with no resampling.

- **Any grain.** A learned continuous kernel, integrated over the native voxels of each cell, embeds cells of any
  size: 16 mm for the whole head in 2.5k tokens, 2 mm for small structures.
- **Any scale.** Hybrid linear attention (Gated DeltaNet-2 and attention blocks along space-filling curves) keeps the
  whole scan in context, even at fine grains.
- **Look closer where it matters.** Any subset of cells can be read, so the frozen encoder reads finely only a region
  of interest.
- **Pretrained** with multi-grain LeJEPA on 977,613 public brain MRI volumes. Against eleven other MRI foundation
  models on 33 tasks, it has the highest win rates on volume-level and dense tasks, on the brain and also on the body,
  which it never saw in pretraining.

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Models](#models)
- [Data](#data)
- [Feature extraction](#feature-extraction)
- [Training on a task](#training-on-a-task)
- [Pretraining](#pretraining)
- [License](#license)
- [Citation](#citation)

## Installation

Linux with an NVIDIA GPU (the Gated DeltaNet-2 kernels are written in Triton). Tested with Python 3.11,
PyTorch 2.8 and CUDA 12.8.

```bash
conda create -n horus python=3.11 -y && conda activate horus
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install --no-deps "git+https://github.com/NVlabs/GatedDeltaNet-2@a5552fe3c67e0ebc7ef1220df68ae8896ec62d56"
git clone https://github.com/miccunifi/Horus && cd Horus
pip install -e .
```

> [!NOTE]
> Gated DeltaNet-2 is installed from its official repository and is not part of this one: it is released under the
> NVIDIA Source Code License-NC (non-commercial). `--no-deps` keeps the PyTorch installed above.

## Quickstart

```python
import torch
from horus import Horus, load

model = Horus.from_pretrained("MICC-UniFi/Horus-1024-16").cuda().eval()
volume, spacing = load("scan.nii.gz")          # native voxels, any contrast, any spacing

with torch.inference_mode():
    out = model.encode(volume, spacing, grain=16)   # cells of 16 mm, read along a Hilbert curve

out["mean"]     # [1024]             scan embedding (mean token over the foreground cells)
out["tokens"]   # [X', Y', Z', 1024] one token per cell, on the cell grid
out["fg"]       # [X', Y', Z']       foreground cells
```

No resampling, registration, skull stripping or bias correction is needed. `encode` is the only entry point to the
model: the grain (any size in mm; pretrained at 16, 8, 4 and 2), the curves, the cells to read and the blocks to
return are its parameters, and every script of this repository goes through it.

```python
fine = model.encode(volume, spacing, grain=2, cells=my_mask)   # 2 mm, only inside a region of interest
```

All parameters, selective reading and memory: [docs/encode.md](docs/encode.md).

## Models

| Model | Parameters | Width x blocks | Win rate, volume-level (brain / body) | Weights |
|---|---|---|---|---|
| Horus-1024/8 | 121M | 1024 x 8 | 69 / 58 | [![HF](https://img.shields.io/badge/%F0%9F%A4%97-Horus--1024--8-ffc107)](https://huggingface.co/MICC-UniFi/Horus-1024-8) |
| Horus-1024/16 | 238M | 1024 x 16 | 75 / 60 | [![HF](https://img.shields.io/badge/%F0%9F%A4%97-Horus--1024--16-ffc107)](https://huggingface.co/MICC-UniFi/Horus-1024-16) |
| Horus-2048/8 | 464M | 2048 x 8 | 80 / 69 | [![HF](https://img.shields.io/badge/%F0%9F%A4%97-Horus--2048--8-ffc107)](https://huggingface.co/MICC-UniFi/Horus-2048-8) |

Win rate: share of eleven other MRI foundation models beaten by more than one standard error, frozen encoders,
averaged over the tasks of each domain.

## Data

Both scripts below read one CSV, one row per scan:

```csv
path,label,split
scans/sub-001.nii.gz,1,train
scans/sub-002.nii.gz,0,val
scans/sub-003.nii.gz,1,test
```

`label` is a class or a number for volume-level tasks, or the path of a NIfTI map on the voxels of the scan for
dense tasks (segmentation, landmarks, voxel-wise regression).

## Feature extraction

```bash
python -m horus.extract --model MICC-UniFi/Horus-1024-16 --csv data.csv --out feats/ \
    --grains 16,8 --layers quartiles --summary mean,std,cov
```

`feats/features.pt` holds one matrix per grain, block and summary (`features["16mm/layer8/mean"]`, one row per scan),
ready for linear probes. A summary turns the token map of a scan into one vector: `mean`, `std` (mean and
per-channel standard deviation) or `cov` (mean and square root of the covariance on 64 principal directions, fitted
on the training split).

**For dense models**, `--maps` also keeps each token map, one token per cell on the cell grid: the input of a
segmentation or detection head of your own, and the cache that `horus.train` reads instead of the encoder.

All options: [docs/extract.md](docs/extract.md).

## Training on a task

```bash
python -m horus.train --model MICC-UniFi/Horus-1024-16 --csv data.csv --task classification --out runs/age
```

One script trains a head on a frozen encoder (probing) or together with parts of it (fine-tuning). Validation
keeps the best checkpoint and stops early, and the test split is scored once with the best
checkpoint. `--task` is `classification` or `regression` (one prediction per scan), or `segmentation` or `landmarks`
(one per voxel; `regression` with label maps too).

- **Volume-level tasks.** The head (linear or an MLP) reads the summaries of the token maps, as in extraction.
- **Dense tasks.** The head is a light probe: each token map is normalized and projected to
  `--channels` (64), the maps of all grains are interpolated on one 2 mm grid and summed, and a linear (or
  convolutional) layer predicts every voxel. It trains on crops and predicts whole scans by sliding windows. Coarse
  grains are read on the whole scan, so every crop sees the global context; fine grains (4, 2 mm) are read only
  around the target, so 2 mm stays affordable.
- **A U-Net on top (`--head unet`).** nnU-Net's U-Net written in millimeters: its stages are cells of fixed size in mm
  on the native voxels and its kernels are continuous in mm, so no scan is resampled. Horus reads each scan on exactly
  the cells of the U-Net's stages and its tokens are added to the U-Net's features there.

**The configuration comes from the data.** Options left unset follow a fingerprint of the training split
(`fingerprint.json` in the output) with fixed rules: volume-level tasks read 16 and 8 mm at the depth
quartiles and pick the summary and the head on validation; dense tasks read 16 and 8 mm, and add 4 and 2 mm when the
target is thinner than two 8 mm cells. Every other choice (blocks, curves, probe width, learning rates) changes the
output too: [docs/train.md](docs/train.md#what-else-changes-the-result) lists the runs worth comparing on
validation.

**The encoder can train too.** `--unfreeze` trains the last `n` blocks, the first ones (`first:n`), the tokenizer
(`embed`) or everything (`full`) next to the head; with the default `0` the encoder is frozen and its maps are read
once (and kept across runs with `--cache`). All the published results use frozen encoders.

Runs save their state and resume when launched again. All options, outputs and the selective reading:
[docs/train.md](docs/train.md).

**The U-Net head against nnU-Net.** The same U-Net configured by nnU-Net (plan, resampling, network), trained with
the same budget (12,500 steps of 2 tiles, no augmentation) on the same scans, with the same post-processing chosen
on validation. Test Dice:

| Task (test scans) | nnU-Net | U-Net in mm | U-Net in mm + Horus |
|---|---|---|---|
| Spine, 19 structures (SPIDER, 91) | 0.821 | **0.860** | 0.843 |
| Glioma, whole tumor (UCSF-PDGM, 404) | 0.747 | 0.810 | **0.822** |

Without post-processing, nnU-Net falls to 0.698 on the glioma task and the U-Nets in mm stay at 0.810 and 0.821.
Horus helps on the brain, where it was pretrained, and not on the spine: `--grains ''` trains the U-Net alone.
Details: [docs/train.md](docs/train.md#the-u-net-head).

## Pretraining

```bash
torchrun --nproc_per_node 4 -m horus.pretrain configs/pretrain.yaml
```

A CSV of NIfTI paths and the recipe of Horus-1024/16 ([configs/pretrain.yaml](configs/pretrain.yaml)); details in
[docs/pretrain.md](docs/pretrain.md).

## License

- Code: Apache License 2.0 ([LICENSE](LICENSE)).
- Weights: CC BY-NC-SA 4.0 ([LICENSE_WEIGHTS](LICENSE_WEIGHTS)). The pretraining data include FOMO300K and MR-RATE,
  both distributed under CC BY-NC-SA 4.0, with additional data use agreements for some cohorts.
- Gated DeltaNet-2, a required dependency installed separately, is under the NVIDIA Source Code License-NC.

> [!WARNING]
> Horus is a research model. It is not a medical device and must not be used for clinical decisions.

## Citation

If you find Horus useful, please cite:

```bibtex
@article{correnti2026horus,
  title   = {Horus: A Foundation Model for MRI at Any Grain and Any Scale},
  author  = {Correnti, Francesco and Civale, Vincenzo Yuto and Bagdanov, Andrew D. and Magi, Alberto and Pala, Pietro and Biondi, Niccol{\`o}},
  journal = {arXiv preprint arXiv:2612.04594},
  year    = {2026}
}
```

## Acknowledgements

Horus builds on [Gated DeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and
[LeJEPA](https://arxiv.org/abs/2511.08544), and on public MRI datasets.
