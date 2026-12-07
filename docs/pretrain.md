# Pretraining

```bash
python -m horus.pretrain configs/pretrain.yaml                         # one GPU
torchrun --nproc_per_node 4 -m horus.pretrain configs/pretrain.yaml    # several
python -m horus.pretrain configs/pretrain.yaml train.lr=2e-4 data.batch_scans=48   # any key changed on the line
```

The data are a CSV with a column `path` (NIfTI files) and, optionally, `session`: scans of one imaging session share
it, and each scan is batched with another of its session (the session level of the objective).

[`configs/pretrain.yaml`](../configs/pretrain.yaml) is the recipe of Horus-1024/16; its header lists the keys that
change for the other two sizes. Scans are drawn uniformly from the CSV: the released models balanced their pool by dataset and
contrast (weights proportional to the square root of their size), which you can reproduce by repeating or
subsampling rows.

A run resumes from its `state.pt`. Encoders are saved every `save_every` iterations with `save_pretrained`, so
`Horus.from_pretrained("<out>/encoder_step024000")` loads them (`<out>/encoder` at the end), and every script of the
repository takes them as `--model`.
