# Feature extraction: every option

```bash
python -m horus.extract --model MICC-UniFi/Horus-1024-16 --csv data.csv --out feats/ \
    --grains 16,8 --layers quartiles --summary mean,std,cov --maps
```

`data.csv` has a column `path` and, optionally, `split` (`train`, `val`, `test`). Other columns are ignored, so the
CSV of [training](train.md) works as it is.

| Option | Values | Default |
|---|---|---|
| `--grains` | cell sides in mm | `16` |
| `--layers` | `last`, `quartiles` (blocks at 1/4, 1/2, 3/4 and all of the depth), `all`, or block numbers `4,8` | `quartiles` |
| `--summary` | `mean`; `std` (mean and per-channel standard deviation); `cov` (mean and square root of the covariance on its 64 principal directions) | `mean` |
| `--curves` | curves averaged per read; `raster,morton,hilbert` for the three pretraining curves | `hilbert` |
| `--pca-scans` | scans the principal directions of `cov` are fitted on | `200` |
| `--maps` | also keep each token map in `<out>/maps` (half precision) | off |
| `--workers` | processes loading scans while the GPU reads | `4` |

## Output

`<out>/features.pt`:

```python
{"paths": [...], "splits": [...], "grains": [16.0, 8.0], "layers": [4, 8, 12, 16], "curves": ["hilbert"],
 "features": {"16mm/layer8/mean": Tensor[N, D], ...},   # one matrix per grain, block and summary
 "pca": {"16mm": Tensor[L, d, 64], ...} or None}
```

`cov` fits its principal directions on the rows of split `train` (on every row when there is no `split` column), so
that every split is projected on the same directions without looking at validation or test scans.

## Token maps for dense models

`--maps` keeps every token map read, one file per scan and grain: `tokens` `[L, X', Y', Z', d]` on the cell grid and
`fg`. The directory is the cache of [`train --cache`](train.md#caching), so a dense probe trained afterwards on
the same grains, blocks and curves reads nothing again. Maps at 4 and 2 mm are large (about 0.4 and 2.4 GB per head
scan and block): the dense probe reads those grains only where the target is and never stores them.

In Python, one read gives several blocks at once:

```python
out = model.encode(volume, spacing, grain=8, layers=[4, 8, 12, 16])   # tokens [4, X', Y', Z', 1024], mean [4, 1024]
```
