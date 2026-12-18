# With pymisha

<!-- requires: pymisha -->

For fixed-width reference-point heatmaps and 1 bp motif footprints, pair `eh.windows`
with `pymisha.gextract_matrix`: `eh.windows` emits one in-bounds window per region
(strand-mirrored, with optional grid snapping), `gextract_matrix` evaluates expressions
directly into a NumPy array with automatic chunking, and `eh.matrices` reverses
minus-strand rows 5' -> 3' into `NormalizedMatrix` objects. For variable-width
scale-regions (`body_bins=`), `eh.bins` still builds one row per bin for `gextract`.
This page runs against pymisha's bundled example database.

```python
import numpy as np
import pandas as pd
import pymisha as pm
import enriched_heatmap as eh

pm.gdb_init_examples()
print(pm.gtrack_ls())
```

```text
['array_track', 'dense_track', 'rects_track', 'sparse_track', 'subdir.dense_track2']
```

## Regions

Peaks from a threshold taken from the track's own distribution, not a hard-coded
number:

```python
thr = float(pm.gquantiles("dense_track", percentiles=0.99, intervals=pm.gintervals_all()).iloc[0])
peaks = pm.gscreen(f"dense_track > {thr}", intervals=pm.gintervals_all())
print(f"{len(peaks)} peaks above {thr:.2f}")
```

```text
111 peaks above 0.34
```

## Windows, then one `gextract_matrix`

```python
genome = pm.gintervals_all()
w = eh.windows(peaks, upstream=1000, downstream=1000, bin_size=50, genome=genome)

arr = pm.gextract_matrix(["dense_track", "np.log2(dense_track + 0.01)"], w, iterator=50)
print(arr.shape)
```

```text
(111, 40, 2)
```

- `w` has one row per valid region (`chrom, start, end, region, minus`), not one row per
  bin, and `gextract_matrix` chunks automatically inside `CONFIG["max_data_size"]`.
- Pass every expression to **one** `gextract_matrix` call; misha evaluates them in a
  single genome pass, and `eh.matrices(..., colnames=...)` wraps each slice into a
  `NormalizedMatrix` (also accepting a 2D array when given one expression).

```python
mats = eh.matrices(arr, w, colnames=["dense", "log_dense"])
print(mats["dense"])
```

```text
NormalizedMatrix(shape=(111, 40), mode='reference_point', upstream=1000, downstream=1000, bin_size=50 name='dense')
```

## Virtual tracks and `snap=` for fixed-bin tracks

Each bin gets a value computed from the track's stored bins that it touches. A plain
track name gives their mean; a virtual track picks another aggregator, e.g. the sum for
count data (ChEC, ATAC, MNase cuts):

```python
pm.gvtrack_create("dense_sum", "dense_track", func="sum")
pm.gvtrack_create("dense_max", "dense_track", func="max")
vt_arr = pm.gextract_matrix(["dense_track", "dense_sum", "dense_max"], w, iterator=50)
print(np.round(vt_arr[0, :3, :], 3))
```

```text
[[0.11 0.22 0.12]
 [0.07 0.14 0.12]
 [0.05 0.1  0.08]]
```

Stored bins are **not weighted by overlap**. `dense_track` is stored in 50 bp bins; a
heatmap bin covering 40 bp of one (value 0.1) and 10 bp of the next (value 0) gets
their plain mean, and `sum` counts both in full:

```python
probe = pd.DataFrame({"chrom": ["chr1"], "start": [1010], "end": [1060]})
print(pm.gextract("dense_track", intervals=probe.assign(end=1100), iterator=50)["dense_track"].tolist())
print(pm.gextract(["dense_track", "dense_sum"], intervals=probe, iterator=probe).iloc[:, 3:5])
```

```text
[0.10000000149011612, 0.0]
   dense_track  dense_sum
0         0.05        0.1
```

For a fixed-bin track, make `bin_size` an odd multiple of the stored bin size (usually
equal to it) and pass `snap=` (the stored bin size) to `eh.windows`. Every heatmap bin
then covers whole stored bins, sums are exact, and when `bin_size == snap` every window
start is a multiple of `iterator`, keeping `gextract_matrix` on its fast native path.
The layout becomes centred (`upstream/bin_size + 1 + downstream/bin_size` bins, x = 0
at the middle of the anchor bin):

```python
snapped = eh.windows(peaks, upstream=1000, downstream=1000, bin_size=50, snap=50, genome=genome)
print((snapped.start % 50 == 0).all(), snapped.shape)
```

```text
True (111, 5)
```

Shifted views (`sshift=`/`eshift=`), PWM scores (`func="pwm"`) and distances to an
interval set (`func="distance"`) work the same way: define the virtual track, extract
it by name. Sparse tracks are NaN where nothing is stored; fill inside the expression
if zeros are meant, e.g. `"np.where(np.isnan(sparse_track), 0, sparse_track)"`.

## Stranded regions and 1 bp motif footprints

`pymisha.gextract_matrix` ignores `strand` and always returns columns left-to-right.
`eh.windows` handles strand alignment before extraction: on minus-strand rows it swaps
`upstream` and `downstream` and mirrors the anchor point, and `eh.matrices` / `eh.matrix`
reverses those rows `::-1`. Plus and minus strands align to the exact base pair for both
odd and even motif widths:

- **`anchor="start"`**: 5'-aligned (`x = 0` is base 0 of the motif, `[0, L)` is the motif
  on both strands). All motif families share one window width, so mixed-width motif tables
  run in a single `gextract_matrix` call.
- **`anchor="body"`**: for a single fixed-width motif (e.g. 15 bp GRE), builds
  `[start - upstream, end + downstream)` on `+` (flanks swapped on `-`) and puts vertical
  guides at both motif edges (`0` and `L`).
- **`anchor="center"`** (optionally with `centered=True` for an odd `2W + 1` window
  centred on the middle base of an odd-width motif or 1 bp summit): pass a custom
  `strand=` column or 1D array to flip by partner-motif side rather than genomic strand.

```python
ann = pm.gintervals_load("annotations")
print(ann[["chrom", "start", "end", "strand"]].head(4))

tss = eh.windows(ann, upstream=500, downstream=500, bin_size=50, anchor="start", genome=genome)
around = eh.matrix(pm.gextract_matrix("dense_track", tss, iterator=50), tss, name="dense")
print(around.shape, int(np.isnan(around.values).all(axis=1).sum()))
```

```text
  chrom  start   end  strand
0  chr1     20  2000       1
1  chr1   2500  2600       1
2  chr2     20  2000       1
3  chr2   3000  8000      -1
(8, 20) 2
```

Windows that extend past a chromosome edge are omitted from `tss` (so `gextract_matrix`
never errors) and restored as all-NaN rows in `around`, keeping `region_index` aligned
to `ann`.

Typical 1 bp motif footprinting workflow (e.g. ChEC-seq / ATAC cut tracks):

```py
# Mixed motifs (different widths) in one call, 5'-aligned at x = 0:
w = eh.windows(motifs, upstream=100, downstream=120, bin_size=1, anchor="start", genome=pm.gintervals_all())
arr = pm.gextract_matrix(list(exprs_bp.values()), w, iterator=1)
mats = eh.matrices(arr, w, colnames=exprs_bp.keys())

# Single fixed-width motif (e.g. 15 bp GRE) with guides at 5' and 3' edges:
gre = motifs[motifs["simple_name"] == "GRE(NR),IR3"]
w_gre = eh.windows(gre, upstream=100, downstream=100, bin_size=1, anchor="body", genome=pm.gintervals_all())
mats_gre = eh.matrices(pm.gextract_matrix(list(exprs_bp.values()), w_gre, iterator=1),
                       w_gre, colnames=exprs_bp.keys())

# Verify +/- alignment directly on the average metaprofile:
eh.profile(mats_gre["wt"], ax, rows=eh.arrange(mats_gre["wt"], groups=gre["strand"]))
```

## Scale-regions (`eh.bins` + `gextract`)

Because `gextract_matrix` requires every window to have the same width, use `eh.bins`
with `pm.gextract(..., intervals=b, iterator=b)` when scaling variable-width bodies
(`body_bins=`), or when you want partial bins near chromosome ends kept instead of
dropping the whole window:

```python
b = eh.bins(ann, upstream=500, downstream=500, bin_size=50, body_bins=10, genome=genome)
body_mat = eh.matrix(pm.gextract("dense_track", intervals=b, iterator=b), b)
print(body_mat)
```

```text
NormalizedMatrix(shape=(8, 30), mode='scale_regions', upstream=500, downstream=500, bin_size=50, target_bins=10 name='dense_track')
```

## To a figure

```python
rows = eh.arrange(mats["dense"])
fig, grid = eh.plot({"dense_track": mats["dense"]}, rows=rows, band="sem", height=3.5)
```

![pymisha heatmap](../images/pymisha-dense.png)

## Coordinates and names

- misha and this package are both 0-based, half-open. Never add or subtract 1.
- `eh.windows` / `eh.bins` normalize chromosome prefixes against `genome=pm.gintervals_all()`.
- Keep `gmultitasking` on: `gextract_matrix` preserves window row order and `eh.matrices`
  matches `eh.bins` rows by `intervalID`.
