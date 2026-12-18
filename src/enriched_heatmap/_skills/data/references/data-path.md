# Regions to matrices

## eh.windows (fixed-width windows for `pm.gextract_matrix`)

```python
w = eh.windows(regions, upstream=1000, downstream=1000, bin_size=20,
               anchor="center", genome=None, id=None,
               cols=("chrom", "start", "end"), strand="strand",
               snap=None, centered=None)
# -> DataFrame chrom, start, end, region, minus (one row per in-bounds region)
```

- Every row has uniform width `n_bins * bin_size` and lies inside `[0, chrom_len]`
  (out-of-bounds windows are omitted from `w` so `gextract_matrix` never errors, and
  restored as all-NaN rows by `eh.matrices` / `eh.matrix`).
- `anchor`:
  - `"center"`: strand-mirrored midpoint (`(s+e)//2` on `+`, `(s+e+1)//2` on `-` when
    uncentred; `(s+e)//2` on `+`, `(s+max(s, e-1))//2` on `-` when `centered=True`).
    Guarantees 0 bp `+/-` shift for both odd and even widths.
  - `"start"`: 5' end (`start` on `+`, `end` on `-`; ideal for mixed-width motif tables
    in one `gextract_matrix` call).
  - `"end"`: 3' end.
  - `"body"`: fixed-width motif/feature body plus flanks (`[start - upstream, end +
    downstream)` on `+`, flanks swapped on `-`). All regions must share one positive
    width divisible by `bin_size`; produces a `scale_regions` matrix with guides at `0`
    and width.
- `strand=`: column name (default `"strand"` — missing default treats all as `+`, missing
  custom column raises `KeyError`), a 1D sequence/Series of `"+"`/`"-"` or `1`/`-1`
  (booleans rejected), or `None` for unflipped genomic orientation.
- `snap=n`: aligns windows to a fixed-bin track's stored grid (see `references/pymisha.md`),
  implies `centered=True`, `bin_size` must be an odd multiple of `n`.
- `centered=True` (without `snap=`): adds a middle bin centred on the anchor base
  (`bin_size` must be odd, e.g. `bin_size=1` for odd-width motifs or 1 bp summits).

## eh.bins (per-bin table for scale-regions, `gextract`, or `read_bigwig`)

```python
b = eh.bins(regions, upstream=1000, downstream=1000, bin_size=20,
            anchor="center", body_bins=None, genome=None, id=None,
            cols=("chrom", "start", "end"), strand="strand", snap=None,
            centered=None)
# -> DataFrame chrom, start, end, region, bin (one row per bin)
```

- `upstream`/`downstream` must be multiples of `bin_size` (ValueError).
- `anchor`: `"center"` (strand-mirrored), `"start"` (5' end / TSS), `"end"` (3' end). No `"tss"` alias.
- Minus-strand rows: `bin` 0 is the genomic right end (matrix is already 5' -> 3').
- `body_bins=n` -> scale-regions: `upstream//bin_size` flank bins, `n` body bins of equal
  fractional width, `downstream//bin_size` flank bins. Bodies shorter than `n` bp are
  sampled at 1 bp; zero-length bodies have no body bins.
- `genome=` (dict or `pm.gintervals_all()`): bins past chromosome ends are dropped and
  chrom names are matched with/without `chr`. Unknown chrom raises `KeyError`.
- Duplicate region identifiers raise `ValueError`; `reset_index()` or `id=`.

## Filling values

```python
arr  = pm.gextract_matrix(exprs, w, iterator=bin_size)               # with eh.windows
vals = pm.gextract(exprs, intervals=b, iterator=b, colnames=names)   # with eh.bins
vals = eh.read_bigwig({"atac": "atac.bw", "chec": "chec.bw"}, b)     # with eh.bins
vals = eh.example_values(b, ["chec", "atac"])                        # toy data
```

`eh.read_bigwig(paths, bins, agg="mean")`: `agg` in mean/sum/max/min; mean ignores bp
with no data; a bin with none is NaN. Needs pyBigWig.

## eh.matrices / eh.matrix

```python
mats = eh.matrices(arr, w, colnames=["dbd", "wt"])   # 2D/3D ndarray (or dict of 2D arrays) + windows
m    = eh.matrix(arr2d, w, name="atac")              # single 2D array + windows

mats = eh.matrices(vals, b)                          # long DataFrame + bins
m    = eh.matrix(vals, b, value="atac")              # one column; value optional if only one
```

- With `windows`: reverses minus-strand rows `::-1`, places rows by `w["region"]`,
  restores out-of-bounds regions as NaN rows. Handles 2D arrays from single-expression
  `gextract_matrix(["e"], w)` cleanly when `colnames` has 1 name.
- With `bins`: value columns = every column except chrom/start/end/intervalID/region/bin.
  Rows placed by `region`+`bin`, `intervalID`, or row-for-row `start`/`end`.
- "lost its layout" ValueError: `w`/`b` was rebuilt or saved/reloaded (dropping `.attrs`).
- `dtype=np.float64` for raw counts above 16.7 million (default `float32`).

## NormalizedMatrix

Fields: `values` (n_regions, n_bins), `region_index`, `mode`
(`"reference_point"`/`"scale_regions"`), `upstream`, `downstream`,
`bin_size`, `target_bins`, `centered`, `name`. Build one directly from an array with
`eh.NormalizedMatrix(values, region_index=ids, upstream=, downstream=, bin_size=)`;
the column count must equal `upstream/bin_size + downstream/bin_size` (plus
`target_bins`, plus 1 with `centered=True`), and `subtract`/`log2_ratio` need identical geometry. Matrices
compare by identity (`==` is `is`).

Selection: `m.loc[ids]`, `m.loc[a:b]` (labels, end inclusive), `m.iloc[pos]`,
`m.reindex(ids)`, `m.dropna_regions()`. A boolean Series in `.loc` is aligned to
`region_index` by label and raises if the labels differ (`KeyError`) or it holds NA; for a
positional mask pass `.to_numpy()`. `Rows`/`arrange` need unique region ids.
Transforms (all return new matrices): `log1p`, `log2p(pc)`, `zscore(axis=1)`,
`clip_quantile(lo, hi)`, `smooth(sigma)` (NaN-aware, along bins),
`log2_ratio(other, pseudocount=1)`, `subtract(other)` (other aligned by
region). Geometry: `x_extent`, `bin_centers()`, `to_dataframe()`.
