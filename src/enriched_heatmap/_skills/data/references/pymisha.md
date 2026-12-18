# pymisha workflows

## Primary path: `eh.windows` + `pm.gextract_matrix`

Use this for all fixed-width reference-point heatmaps and 1 bp motif footprints.
`eh.windows` builds one row per in-bounds region (no huge per-bin table) and
`gextract_matrix` chunks automatically inside `CONFIG["max_data_size"]`:

```python
import pymisha as pm
import enriched_heatmap as eh

pm.gdb_init("/path/to/trackdb")
w = eh.windows(peaks, upstream=1000, downstream=1000, bin_size=20, snap=20,
               genome=pm.gintervals_all())
arr = pm.gextract_matrix(["chec.msn2", "atac.wt"], w, iterator=20)
mats = eh.matrices(arr, w, colnames=["msn2", "atac"])
```

- Pass all expressions in **one** `gextract_matrix` call, with `iterator=` matching
  `bin_size=`. `gextract_matrix` supports `device="cuda"` as well.
- `eh.matrices(arr, w, colnames=...)` handles both 3D `(N, L, E)` and 2D `(N, L)`
  (when given a single expression, which `gextract_matrix` squeezes to 2D), reverses
  minus-strand rows `::-1`, and restores off-chromosome regions as all-NaN rows.
- For a single track, `eh.matrix(arr, w, name="atac")` returns one `NormalizedMatrix`.
- **Fixed-bin tracks (`snap=`):** stored bins are **not weighted by overlap** (a bin
  straddling two stored bins gets their unweighted mean, and `sum` counts both in full).
  Pass `snap=<stored bin size>` (`pm.gtrack_info(track)["bin_size"]`) with `bin_size` an
  odd multiple of `snap` (usually equal). When `bin_size == snap`, every window start is
  a multiple of `iterator`, keeping `gextract_matrix` on its fast native C++ path; the
  layout becomes centred (one extra middle bin, x = 0 at its middle).
- **1 bp motif footprints:**
  - Mixed motif widths in one call: `anchor="start"`, `bin_size=1` (`x = 0` is motif 5'
    base; `[0, L)` is the motif on both `+` and `-` strands with 0 bp shift).
  - Single fixed-width motif: `anchor="body"`, `bin_size=1` (`[start - U, end + D)` on `+`,
    flanks swapped on `-`; guides at `0` and `L`).
  - Centered odd-width motifs / 1 bp summits: `anchor="center"`, `centered=True`, `bin_size=1`.
  - Custom orientation (e.g. partner-motif side): pass `strand="col"` or a 1D array of
    `1`/`-1` to `eh.windows(...)`.
  - Verify 1 bp `+/-` alignment directly with
    `eh.profile(mat, ax, rows=eh.arrange(mat, groups=motifs["strand"]))`.

## Scale-regions / per-bin path: `eh.bins` + `pm.gextract`

Use `eh.bins` when scaling variable-width bodies (`body_bins=...`) or when partial bins
near chromosome ends must be kept:

```python
b = eh.bins(genes, upstream=1000, downstream=1000, bin_size=50, body_bins=40,
            genome=pm.gintervals_all())
vals = pm.gextract(["chec.msn2", "atac.wt"], intervals=b, iterator=b,
                   colnames=["msn2", "atac"])
mats = eh.matrices(vals, b)
```

- `intervals=b, iterator=b` returns one row per bin with `intervalID`; never pass
  `iterator=<int>` to `gextract` over unaligned windows (misha tiles from chrom start).
- Per-bin aggregation uses virtual tracks: `pm.gvtrack_create("chec_sum", "chec.msn2",
  func="sum")`; also `max`, `min`, `avg`, `pwm`, `distance`, with `sshift=`/`eshift=`.
- Expressions are Python: NA fill is `"np.where(np.isnan(t), 0, t)"`.
- Peak thresholds come from `pm.gquantiles(expr, percentiles=0.99,
  intervals=pm.gintervals_all())`, not literals.
- `pm.gintervals_load("set")` strands are `1`/`-1`; both `eh.windows` and `eh.bins` read
  them directly. Always pass `genome=pm.gintervals_all()`.
