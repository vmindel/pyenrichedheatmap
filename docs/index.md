# pyenrichedheatmap

Enriched heatmaps (signal around a set of regions, one row per region) from pandas
DataFrames, drawn on matplotlib axes. The layout follows R's
[EnrichedHeatmap](https://github.com/jokergoo/EnrichedHeatmap); the data model follows
[pymisha](https://pypi.org/project/pymisha/): everything in and out is a table.

```python
import pymisha as pm
import enriched_heatmap as eh

w = eh.windows(peaks, upstream=1000, downstream=1000, bin_size=20, snap=20, genome=pm.gintervals_all())
arr = pm.gextract_matrix(["chec.msn2", "atac.wt"], w, iterator=20)
mats = eh.matrices(arr, w, colnames=["msn2", "atac"])

rows = eh.arrange(mats["msn2"], groups=eh.kmeans(mats, k=3))
fig, grid = eh.plot(mats, rows=rows, annotations={"class": peaks["class"]})
```

![Overview](images/overview.png)

- **Windows or bins in.** `eh.windows` turns regions into one fixed-width window per
  region for `pymisha.gextract_matrix` (fast, chunked, ideal for reference-point
  heatmaps and 1 bp motif footprints); `eh.bins` expands one row per bin for
  variable-width scaled bodies (`body_bins=`), `gextract`, or `eh.read_bigwig`.
  `eh.matrices` orients minus-strand rows 5' -> 3' and wraps either into matrices.
- **Functions on axes.** `eh.heatmap`, `eh.profile` and `eh.annotation` each draw one
  panel on an axes you provide, so any matplotlib layout works. `eh.figure` and
  `eh.plot` cover the usual one.
- **One object for alignment.** `eh.arrange` returns the row order and split; pass it
  to every panel. Data are matched to it by region identifier, never by position.
- **Small vector PDFs.** Heatmap bodies are rasterised and averaged to the pixel
  height, everything else stays vector.

## Where next

| | |
|---|---|
| [Quick start](tutorials/quickstart.md) | from a peak table to a clustered figure |
| [Regions to matrices](tutorials/data.md) | anchors, strand, scale-regions, bigWigs, transforms |
| [With pymisha](tutorials/pymisha.md) | track expressions and virtual tracks into matrices |
| [Building figures](tutorials/figures.md) | ordering, splits, custom layouts, shared and diverging scales |
| [Coming from R](tutorials/from-r.md) | EnrichedHeatmap and ComplexHeatmap equivalents |
| [Claude Code skill](claude-skill.md) | the bundled Agent Skill |
| [API reference](api/data.md) | every public function |
