"""Enriched heatmaps from pandas DataFrames, drawn on matplotlib axes.

The data path is plain tables: :func:`windows` (one row per region, for
``pymisha.gextract_matrix``) or :func:`bins` (one row per bin, for ``pymisha.gextract``,
scale-regions, or :func:`read_bigwig`), followed by :func:`matrices` / :func:`matrix`.
Drawing functions have the shape ``fn(data, ax, rows, **style)``, where ``rows`` (from
:func:`arrange`) is the one object that keeps every panel aligned.
"""

from enriched_heatmap._bins import bins, matrices, matrix, windows
from enriched_heatmap._matrix import NormalizedMatrix
from enriched_heatmap.bigwig import read_bigwig
from enriched_heatmap.datasets import example_genome, example_peaks, example_values
from enriched_heatmap.draw import (
    annotation,
    colorbar,
    group_labels,
    heatmap,
    legend,
    legends,
    limits,
    palette,
    profile,
)
from enriched_heatmap.layout import Grid, figure, plot
from enriched_heatmap.ordering import HClust, hclust, kmeans, score
from enriched_heatmap.rows import Rows, arrange

__version__ = "0.5.0"

__all__ = [
    "Grid",
    "HClust",
    "NormalizedMatrix",
    "Rows",
    "annotation",
    "arrange",
    "bins",
    "colorbar",
    "example_genome",
    "example_peaks",
    "example_values",
    "figure",
    "group_labels",
    "hclust",
    "heatmap",
    "kmeans",
    "legend",
    "legends",
    "limits",
    "matrices",
    "matrix",
    "palette",
    "plot",
    "profile",
    "read_bigwig",
    "score",
    "windows",
]
