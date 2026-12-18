"""Window and bin tables, and conversion from extraction outputs to matrices.

Two data paths share the same plain-table contract:

1. **Fixed-width windows** (reference-point heatmaps and 1 bp motif footprints):
   :func:`windows` produces one row per valid region (``chrom, start, end, region, minus``),
   ``pymisha.gextract_matrix(exprs, w, iterator=bin_size)`` returns a NumPy array, and
   :func:`matrices` / :func:`matrix` orient minus-strand rows 5' -> 3' and wrap the result.
2. **Per-bin tables** (scale-regions with variable-width bodies, :func:`read_bigwig`, or
   ``pymisha.gextract``): :func:`bins` produces one row per bin, extraction fills a value
   per bin, and :func:`matrices` / :func:`matrix` pivot the long table into matrices.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeGuard

import numpy as np
import pandas as pd

from enriched_heatmap._matrix import (
    Mode,
    NormalizedMatrix,
    _safe_get_indexer,
    _validate_region_index,
)

_ATTR = "enriched_heatmap"
_RESERVED = {"chrom", "start", "end", "intervalID", "region", "bin", "chrom1", "start1", "end1"}
_ANCHORS = ("center", "start", "end")
_WINDOW_ANCHORS = ("center", "start", "end", "body")

StrandArg = str | Sequence[Any] | pd.Series | np.ndarray | None


class _Regions:
    """Region identifiers kept in ``DataFrame.attrs``.

    pandas compares and deep-copies ``attrs`` in operations such as ``merge``; a bare
    ``pandas.Index`` there makes the comparison ambiguous. This wrapper is immutable,
    compares by value to a plain bool and is shared rather than copied.
    """

    __slots__ = ("index",)

    def __init__(self, index: pd.Index) -> None:
        self.index = index

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Regions) and self.index.equals(other.index)

    __hash__ = None  # type: ignore[assignment]

    def __deepcopy__(self, memo: dict[int, Any]) -> _Regions:
        return self

    def __len__(self) -> int:
        return len(self.index)


def _reject_bool_strand(strand: pd.Series) -> None:
    dt = strand.dtype
    if isinstance(dt, pd.CategoricalDtype):
        dt = dt.categories.dtype
    if pd.api.types.is_bool_dtype(dt):
        raise ValueError("`strand` must use '+'/'-' or 1/-1, not booleans.")
    if pd.api.types.is_object_dtype(dt) and any(
        isinstance(v, (bool, np.bool_)) for v in strand.to_numpy()
    ):
        raise ValueError("`strand` must use '+'/'-' or 1/-1, not booleans.")


def _is_minus(strand: pd.Series) -> np.ndarray:
    """``"-"`` (BED) and ``-1`` (misha) both mean minus strand."""
    _reject_bool_strand(strand)
    if len(strand) == 0:
        return np.zeros(0, dtype=bool)
    s = strand.astype(str).str.strip()
    return s.isin(["-", "-1", "-1.0"]).to_numpy(dtype=bool)


def _resolve_minus(
    regions: pd.DataFrame, region_ids: pd.Index, strand: StrandArg
) -> tuple[bool, np.ndarray]:
    """Resolve ``strand`` into ``(strand_oriented, minus_mask)``."""
    n = len(regions)
    if strand is None:
        return False, np.zeros(n, dtype=bool)
    if isinstance(strand, str):
        if strand in regions.columns:
            return True, _is_minus(regions[strand])
        if strand == "strand":
            return False, np.zeros(n, dtype=bool)
        raise KeyError(
            f"`regions` has no {strand!r} column; pass an existing column name, "
            "a 1D strand sequence, or strand=None."
        )
    if isinstance(strand, (bool, np.bool_, bytes, bytearray, Mapping, pd.DataFrame)):
        raise TypeError(
            f"`strand` must be a column name, 1D strand sequence, or None, "
            f"got {type(strand).__name__}."
        )
    if isinstance(strand, pd.Series):
        if strand.index.equals(region_ids):
            aligned = strand
        else:
            pos: np.ndarray | None = None
            if strand.index.is_unique:
                cand = _safe_get_indexer(strand.index, region_ids)
                if not np.any(cand < 0):
                    pos = cand
            if pos is not None:
                aligned = strand.iloc[pos]
            elif strand.index.equals(regions.index):
                aligned = strand
            elif not strand.index.is_unique:
                raise ValueError("`strand` Series index must contain unique identifiers.")
            else:
                cand = _safe_get_indexer(strand.index, regions.index)
                if np.any(cand < 0):
                    raise KeyError("`strand` Series index does not match `regions`.")
                aligned = strand.iloc[cand]
        return True, _is_minus(aligned)

    arr = np.asarray(strand)
    if arr.ndim != 1:
        raise ValueError(f"`strand` must be 1D, got shape {arr.shape}.")
    if len(arr) != n:
        raise ValueError(f"`strand` length ({len(arr)}) does not match `regions` ({n}).")
    return True, _is_minus(pd.Series(arr))


def _genome_sizes(genome: pd.DataFrame | Mapping[str, int] | None) -> dict[str, int] | None:
    if genome is None:
        return None
    if isinstance(genome, pd.DataFrame):
        chrom_col = "chrom" if "chrom" in genome.columns else genome.columns[0]
        return {str(c): int(e) for c, e in zip(genome[chrom_col], genome["end"], strict=True)}
    return {str(k): int(v) for k, v in genome.items()}


def _match_chroms(chroms: np.ndarray, sizes: dict[str, int]) -> np.ndarray:
    """Map region chromosome names onto genome names, adding or dropping ``chr``."""
    out = chroms.astype(object).copy()
    for name in pd.unique(chroms):
        if name in sizes:
            continue
        alt = name[3:] if name.startswith("chr") else f"chr{name}"
        if alt not in sizes:
            raise KeyError(
                f"Chromosome {name!r} is not in `genome` (examples: {list(sizes)[:5]}). "
                "Drop those regions or pass a matching genome table."
            )
        out[chroms == name] = alt
    return out


def _is_strict_int(val: object) -> TypeGuard[int | np.integer[Any]]:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _validate_flanks(upstream: int, downstream: int, bin_size: int) -> tuple[int, int, int]:
    if not _is_strict_int(bin_size) or int(bin_size) <= 0:
        raise ValueError("`bin_size` must be a positive integer.")
    bin_size = int(bin_size)
    if (
        not _is_strict_int(upstream)
        or not _is_strict_int(downstream)
        or int(upstream) < 0
        or int(downstream) < 0
    ):
        raise ValueError("`upstream` and `downstream` must be non-negative integers.")
    upstream, downstream = int(upstream), int(downstream)
    if upstream % bin_size or downstream % bin_size:
        raise ValueError(
            f"`upstream` ({upstream}) and `downstream` ({downstream}) must be multiples of "
            f"`bin_size` ({bin_size})."
        )
    return upstream, downstream, bin_size


def _resolve_centered(
    snap: int | None,
    centered: bool | None,
    bin_size: int,
    *,
    in_body_mode: bool,
    body_label: str,
) -> tuple[bool, int | None]:
    if centered is not None and not isinstance(centered, (bool, np.bool_)):
        raise ValueError("`centered` must be True, False, or None.")
    if snap is not None:
        if not _is_strict_int(snap) or int(snap) <= 0:
            raise ValueError("`snap` must be a positive integer.")
        snap = int(snap)
        if in_body_mode:
            raise ValueError(f"`snap` only applies to reference-point layouts ({body_label}).")
        if bin_size % snap or (bin_size // snap) % 2 == 0:
            raise ValueError(
                f"`bin_size` ({bin_size}) must be an odd multiple of `snap` ({snap}) so the "
                f"anchor bin is centred on the stored grid, e.g. bin_size={snap} or {3 * snap}."
            )
        if centered is False:
            raise ValueError(
                "`centered=False` cannot be combined with `snap=`; snapped layouts always "
                "include a centred anchor bin."
            )
        return True, snap
    if centered is True:
        if in_body_mode:
            raise ValueError(
                f"`centered=True` only applies to reference-point layouts ({body_label})."
            )
        if bin_size % 2 == 0:
            raise ValueError(
                f"`bin_size` ({bin_size}) must be odd when `centered=True` without `snap=` "
                "so the anchor base sits at the middle of the central bin."
            )
        return True, None
    return False, None


def _prepare_regions(
    regions: pd.DataFrame,
    cols: Sequence[str],
    id: str | None,
    strand: StrandArg,
    genome: pd.DataFrame | Mapping[str, int] | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
    pd.Index,
    dict[str, int] | None,
    np.ndarray | None,
]:
    c_chrom, c_start, c_end = cols
    for c in cols:
        if c not in regions.columns:
            raise KeyError(f"`regions` has no {c!r} column; pass cols=(chrom, start, end).")

    region_ids: pd.Index = (
        pd.Index(regions[id], tupleize_cols=False) if id is not None else regions.index.copy()
    )
    if not region_ids.is_unique:
        raise ValueError(
            "Region identifiers are not unique. Reset the index or pass id=<unique column>."
        )
    _validate_region_index(region_ids, "Region identifiers")

    for c in (c_chrom, c_start, c_end):
        if regions[c].isna().any():
            raise ValueError(
                f"`regions` has {int(regions[c].isna().sum())} missing values in {c!r}; "
                "drop those rows first."
            )
    chrom = regions[c_chrom].astype(str).to_numpy()
    start = regions[c_start].to_numpy(dtype=np.int64)
    end = regions[c_end].to_numpy(dtype=np.int64)
    if np.any(end < start):
        raise ValueError("Found regions with end < start.")

    use_strand, minus = _resolve_minus(regions, region_ids, strand)
    sizes = _genome_sizes(genome)
    clen: np.ndarray | None = None
    if sizes is not None:
        chrom = _match_chroms(chrom, sizes)
        clen = np.array([sizes[c] for c in chrom], dtype=np.int64)
    return chrom, start, end, minus, use_strand, region_ids, sizes, clen


def _ref_anchor(
    start: np.ndarray,
    end: np.ndarray,
    minus: np.ndarray,
    anchor: str,
    bin_size: int,
    centered: bool,
    snap: int | None,
) -> np.ndarray:
    """Strand-symmetric genomic start of the anchor boundary (or centred middle bin).

    For 0-based half-open intervals ``[start, end)`` of width ``L = end - start``,
    reversing a minus-strand window maps genomic base ``x`` onto motif-relative position
    ``(end - 1) - x``. Every anchor formula below makes that match ``x - start`` on the
    plus strand to 0 bp for both even and odd ``L`` and symmetric or asymmetric flanks.
    """
    if centered:
        eff_snap = snap if snap is not None else 1
        last = np.maximum(start, end - 1)
        if anchor == "center":
            p = np.where(minus, (start + last) // 2, (start + end) // 2)
        elif anchor == "start":
            p = np.where(minus, last, start)
        else:
            p = np.where(minus, start, last)
        cell = p - p % eff_snap  # stored bin holding the anchor base
        return cell - (bin_size - eff_snap) // 2
    if anchor == "center":
        return np.where(minus, (start + end + 1) // 2, (start + end) // 2)
    if anchor == "start":
        return np.where(minus, end, start)
    return np.where(minus, start, end)


def windows(
    regions: pd.DataFrame,
    upstream: int = 1000,
    downstream: int = 1000,
    bin_size: int = 20,
    anchor: str = "center",
    genome: pd.DataFrame | Mapping[str, int] | None = None,
    id: str | None = None,
    cols: Sequence[str] = ("chrom", "start", "end"),
    strand: StrandArg = "strand",
    snap: int | None = None,
    centered: bool | None = None,
) -> pd.DataFrame:
    """One fixed-width window per valid region, ready for ``pymisha.gextract_matrix``.

    Every row has the exact same width (``n_bins * bin_size``), with ``chrom, start, end``
    as the first three columns. On minus-strand regions, upstream and downstream flanks are
    swapped and the anchor is mirrored so that reversing the extracted columns in
    :func:`matrices` / :func:`matrix` aligns plus and minus strands 5' -> 3' to the exact
    base pair (for both even and odd region widths).

    Parameters
    ----------
    regions : pandas.DataFrame
        Regions with ``chrom``, ``start``, ``end`` (0-based, half-open) and an optional
        strand column holding ``"+"``/``"-"`` or ``1``/``-1``.
    upstream, downstream : int
        Flank lengths in bp. Both must be multiples of ``bin_size``.
    bin_size : int
        Bin width in bp (pass the same value as ``iterator=`` to
        ``pymisha.gextract_matrix``). Use ``bin_size=1`` for base-pair motif footprints.
    anchor : {"center", "start", "end", "body"}
        How each window is anchored to its region:

        - ``"center"``: region midpoint (strand-mirrored so odd and even widths align
          identically across strands).
        - ``"start"``: 5' end (TSS for genes; base 0 of a motif, so mixed-width motifs
          all share one window width and align at their 5' start).
        - ``"end"``: 3' end.
        - ``"body"``: exact fixed-width region body plus flanks (``[start - upstream,
          end + downstream)`` on ``+``, flanks swapped on ``-``). Requires all regions to
          have the same positive width divisible by ``bin_size``; produces a matrix with
          guides at both body edges (0 and width).
    genome : DataFrame or dict, optional
        Chromosome sizes, e.g. ``pymisha.gintervals_all()`` or ``{"chr1": 248956422}``.
        Windows extending before 0 or past a chromosome end are dropped from the returned
        table (so ``gextract_matrix`` never errors) and restored as all-NaN rows by
        :func:`matrices` / :func:`matrix`, keeping every original region in the matrix.
    id : str, optional
        Column holding region identifiers. Defaults to the DataFrame index. Must be unique.
    cols : tuple of str
        Names of the chrom, start and end columns.
    strand : str, 1D sequence, Series, or None
        Controls 5' -> 3' orientation: a column name (default ``"strand"``; if missing
        and left at the default, all regions are treated as ``+``), a 1D sequence/Series
        of ``"+"``/``"-"`` or ``1``/``-1`` values (e.g. a custom orientation column), or
        ``None`` to keep genomic left-to-right orientation without flipping.
    snap : int, optional
        Stored bin size of a fixed-bin dense track (reference-point anchors only). Snaps
        windows onto that grid so every bin covers whole stored bins and enables
        ``gextract_matrix``'s fast path when ``bin_size == snap``. Implies ``centered=True``
        (``upstream/bin_size + 1 + downstream/bin_size`` bins). ``bin_size`` must be an odd
        multiple of ``snap``.
    centered : bool, optional
        Include an extra middle bin centred on the anchor base (``upstream/bin_size + 1 +
        downstream/bin_size`` bins; x = 0 at the middle of that bin). Automatically True
        when ``snap`` is set. Without ``snap``, ``bin_size`` must be odd (e.g.
        ``bin_size=1`` for odd-width motifs or 1 bp summits).

    Returns
    -------
    pandas.DataFrame
        ``chrom, start, end, region, minus`` (one row per in-bounds region). Layout
        metadata lives in ``.attrs`` for :func:`matrices` and :func:`matrix`.
    """
    upstream, downstream, bin_size = _validate_flanks(upstream, downstream, bin_size)
    if anchor not in _WINDOW_ANCHORS:
        raise ValueError(f"`anchor` must be one of {_WINDOW_ANCHORS}, got {anchor!r}.")
    is_body = anchor == "body"
    centered_flag, snap_val = _resolve_centered(
        snap, centered, bin_size, in_body_mode=is_body, body_label="anchor!='body'"
    )

    chrom, start, end, minus, use_strand, region_ids, _sizes, clen = _prepare_regions(
        regions, cols, id, strand, genome
    )

    n_up, n_down = upstream // bin_size, downstream // bin_size
    if is_body:
        if len(regions) == 0:
            raise ValueError(
                "`anchor='body'` requires at least one region to determine the common body width."
            )
        widths = end - start
        w_min, w_max = int(widths.min()), int(widths.max())
        if w_min != w_max:
            raise ValueError(
                f"`anchor='body'` requires all regions to have the same width (got {w_min}..{w_max} bp). "
                "Use `anchor='start'` or `anchor='center'` for mixed-width regions, or "
                "`eh.bins(..., body_bins=...)` to scale variable-width bodies."
            )
        if w_min <= 0:
            raise ValueError("`anchor='body'` requires regions with positive width.")
        if w_min % bin_size:
            raise ValueError(
                f"Region width ({w_min}) must be a multiple of `bin_size` ({bin_size}) "
                "for `anchor='body'`."
            )
        n_body = w_min // bin_size
        n_bins = n_up + n_body + n_down
        left_flank = np.where(minus, downstream, upstream)
        right_flank = np.where(minus, upstream, downstream)
        w_start = start - left_flank
        w_end = end + right_flank
    else:
        n_body = 0
        n_bins = n_up + n_down + int(centered_flag)
        if n_bins <= 0:
            raise ValueError(
                "Window layout has 0 bins: at least one of `upstream`, `downstream`, "
                "`snap`, or `centered=True` must be set."
            )
        a = _ref_anchor(start, end, minus, anchor, bin_size, centered_flag, snap_val)
        n_left = np.where(minus, n_down, n_up)
        w_start = a - n_left * bin_size
        w_end = w_start + n_bins * bin_size

    valid = w_start >= 0
    if clen is not None:
        valid &= w_end <= clen

    region_col = (
        region_ids.to_numpy()[valid]
        if isinstance(region_ids, pd.MultiIndex)
        else region_ids[valid]
    )
    out = pd.DataFrame(
        {
            "chrom": chrom[valid],
            "start": w_start[valid],
            "end": w_end[valid],
            "region": region_col,
            "minus": minus[valid],
        }
    )
    out.attrs[_ATTR] = {
        "kind": "windows",
        "regions": _Regions(region_ids),
        "strand_oriented": bool(use_strand),
        "upstream": int(upstream),
        "downstream": int(downstream),
        "bin_size": int(bin_size),
        "body_bins": int(n_body),
        "anchor": None if is_body else anchor,
        "snap": snap_val,
        "centered": centered_flag,
        "n_bins": int(n_bins),
    }
    return out


def bins(
    regions: pd.DataFrame,
    upstream: int = 1000,
    downstream: int = 1000,
    bin_size: int = 20,
    anchor: str = "center",
    body_bins: int | None = None,
    genome: pd.DataFrame | Mapping[str, int] | None = None,
    id: str | None = None,
    cols: Sequence[str] = ("chrom", "start", "end"),
    strand: StrandArg = "strand",
    snap: int | None = None,
    centered: bool | None = None,
) -> pd.DataFrame:
    """One row per heatmap bin, ready to pass to ``pymisha.gextract`` or :func:`read_bigwig`.

    Bins are laid out 5' to 3': on minus-strand regions ``bin`` 0 is the genomic
    right end, so matrices built from this table are already strand-oriented. For
    fixed-width reference-point heatmaps or 1 bp motif footprints with
    ``pymisha.gextract_matrix``, prefer :func:`windows`.

    Parameters
    ----------
    regions : pandas.DataFrame
        Regions with ``chrom``, ``start``, ``end`` (0-based, half-open) and an optional
        strand column holding ``"+"``/``"-"`` or ``1``/``-1``.
    upstream, downstream : int
        Flank lengths in bp. Both must be multiples of ``bin_size``.
    bin_size : int
        Flank bin width in bp.
    anchor : {"center", "start", "end"}
        Reference point when ``body_bins`` is None. ``"start"`` is the 5' end, so it is
        the TSS for a table of genes on either strand.
    body_bins : int, optional
        Switch to scale-regions mode: each region body is split into this many bins of
        equal fractional width, between the two flanks. Bodies shorter than
        ``body_bins`` bp are sampled at 1 bp.
    genome : DataFrame or dict, optional
        Chromosome sizes, e.g. ``pymisha.gintervals_all()`` or ``{"chr1": 248956422}``.
        Bins past a chromosome end are dropped (pymisha refuses them) and come out as
        NaN in the matrix. Without it only bins before position 0 are dropped.
    id : str, optional
        Column holding region identifiers. Defaults to the DataFrame index. Must be unique.
    cols : tuple of str
        Names of the chrom, start and end columns.
    strand : str, 1D sequence, Series, or None
        Strand column (default ``"strand"``), a 1D strand sequence/Series, or ``None``
        to treat every region as plus.
    snap : int, optional
        Stored bin size of a fixed-bin track (reference-point mode). Heatmap bins are
        laid on that grid so each covers whole stored bins (misha does not weight
        partially covered stored bins by overlap), and the layout becomes *centred*:
        an extra middle bin holds the stored bin that contains the anchor base, on
        both strands. The matrix then has ``upstream/bin_size + 1 +
        downstream/bin_size`` columns and x = 0 is the middle of the anchor bin.
        ``bin_size`` must be an odd multiple of ``snap`` (e.g. ``snap=20`` with
        ``bin_size`` 20 or 60) so the middle bin is centred on the grid.
    centered : bool, optional
        Include an extra middle bin centred on the anchor base (reference-point mode).
        Automatically True when ``snap`` is set; without ``snap``, ``bin_size`` must be odd.

    Returns
    -------
    pandas.DataFrame
        ``chrom, start, end, region, bin``. The layout (flanks, bin size, and the full
        ``regions`` index) is kept in ``.attrs`` for :func:`matrix` and :func:`matrices`.
        Dropping rows from this table turns only those bins into ``NaN`` while keeping
        every original region in the matrix; to subset regions, filter ``regions`` before
        calling :func:`bins` or subset at plot time with ``eh.arrange(..., index=...)``.
    """
    upstream, downstream, bin_size = _validate_flanks(upstream, downstream, bin_size)
    if body_bins is None and anchor not in _ANCHORS:
        raise ValueError(f"`anchor` must be one of {_ANCHORS}, got {anchor!r}.")
    if body_bins is not None:
        if not _is_strict_int(body_bins) or int(body_bins) <= 0:
            raise ValueError("`body_bins` must be a positive integer.")
        body_bins = int(body_bins)
    centered_flag, snap_val = _resolve_centered(
        snap, centered, bin_size, in_body_mode=body_bins is not None, body_label="body_bins=None"
    )

    n_up, n_down = upstream // bin_size, downstream // bin_size
    n_body = body_bins or 0
    n_bins = n_up + n_body + n_down + int(centered_flag)
    if n_bins <= 0:
        raise ValueError(
            "Bin layout has 0 bins: at least one of `upstream`, `downstream`, "
            "`body_bins`, `snap`, or `centered=True` must be positive."
        )

    chrom, start, end, minus, use_strand, region_ids, _sizes, clen = _prepare_regions(
        regions, cols, id, strand, genome
    )

    n = len(regions)

    # Build every bin in genomic left-to-right order, then renumber minus rows 5'->3'.
    n_left = np.where(minus, n_down, n_up)
    k = np.arange(max(n_up, n_down))
    if body_bins is None:
        a = _ref_anchor(start, end, minus, anchor, bin_size, centered_flag, snap_val)
        left_edge = a - n_left * bin_size
        g = np.arange(n_bins)
        b_start = left_edge[:, None] + g[None, :] * bin_size
        b_end = b_start + bin_size
        keep = np.ones_like(b_start, dtype=bool)
    else:
        body_len = (end - start)[:, None]
        kb = np.arange(n_body)[None, :]
        wide = body_len >= n_body
        body_s = np.where(
            wide,
            start[:, None] + kb * body_len // n_body,
            start[:, None] + ((2 * kb + 1) * body_len) // (2 * n_body),
        )
        body_e = np.where(wide, start[:, None] + (kb + 1) * body_len // n_body, body_s + 1)
        left_s = (start - n_left * bin_size)[:, None] + k[None, :] * bin_size
        right_s = end[:, None] + k[None, :] * bin_size
        n_right = n_bins - n_body - n_left
        b_start = np.concatenate([left_s, body_s, right_s], axis=1)
        b_end = np.concatenate([left_s + bin_size, body_e, right_s + bin_size], axis=1)
        # The flank blocks are padded to the longer flank; mask each row's extra columns.
        keep = np.concatenate(
            [
                k[None, :] < n_left[:, None],
                np.ones((n, n_body), dtype=bool),
                k[None, :] < n_right[:, None],
            ],
            axis=1,
        )

    g_idx = np.cumsum(keep, axis=1) - 1
    o_idx = np.where(minus[:, None], n_bins - 1 - g_idx, g_idx)
    if body_bins is not None:
        empty_body = (end - start) == 0
        if np.any(empty_body):
            body_cols = np.zeros_like(keep)
            body_cols[:, k.size : k.size + n_body] = True
            keep &= ~(body_cols & empty_body[:, None])

    keep &= b_start >= 0
    if clen is not None:
        keep &= b_end <= clen[:, None]

    rows, cols_ = np.nonzero(keep)
    region_col = (
        region_ids.to_numpy()[rows]
        if isinstance(region_ids, pd.MultiIndex)
        else region_ids[rows]
    )
    out = pd.DataFrame(
        {
            "chrom": chrom[rows],
            "start": b_start[rows, cols_],
            "end": b_end[rows, cols_],
            "region": region_col,
            "bin": o_idx[rows, cols_].astype(np.int64),
        }
    )
    out.attrs[_ATTR] = {
        "kind": "bins",
        "regions": _Regions(region_ids),
        "strand_oriented": bool(use_strand),
        "upstream": int(upstream),
        "downstream": int(downstream),
        "bin_size": int(bin_size),
        "body_bins": int(n_body),
        "anchor": anchor if body_bins is None else None,
        "snap": snap_val,
        "centered": centered_flag,
        "n_bins": int(n_bins),
    }
    return out


def _region_lookup(region_ids: pd.Index, col: pd.Series) -> np.ndarray:
    """Map a ``region`` column (including MultiIndex tuple entries) to positions in ``region_ids``."""
    if isinstance(region_ids, pd.MultiIndex) and len(col):
        vals = col.to_numpy()
        if all(isinstance(v, tuple) and len(v) == region_ids.nlevels for v in vals):
            return _safe_get_indexer(region_ids, pd.MultiIndex.from_tuples(vals))
    return _safe_get_indexer(region_ids, pd.Index(col, tupleize_cols=False))


def _layout(table: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"Expected the DataFrame returned by eh.bins() or eh.windows(), got {type(table).__name__}."
        )
    layout = table.attrs.get(_ATTR)
    if not isinstance(layout, dict):
        raise ValueError(
            "`bins` has lost its layout (it lives in DataFrame.attrs, which some pandas "
            "operations such as merge, concat, or saving/reloading drop). Pass the table "
            "returned by eh.bins() or eh.windows() unchanged; to subset regions, filter "
            "`regions` before calling eh.bins()/eh.windows() or pass `index=` to eh.arrange()."
        )
    return layout


def _value_columns(values: pd.DataFrame) -> list[str]:
    return [c for c in values.columns if c not in _RESERVED]


def _as_int64_index(series: pd.Series, name: str) -> np.ndarray:
    """Whole-number index column (``bin``, ``intervalID``) as int64.

    Booleans, missing values, fractions, strings and magnitudes beyond 2**53 (where
    float64 stops being exact) raise instead of being cast silently.
    """
    s = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    if bool(s.isna().any()):
        raise ValueError(f"`{name}` must not contain missing values.")
    if pd.api.types.is_object_dtype(s.dtype):
        kind = pd.api.types.infer_dtype(s, skipna=False)
        ok = kind in ("integer", "floating", "mixed-integer-float", "empty")
    else:
        kind = str(series.dtype)
        ok = pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype)
    if not ok:
        raise ValueError(f"`{name}` must contain integer indices, got {kind}.")
    try:
        arr = s.to_numpy(dtype=np.float64)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"`{name}` values exceed the exact integer range (2**53).") from None
    with np.errstate(invalid="ignore"):
        whole = np.isfinite(arr) & (arr == np.round(arr))
    if not whole.all():
        raise ValueError(f"`{name}` must contain finite integer values, not fractions.")
    if arr.size and np.abs(arr).max() > 2.0**53:
        raise ValueError(f"`{name}` values exceed the exact integer range (2**53).")
    return arr.astype(np.int64)


def _as_bool_column(series: pd.Series, name: str) -> np.ndarray:
    """Strict boolean column (``windows['minus']``) with no missing or non-bool entries."""
    s = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    if bool(s.isna().any()):
        raise ValueError(f"`{name}` must not contain missing values.")
    if len(s) == 0:
        return np.zeros(0, dtype=bool)
    if pd.api.types.is_bool_dtype(s.dtype):
        return s.to_numpy(dtype=bool)
    if pd.api.types.is_object_dtype(s.dtype) and all(
        isinstance(v, (bool, np.bool_)) for v in s.to_numpy()
    ):
        return s.to_numpy(dtype=bool)
    raise ValueError(f"`{name}` must contain boolean values, got {series.dtype}.")


def _normalize_names(
    columns: Sequence[str] | None, colnames: str | Iterable[str] | None
) -> list[str] | None:
    if columns is not None and colnames is not None:
        raise ValueError("Pass either `colnames` or `columns`, not both.")
    raw = colnames if colnames is not None else columns
    if raw is None:
        return None
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (bytes, bytearray)):
        raise TypeError("`colnames` must be a string or iterable of strings, not bytes.")
    return [str(c) for c in raw]


def _matrices_from_windows(
    values: np.ndarray | Mapping[str, np.ndarray],
    win_df: pd.DataFrame,
    layout: dict[str, Any],
    names: list[str] | None,
    dtype: Any,
) -> dict[str, NormalizedMatrix]:
    for col in ("region", "minus"):
        if col not in win_df.columns:
            raise ValueError(f"`windows` is missing required {col!r} column.")

    region_ids: pd.Index = layout["regions"].index
    n_bins = int(layout["n_bins"])
    n_win = len(win_df)

    r = _region_lookup(region_ids, win_df["region"])
    if np.any(r < 0):
        raise ValueError("`windows` has `region` labels that are not in its layout.")
    if r.size > 1 and len(np.unique(r)) != len(r):
        raise ValueError(
            "Duplicate `region` entries in `windows`; each region may appear at most once."
        )
    minus = _as_bool_column(win_df["minus"], "windows['minus']")

    track_arrays: list[tuple[str, np.ndarray]] = []
    if isinstance(values, Mapping):
        if not values:
            raise ValueError("`values` mapping must not be empty.")
        keys = list(values.keys()) if names is None else names
        if not keys:
            raise ValueError("`colnames` must not be empty.")
        seen: set[str] = set()
        for k in keys:
            label = str(k)
            if label in seen:
                raise ValueError(f"Duplicate track name {label!r} in `colnames`.")
            seen.add(label)
            if k not in values:
                raise KeyError(f"Track {k!r} not found in `values` ({list(values.keys())}).")
            arr = np.asarray(values[k])
            if arr.ndim != 2:
                raise ValueError(
                    f"`values[{k!r}]` must be a 2D (n_windows, n_bins) array, got shape {arr.shape}."
                )
            if arr.shape != (n_win, n_bins):
                raise ValueError(
                    f"`values[{k!r}]` has shape {arr.shape}, expected ({n_win}, {n_bins}) "
                    "to match `windows` (check that `iterator=` matches `bin_size=`)."
                )
            track_arrays.append((label, arr))
    else:
        arr = np.asarray(values)
        if arr.ndim == 2:
            slices = [arr]
        elif arr.ndim == 3:
            slices = [arr[:, :, i] for i in range(arr.shape[2])]
        else:
            raise ValueError(
                "`values` must be a 2D (n_windows, n_bins) or 3D (n_windows, n_bins, n_tracks) "
                f"array, got shape {arr.shape}."
            )
        if arr.shape[0] != n_win:
            raise ValueError(
                f"`values` has {arr.shape[0]} rows, but `windows` has {n_win} rows. "
                "Pass the same `windows` table to `gextract_matrix` and `eh.matrices`."
            )
        if arr.shape[1] != n_bins:
            raise ValueError(
                f"`values` has {arr.shape[1]} bins, but `windows` implies {n_bins} "
                f"(bin_size={layout['bin_size']}). Check that `iterator=` matches `bin_size=`."
            )
        n_tracks = len(slices)
        if n_tracks == 0:
            raise ValueError("`values` has 0 tracks along axis 2.")
        if names is None:
            raise ValueError(
                "Pass `colnames=[...]` naming each track in `values` (matching the expressions "
                "passed to `gextract_matrix`), or use `eh.matrix(values, windows)` for a single "
                "2D array."
            )
        if len(names) != n_tracks:
            raise ValueError(
                f"`colnames` has {len(names)} name(s) for {n_tracks} track(s) in `values` "
                f"(shape {arr.shape})."
            )
        if len(set(names)) != len(names):
            dups = sorted({c for c in names if names.count(c) > 1})
            raise ValueError(f"`colnames` has duplicate names {dups}; each track needs one.")
        track_arrays = list(zip(names, slices, strict=True))

    mode: Mode = "scale_regions" if layout["body_bins"] else "reference_point"
    has_minus = bool(np.any(minus))
    out: dict[str, NormalizedMatrix] = {}
    for label, slc in track_arrays:
        mat = np.full((len(region_ids), n_bins), np.nan, dtype=dtype)
        if len(r):
            src = np.asarray(slc, dtype=dtype)
            if has_minus:
                mat[r[~minus]] = src[~minus]
                mat[r[minus]] = src[minus, ::-1]
            else:
                mat[r] = src
        out[label] = NormalizedMatrix(
            values=mat,
            region_index=region_ids.copy(),
            mode=mode,
            upstream=layout["upstream"],
            downstream=layout["downstream"],
            bin_size=layout["bin_size"],
            target_bins=layout["body_bins"],
            name=label,
            strand_oriented=layout["strand_oriented"],
            metadata={"anchor": layout["anchor"]},
            centered=bool(layout.get("centered", False)),
        )
    return out


def matrices(
    values: pd.DataFrame | np.ndarray | Mapping[str, np.ndarray],
    bins: pd.DataFrame,
    columns: Sequence[str] | None = None,
    dtype: Any = np.float32,
    *,
    colnames: str | Iterable[str] | None = None,
) -> dict[str, NormalizedMatrix]:
    """Turn extraction output into one :class:`NormalizedMatrix` per track.

    Supports both extraction paths:

    - **With :func:`windows`**: pass a 2D ``(n_windows, n_bins)`` or 3D
      ``(n_windows, n_bins, n_tracks)`` array from ``pymisha.gextract_matrix`` together
      with ``colnames=[...]`` (or a dict ``{name: array_2d}``). Minus-strand rows are
      reversed 5' -> 3' automatically and out-of-bounds regions are restored as NaN rows.
    - **With :func:`bins`**: pass a long per-bin DataFrame from ``pymisha.gextract`` or
      :func:`read_bigwig`. Rows are placed by ``region``/``bin``, ``intervalID``, or
      row-for-row ``start``/``end``.

    Parameters
    ----------
    values : pandas.DataFrame, numpy.ndarray, or Mapping of str to numpy.ndarray
        Long per-bin table (with :func:`bins`) or array / dict of arrays (with
        :func:`windows`).
    bins : pandas.DataFrame
        The table returned by :func:`windows` or :func:`bins` that was passed to the
        extraction.
    columns : sequence of str, optional
        For a DataFrame, value columns to pivot (default: all non-coordinate columns).
        For an array, alias of ``colnames``.
    dtype : numpy dtype
        Storage type of the matrices. ``float32`` (default) halves memory and is exact
        for integers up to 2**24 (about 16.7 million); pass ``np.float64`` for raw
        counts beyond that.
    colnames : str or iterable of str, optional
        Track names for an array from ``pymisha.gextract_matrix`` (matching pymisha's
        ``colnames=`` convention). Also accepted for DataFrames or mappings.

    Returns
    -------
    dict of str to NormalizedMatrix
        One ``(n_regions, n_bins)`` matrix per track, rows in the order of the regions
        given to :func:`windows` / :func:`bins`, oriented 5' -> 3'.
    """
    layout = _layout(bins)
    kind = layout.get("kind", "bins")
    names = _normalize_names(columns, colnames)

    if kind == "windows":
        if isinstance(values, pd.DataFrame):
            raise ValueError(
                "`values` is a DataFrame, which pairs with `eh.bins()`, not `eh.windows()`. "
                "Pass a NumPy array from `gextract_matrix` (or dict of 2D arrays) with "
                "`eh.windows()`, or build per-bin rows with `eh.bins()`."
            )
        if not isinstance(values, (np.ndarray, Mapping)) and not hasattr(values, "__array__"):
            raise TypeError(
                "`values` with `eh.windows()` must be a NumPy array or dict of 2D arrays, "
                f"got {type(values).__name__}."
            )
        return _matrices_from_windows(values, bins, layout, names, dtype)

    if not isinstance(values, pd.DataFrame):
        raise ValueError(
            f"`values` is a {type(values).__name__}, which pairs with `eh.windows()`, not "
            "`eh.bins()`. Build 1-row-per-region windows with `eh.windows(...)` for "
            "`gextract_matrix`."
        )

    region_ids: pd.Index = layout["regions"].index
    n_bins = int(layout["n_bins"])
    if {"region", "bin"} <= set(values.columns):
        r = _region_lookup(region_ids, values["region"])
        b = _as_int64_index(values["bin"], "values['bin']")
        if np.any(r < 0):
            raise ValueError("`values` has `region` labels that are not in `bins`.")
        if b.size and (b.min() < 0 or b.max() >= n_bins):
            raise ValueError(
                f"`values['bin']` must be in 0..{n_bins - 1}, "
                f"got {int(b.min())}..{int(b.max())}."
            )
    else:
        if "intervalID" in values.columns:
            raw_id = _as_int64_index(values["intervalID"], "intervalID")
            if raw_id.size and (raw_id.min() < 1 or raw_id.max() > len(bins)):
                raise ValueError(
                    "`intervalID` values do not fit `bins`. Pass the same bins table as "
                    "both `intervals` and `iterator` to gextract, and the same table here."
                )
            pos = raw_id - 1
        else:
            same = (
                len(values) == len(bins)
                and {"start", "end"} <= set(values.columns)
                and np.array_equal(values["start"].to_numpy(), bins["start"].to_numpy())
                and np.array_equal(values["end"].to_numpy(), bins["end"].to_numpy())
                and (
                    "chrom" not in values.columns
                    or np.array_equal(
                        values["chrom"].astype(str).str.removeprefix("chr").to_numpy(),
                        bins["chrom"].astype(str).str.removeprefix("chr").to_numpy(),
                    )
                )
            )
            if not same:
                raise ValueError(
                    "`values` has no `intervalID` (or `region`/`bin`) and its rows do not "
                    "match `bins` row for row. gextract sorts rows genomically, so keep its "
                    "default intervals_join, or use intervals_join='intervals'."
                )
            pos = np.arange(len(bins), dtype=np.int64)
        bins_b = _as_int64_index(bins["bin"], "bins['bin']")
        r = _region_lookup(region_ids, bins["region"].iloc[pos])
        b = bins_b[pos]
        if np.any(r < 0):
            raise ValueError("`bins` has `region` labels that are not in its layout.")
        if b.size and (b.min() < 0 or b.max() >= n_bins):
            raise ValueError(
                f"`bins['bin']` must be in 0..{n_bins - 1}, "
                f"got {int(b.min())}..{int(b.max())}."
            )

    if r.size > 1:
        flat = r.astype(np.int64) * n_bins + b
        if len(np.unique(flat)) != len(flat):
            raise ValueError(
                "Duplicate (region, bin) entries in `values` (for example duplicate "
                "`intervalID` rows when `iterator=bins` was omitted in `gextract`). "
                "Each heatmap bin may appear at most once."
            )

    cols = names if names is not None else _value_columns(values)
    if not cols:
        raise ValueError(f"No value columns found in `values` ({list(values.columns)}).")
    dup_cols = sorted({str(c) for c in values.columns[values.columns.duplicated()] if c in cols})
    if dup_cols:
        raise ValueError(f"`values` has duplicate column names {dup_cols}; each signal needs one.")
    if names is not None and len(set(cols)) != len(cols):
        dups = sorted({c for c in cols if cols.count(c) > 1})
        raise ValueError(f"`colnames` has duplicate names {dups}; each signal needs one.")
    mode: Mode = "scale_regions" if layout["body_bins"] else "reference_point"
    out: dict[str, NormalizedMatrix] = {}
    for c in cols:
        arr = np.full((len(region_ids), n_bins), np.nan, dtype=dtype)
        arr[r, b] = values[c].to_numpy(dtype=dtype)
        out[c] = NormalizedMatrix(
            values=arr,
            region_index=region_ids.copy(),
            mode=mode,
            upstream=layout["upstream"],
            downstream=layout["downstream"],
            bin_size=layout["bin_size"],
            target_bins=layout["body_bins"],
            name=str(c),
            strand_oriented=layout["strand_oriented"],
            metadata={"anchor": layout["anchor"]},
            centered=bool(layout.get("centered", False)),
        )
    return out


def matrix(
    values: pd.DataFrame | np.ndarray,
    bins: pd.DataFrame,
    value: str | None = None,
    dtype: Any = np.float32,
    *,
    name: str | None = None,
) -> NormalizedMatrix:
    """Turn a single track's extraction output into one :class:`NormalizedMatrix`.

    - **With :func:`windows`**: pass a 2D ``(n_windows, n_bins)`` array (or single-track
      3D ``(n_windows, n_bins, 1)`` array) from ``pymisha.gextract_matrix``. Pass
      ``name="atac"`` (or the third positional argument) to label the matrix.
    - **With :func:`bins`**: pass a long per-bin DataFrame; ``value`` selects the column
      and may be omitted when there is exactly one value column.
    """
    layout = _layout(bins)
    kind = layout.get("kind", "bins")

    if kind == "windows":
        if isinstance(values, Mapping):
            raise TypeError(
                "`eh.matrix` takes a single 2D array (or DataFrame); pass a mapping to "
                "`eh.matrices()`."
            )
        if isinstance(values, pd.DataFrame):
            raise ValueError(
                "`values` is a DataFrame, which pairs with `eh.bins()`, not `eh.windows()`."
            )
        if not isinstance(values, np.ndarray) and not hasattr(values, "__array__"):
            raise TypeError(
                f"`values` with `eh.windows()` must be a 2D NumPy array, got {type(values).__name__}."
            )
        if value is not None and name is not None:
            raise ValueError("Pass either `name` or `value`, not both.")
        label = name if name is not None else (value if value is not None else "")
        arr = np.asarray(values)
        if arr.ndim == 3:
            if arr.shape[2] != 1:
                raise ValueError(
                    f"`values` has {arr.shape[2]} tracks (shape {arr.shape}); use "
                    "`eh.matrices(values, windows, colnames=[...])`."
                )
            arr = arr[:, :, 0]
        elif arr.ndim != 2:
            raise ValueError(
                f"`values` must be a 2D (n_windows, n_bins) array, got shape {arr.shape}."
            )
        return _matrices_from_windows(arr, bins, layout, [label], dtype)[label]

    if not isinstance(values, pd.DataFrame):
        raise ValueError(
            f"`values` is a {type(values).__name__}, which pairs with `eh.windows()`, not "
            "`eh.bins()`. Build 1-row-per-region windows with `eh.windows(...)` for "
            "`gextract_matrix`."
        )
    if name is not None:
        raise ValueError(
            "`name=` is for array inputs with `eh.windows()`; for a DataFrame pass `value=<column>`."
        )
    if value is None:
        cols = _value_columns(values)
        if len(cols) != 1:
            raise ValueError(f"`values` has value columns {cols}; pass value=<column>.")
        value = cols[0]
    if value not in values.columns:
        raise KeyError(f"`values` has no column {value!r} (columns: {list(values.columns)}).")
    return matrices(values, bins, columns=[value], dtype=dtype)[value]
