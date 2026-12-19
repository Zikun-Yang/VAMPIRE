from __future__ import annotations
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal
import numpy as np
import polars as pl

if TYPE_CHECKING:
    import anndata as ad
    import plotly.graph_objects as go

import logging
logger = logging.getLogger(__name__)

from . import _sizing
from ._setting import _save_figure
from ._setting import _get_categorical_colormap
from ..pp._markdup import markdup


def _resolve_colormap_for_annotation(
    ann_name: str,
    all_labels: list[str],
    colormap: (
        dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None
    ) = None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve the colormap for a single annotation dimension.

    If ``colormap`` is a nested dict containing ``ann_name``, use the
    dimension-specific value. Otherwise apply the top-level colormap.
    """
    if isinstance(colormap, dict) and ann_name in colormap:
        return _get_categorical_colormap(all_labels, colormap[ann_name])
    return _get_categorical_colormap(all_labels, colormap)


def _extract_original_name(label: str) -> str:
    """Parse the original sample name from a deduplicated row label."""
    if " ... (n=" in label:
        return label.split(" ... (n=")[0]
    return label


def _is_stacked(annotation_dict: dict[str, list[list[str]]] | None) -> bool:
    """Return True if any annotation dimension contains multi-label lists."""
    if not annotation_dict:
        return False
    return any(
        any(len(labels) > 1 for labels in values)
        for values in annotation_dict.values()
    )


def heatmap_from_matrix(
    matrix: "np.ndarray",
    *,
    is_distance: bool = False,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    standard_scale: Literal["obs", "var", "zscore_obs", "zscore_var"] | None = None,
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    row_cluster_method: str = "average",
    col_cluster_method: str = "average",
    row_cluster_metric: str = "euclidean",
    col_cluster_metric: str = "euclidean",
    colormap: str | list[str] | None = None,
    colorbar_title: str = "Value",
    showticklabels: bool = True,
    vmax: float | None = None,
    vmin: float | None = None,
    hover_template: str = "Row: %{y}<br>Col: %{x}<br>Value: %{hovertext}<extra></extra>",
    row_annotation: dict[str, list[list[str]]] | None = None,
    row_annotation_colormap: (
        dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None
    ) = None,
    col_annotation: dict[str, list[list[str]]] | None = None,
    col_annotation_colormap: (
        dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None
    ) = None,
    figsize: tuple[int | None, int | None] = (None, None),
    save: str | bool | None = None,
    **kwargs,
) -> "go.Figure":
    """
    Plot a clustered heatmap from an arbitrary numeric matrix.

    This is the generic engine underlying all domain-specific heatmap
    functions.  It accepts a raw 2-D numpy array, optionally clusters
    rows and/or columns, and returns an interactive Plotly figure with
    dendrograms.

    Parameters
    ----------
    matrix : np.ndarray
        2-D array of shape (n_rows, n_cols).
    is_distance : bool, default=False
        Whether the matrix is already a distance matrix.
    row_labels : list[str] | None, optional
        Labels for rows.  If ``None``, integer indices are used.
    col_labels : list[str] | None, optional
        Labels for columns.  If ``None``, integer indices are used.
    standard_scale : {"obs", "var", "zscore_obs", "zscore_var"}, optional
        Standard scaling mode:

        - ``"obs"`` — min-max scale each row to [0, 1]
        - ``"var"`` — min-max scale each column to [0, 1]
        - ``"zscore_obs"`` — z-score standardize each row
        - ``"zscore_var"`` — z-score standardize each column

    cluster_rows : bool, default=True
        Whether to hierarchically cluster rows.
    cluster_cols : bool, default=True
        Whether to hierarchically cluster columns.
    row_cluster_method : str, default="average"
        Linkage method for row clustering.
    col_cluster_method : str, default="average"
        Linkage method for column clustering.
    row_cluster_metric : str, default="euclidean"
        Distance metric for row clustering.
    col_cluster_metric : str, default="euclidean"
        Distance metric for column clustering.
    colormap : str or list, optional
        Plotly colormap.
    colorbar_title : str, default="Value"
        Title shown next to the color bar.
    showticklabels : bool, default=True
        Whether to display row and column tick labels.
    vmax : float, optional
        Upper bound for clipping the heatmap color scale.
        Values above ``vmax`` are clipped for visualization only;
        the original values are still shown on hover.
    vmin : float, optional
        Lower bound for clipping the heatmap color scale.
        Values below ``vmin`` are clipped for visualization only.
    hover_template : str, optional
        Plotly hover template for the heatmap trace.
        Use ``%{hovertext}`` to reference the un-clipped original value.
    row_annotation : dict[str, list[list[str]]] | None, optional
        Categorical annotation(s) for each row. Keys are dimension
        names (e.g. ``"haplotype"``) and values are lists of length
        ``n_rows``. Each inner list contains the labels for that row;
        multiple labels per row are rendered as a stacked proportion
        bar. Displayed as coloured sidebars between the row dendrogram
        and the heatmap.
    row_annotation_colormap : dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None, optional
        Color specification for row annotations. If a non-nested
        value is given, it applies to all dimensions. If a nested
        dict is given, keys must match dimension names and values
        are used for that dimension only. Missing dimensions fall
        back to auto-generated Glasbey colors. If ``None``, colours
        are auto-generated from the Glasbey palette. If a string is
        provided, it may be a built-in preset (``"rainbow"``, ``"glasbey"``,
        ``"dna"``) or any Plotly qualitative/sequential/diverging palette name.
    col_annotation : dict[str, list[list[str]]] | None, optional
        Categorical annotation(s) for each column. Keys are dimension
        names and values are lists of length ``n_cols``. Each inner
        list contains the labels for that column; multiple labels per
        column are rendered as a stacked proportion bar. Each dimension
        is rendered as a separate coloured bar stacked between the
        column dendrogram and the heatmap.
    col_annotation_colormap : dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None, optional
        Color specification for column annotations. Same semantics as
        ``row_annotation_colormap``: non-nested values apply to all
        dimensions; nested dict keys must match dimension names.
    figsize : tuple[int | None, int | None], default=(None, None)
        Figure size in pixels. ``(None, None)`` triggers auto-computation
        from the matrix dimensions so that heatmap cells are square and
        labels are not clipped.
    save : str | bool | None, default=None
        If ``True`` or a ``str``, save the figure. A string ending with
        {``'.pdf'``, ``'.png'``, ``'.svg'``, ``'.html'``} is used as the
        output path; any other string is prepended as a filename prefix
        to the default stem (saving as ``.pdf``).
    **kwargs
        Additional keyword arguments passed to
        ``fig.update_layout()``.

    Returns
    -------
    go.Figure
        A Plotly figure containing the clustered heatmap with
        dendrograms and optional annotation blocks.
    """
    import plotly.graph_objects as go
    from scipy.cluster.hierarchy import linkage, dendrogram

    X = np.asarray(matrix, dtype=float)
    if X.ndim != 2:
        raise ValueError("matrix must be 2-D")
    n_rows, n_cols = X.shape

    if n_rows == 0 or n_cols == 0:
        return go.Figure()

    has_row_labels = row_labels is not None
    has_col_labels = col_labels is not None
    if row_labels is None:
        row_labels = [str(i) for i in range(n_rows)]
    if col_labels is None:
        col_labels = [str(i) for i in range(n_cols)]

    if len(row_labels) != n_rows:
        raise ValueError("row_labels length must match matrix row count")
    if len(col_labels) != n_cols:
        raise ValueError("col_labels length must match matrix column count")
    if row_annotation is not None:
        for ann_name, ann_values in row_annotation.items():
            if len(ann_values) != n_rows:
                raise ValueError(
                    f"row_annotation['{ann_name}'] length ({len(ann_values)}) must match matrix row count ({n_rows})"
                )
            for i, v in enumerate(ann_values):
                if not isinstance(v, list):
                    raise TypeError(
                        f"row_annotation['{ann_name}'][{i}] must be a list, got {type(v)}"
                    )
    if col_annotation is not None:
        for ann_name, ann_values in col_annotation.items():
            if len(ann_values) != n_cols:
                raise ValueError(
                    f"col_annotation['{ann_name}'] length ({len(ann_values)}) must match matrix column count ({n_cols})"
                )
            for i, v in enumerate(ann_values):
                if not isinstance(v, list):
                    raise TypeError(
                        f"col_annotation['{ann_name}'][{i}] must be a list, got {type(v)}"
                    )

    # Standard scale
    if standard_scale == "obs":
        xmin = X.min(axis=1, keepdims=True)
        xmax = X.max(axis=1, keepdims=True)
        X = (X - xmin) / (xmax - xmin + 1e-12)
    elif standard_scale == "var":
        xmin = X.min(axis=0, keepdims=True)
        xmax = X.max(axis=0, keepdims=True)
        X = (X - xmin) / (xmax - xmin + 1e-12)
    elif standard_scale == "zscore_obs":
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, ddof=0, keepdims=True)
        X = (X - mean) / (std + 1e-12)
    elif standard_scale == "zscore_var":
        mean = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, ddof=0, keepdims=True)
        X = (X - mean) / (std + 1e-12)

    # Clustering
    row_order = list(range(n_rows))
    col_order = list(range(n_cols))
    row_dendro_data = None
    col_dendro_data = None

    # Detect distance matrix: square, symmetric, hollow, non-negative
    if is_distance and (cluster_rows or cluster_cols) and n_rows > 1:
        from scipy.spatial.distance import squareform
        row_linkage = linkage(
            squareform(X, checks=False),
            method=row_cluster_method,
        )
        if cluster_rows:
            row_dendro_data = dendrogram(
                row_linkage, no_plot=True, color_threshold=0,
                above_threshold_color="#000000",
            )
        if cluster_cols:
            # For a distance matrix row/col represent the same samples,
            # so col linkage is identical to row linkage.
            col_dendro_data = dendrogram(
                row_linkage, no_plot=True, color_threshold=0,
                above_threshold_color="#000000",
            )
    else:
        if cluster_rows and n_rows > 1:
            row_linkage = linkage(X, method=row_cluster_method, metric=row_cluster_metric)
            row_dendro_data = dendrogram(
                row_linkage, no_plot=True, color_threshold=0,
                above_threshold_color="#000000",
            )

        if cluster_cols and n_cols > 1:
            col_linkage = linkage(X.T, method=col_cluster_method, metric=col_cluster_metric)
            col_dendro_data = dendrogram(
                col_linkage, no_plot=True, color_threshold=0,
                above_threshold_color="#000000",
            )

    # Get leaf order
    if row_dendro_data is not None:
        row_order = row_dendro_data["leaves"]
    if col_dendro_data is not None:
        col_order = col_dendro_data["leaves"]

    # Reorder matrix and labels
    X_reordered = X[np.ix_(row_order, col_order)]
    row_labels_reordered = [str(row_labels[i]) for i in row_order]
    col_labels_reordered = [str(col_labels[i]) for i in col_order]

    row_annotations_reordered: dict[str, list[list[str]]] = {}
    if row_annotation is not None:
        row_annotations_reordered = {
            name: [values[i] for i in row_order]
            for name, values in row_annotation.items()
        }
    col_annotations_reordered: dict[str, list[list[str]]] = {}
    if col_annotation is not None:
        col_annotations_reordered = {
            name: [values[i] for i in col_order]
            for name, values in col_annotation.items()
        }

    n_col_annots = len(col_annotations_reordered)

    # Clip for visualization, but keep original values for hover
    X_display = np.clip(X_reordered, a_min=vmin, a_max=vmax)

    # Create figure manually (no subplots) so dendrogram and heatmap can share
    # axes and zoom / pan together.
    fig = go.Figure()

    # Pre-compute max distances for dendrogram axis ranges
    row_max_dist = 1.0
    if row_dendro_data is not None and row_dendro_data["dcoord"]:
        row_max_dist = max(max(d) for d in row_dendro_data["dcoord"])
    col_max_dist = 1.0
    if col_dendro_data is not None and col_dendro_data["dcoord"]:
        col_max_dist = max(max(d) for d in col_dendro_data["dcoord"])

    # Add column dendrogram (top) — shares x-axis with heatmap
    if col_dendro_data is not None:
        for x_pos, y_dist in zip(col_dendro_data["icoord"], col_dendro_data["dcoord"]):
            x_norm = [(xi - 5) / 10 for xi in x_pos]
            fig.add_trace(go.Scatter(
                x=x_norm, y=y_dist,
                mode="lines",
                line=dict(color="black", width=1.2),
                showlegend=False,
                hoverinfo="skip",
                xaxis="x",
                yaxis="y2",
            ))

    # Add row dendrogram (left) — shares y-axis with heatmap
    if row_dendro_data is not None:
        for x_dist, y_pos in zip(row_dendro_data["dcoord"], row_dendro_data["icoord"]):
            y_norm = [(yi - 5) / 10 for yi in y_pos]
            fig.add_trace(go.Scatter(
                x=[row_max_dist - xi for xi in x_dist],  # flip: leaves on the right
                y=y_norm,
                mode="lines",
                line=dict(color="black", width=1.2),
                showlegend=False,
                hoverinfo="skip",
                xaxis="x2",
                yaxis="y",
            ))

    # Add heatmap — shares x-axis with column dendrogram, y-axis with row dendrogram
    _is_zscore_diverging = (
        standard_scale is not None
        and "zscore" in standard_scale
        and float(X_display.min()) < 0.0
        and float(X_display.max()) > 0.0
    )
    _DEFAULT_COLORMAP = [
        [0.0, "rgb(33, 102, 172)"],
        [0.5, "rgb(255, 255, 255)"],
        [1.0, "rgb(178, 34, 34)"],
    ] if _is_zscore_diverging else [
        [0.0, "rgb(255, 255, 255)"],
        [1.0, "rgb(178, 34, 34)"],
    ]
    _colormap = colormap if colormap is not None else _DEFAULT_COLORMAP
    _hm_extra: dict[str, Any] = {}
    if _is_zscore_diverging and colormap is None:
        _hm_extra["zmid"] = 0
    fig.add_trace(go.Heatmap(
        z=X_display.tolist(),
        hovertext=[[f"{v:.4g}" for v in row] for row in X_reordered],
        x=list(range(n_cols)),
        y=list(range(n_rows)),
        colorscale=_colormap,
        showscale=True,
        colorbar=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            thickness=15,
            len=0.4,
            title=dict(text=colorbar_title, side="bottom"),
        ),
        hovertemplate=hover_template,
        xaxis="x",
        yaxis="y",
        **_hm_extra,
    ))

    # Add black border around the heatmap matrix
    fig.add_shape(
        type="rect",
        x0=0,
        x1=1,
        y0=0,
        y1=1,
        xref="x domain",
        yref="y domain",
        line=dict(
            color="black",
            width=_sizing.get_active_line_width(),
        ),
        fillcolor="rgba(0,0,0,0)",
        layer="above",
    )

    # Annotation blocks
    all_row_palettes: dict[str, dict[str, str]] = {}
    n_row_annots = len(row_annotations_reordered)
    if row_annotations_reordered:
        for idx, (ann_name, ann_values) in enumerate(row_annotations_reordered.items()):
            xaxis_name = f"x{3 + idx}" if n_row_annots > 1 else "x3"
            all_labels = sorted(set(label for labels in ann_values for label in labels))
            label_order = {l: i for i, l in enumerate(all_labels)}
            _, palette = _resolve_colormap_for_annotation(
                ann_name, all_labels, row_annotation_colormap
            )
            all_row_palettes[ann_name] = palette

            # stacked horizontal bars: one trace per unique label
            for label in all_labels:
                widths: list[float] = []
                bases: list[float] = []
                y_positions: list[int] = []
                hover_texts: list[str] = []
                for row_idx, labels in enumerate(ann_values):
                    if not labels:
                        continue
                    cnt = Counter(labels)
                    total = len(labels)
                    base = sum(
                        cnt.get(all_labels[i], 0) / total
                        for i in range(label_order[label])
                    )
                    w = cnt.get(label, 0) / total
                    if w > 0:
                        widths.append(w)
                        bases.append(base)
                        y_positions.append(row_idx)
                        hover_texts.append(
                            f"{ann_name}: {label}<br>count: {int(w * total)}/{total}"
                        )
                if widths:
                    fig.add_trace(go.Bar(
                        x=widths,
                        y=y_positions,
                        base=bases,
                        marker=dict(color=palette[label]),
                        orientation="h",
                        width=1,
                        showlegend=False,
                        hoverinfo="text",
                        hovertext=hover_texts,
                        xaxis=xaxis_name,
                        yaxis="y",
                    ))

    all_col_palettes: dict[str, dict[str, str]] = {}
    if col_annotations_reordered:
        for idx, (ann_name, ann_values) in enumerate(col_annotations_reordered.items()):
            yaxis_name = f"y{3 + idx}" if n_col_annots > 1 else "y3"
            all_labels = sorted(set(label for labels in ann_values for label in labels))
            label_order = {l: i for i, l in enumerate(all_labels)}
            _, palette = _resolve_colormap_for_annotation(
                ann_name, all_labels, col_annotation_colormap
            )
            all_col_palettes[ann_name] = palette

            # stacked vertical bars: one trace per unique label
            for label in all_labels:
                heights: list[float] = []
                bases: list[float] = []
                x_positions: list[int] = []
                hover_texts: list[str] = []
                for col_idx, labels in enumerate(ann_values):
                    if not labels:
                        continue
                    cnt = Counter(labels)
                    total = len(labels)
                    base = sum(
                        cnt.get(all_labels[i], 0) / total
                        for i in range(label_order[label])
                    )
                    h = cnt.get(label, 0) / total
                    if h > 0:
                        heights.append(h)
                        bases.append(base)
                        x_positions.append(col_idx)
                        hover_texts.append(
                            f"{ann_name}: {label}<br>count: {int(h * total)}/{total}"
                        )
                if heights:
                    fig.add_trace(go.Bar(
                        x=x_positions,
                        y=heights,
                        base=bases,
                        marker=dict(color=palette[label]),
                        orientation="v",
                        width=1,
                        showlegend=False,
                        hoverinfo="text",
                        hovertext=hover_texts,
                        xaxis="x",
                        yaxis=yaxis_name,
                    ))

    # Resolve figsize with auto-sizing
    if figsize is None:
        figsize = (None, None)
    font_size = kwargs.get("font", {}).get("size")
    if font_size is None:
        font_size = _sizing.get_active_font_size()

    max_row_label_len = max(len(l) for l in row_labels) if row_labels else 0
    max_col_label_len = max(len(l) for l in col_labels) if col_labels else 0

    # Dynamic margins so long labels and stacked legends are not clipped.
    char_width = font_size * 0.7
    _l_margin = 80
    _t_margin = 100
    right_label_len = max(
        max_row_label_len if (showticklabels and has_row_labels) else 0,
        max((len(str(k)) for k in col_annotations_reordered), default=0),
    )
    _r_margin = max(120, int(right_label_len * char_width + 30))
    _col_label_px = (
        int(max_col_label_len * char_width + 15)
        if (showticklabels and has_col_labels)
        else 0
    )
    _cb_offset_px = max(50, _col_label_px)
    _row_ann_label_px = (
        int(max((len(str(k)) for k in row_annotations_reordered), default=0) * char_width + 30)
        if row_annotations_reordered
        else 0
    )

    # First resolve width so we know available horizontal space for legend wrapping
    _width, _ = _sizing.resolve_figsize(
        figsize[0],
        figsize[1],
        calc_width=lambda: _sizing.heatmap_width(
            n_cols, font_size, cluster_rows=cluster_rows,
            n_row_annotations=n_row_annots,
            l_margin=_l_margin, r_margin=_r_margin
        ),
        calc_height=lambda: 100,
    )

    # Estimate stacked bottom legend height so bottom margin never clips legends
    def _estimate_legend_layout(names, title, avail_width, font_size):
        """
        Estimate the number of wrapped legend rows and the total legend height in pixels.
        """
        if not names:
            return 0, 0

        _marker_px = 42   # Plotly legend swatch + internal padding
        _gap_px = 16      # entry spacing distance
        _char_px = font_size * 0.72

        entry_widths = [len(str(n)) * _char_px + _marker_px + _gap_px for n in names]

        lines = 0
        current_width = 0.0
        for w in entry_widths:
            if current_width + w > avail_width and current_width > 0:
                lines += 1
                current_width = w
            else:
                current_width += w

        if current_width > 0:
            lines += 1

        _title_h = font_size * 1.45 + 10 if title else 0
        _line_h = font_size * 1.55 + 8
        total_h = _title_h + lines * _line_h + 10  # bottom padding

        return lines, int(round(total_h))

    _avail_width = max(_width - 60, 100)
    _legend_gap = 30
    # Start stacked legends below both the colorbar AND any vertical row-annotation
    # dimension labels so neither overlaps the legends.
    _legend_start_px = max(_cb_offset_px + 100, _row_ann_label_px + 25)
    _est_legend_bottom_px = max(_cb_offset_px + 80, _row_ann_label_px + 10)
    _est_y_px = _legend_start_px
    _est_idx = 0
    for ann_name, palette in list(all_row_palettes.items()) + list(all_col_palettes.items()):
        _lid = f"legend{_est_idx + 1}" if _est_idx > 0 else "legend"
        _est_idx += 1
        _override = kwargs.get(_lid)
        if isinstance(_override, dict) and _override.get("visible") is False:
            continue
        _, _lh = _estimate_legend_layout(list(palette.keys()), ann_name, _avail_width, font_size)
        _est_legend_bottom_px = _est_y_px + _lh + 20
        _est_y_px += _lh + _legend_gap

    _b_margin = max(120, _row_ann_label_px, _est_legend_bottom_px)
    _, _height = _sizing.resolve_figsize(
        figsize[0],
        figsize[1],
        calc_width=lambda: _width,
        calc_height=lambda: _sizing.heatmap_height(
            n_rows, font_size, cluster_cols=cluster_cols, n_col_annotations=n_col_annots,
            t_margin=_t_margin, b_margin=_b_margin
        ),
    )

    # Natural chrome sizes (pixels)
    dendro_px = float(_sizing.HEATMAP_DENDROGRAM_PX)
    annot_px = float(_sizing.HEATMAP_ANNOTATION_PX)
    annot_gap_px = 2.0
    row_stacked = _is_stacked(row_annotations_reordered)
    col_stacked = _is_stacked(col_annotations_reordered)
    x_annot_px_per = annot_px * (3.0 if row_stacked else 1.0)
    y_annot_px_per = annot_px * (3.0 if col_stacked else 1.0)
    x_chrome_px = (
        (dendro_px if cluster_rows else 0.0)
        + x_annot_px_per * n_row_annots
        + annot_gap_px * (max(0, n_row_annots - 1) + (2 if n_row_annots > 0 else 0))
    )
    y_chrome_px = (
        (dendro_px if cluster_cols else 0.0)
        + y_annot_px_per * n_col_annots
        + annot_gap_px * (max(0, n_col_annots - 1) + (2 if n_col_annots > 0 else 0))
    )

    # Lossless proportional downscaling when explicit figsize is tighter than
    # natural margins + dendrogram/annotation chrome so domains stay strictly
    # inside [0, 1] and the heatmap core always retains clear visual space.
    sx = 1.0
    if figsize[0] is not None:
        min_core_w = max(80.0, _width * 0.35)
        needed_w = _l_margin + _r_margin + x_chrome_px + min_core_w
        if _width < needed_w and needed_w > 0:
            sx = max(0.15, _width / needed_w)
            _l_margin = max(12, int(round(_l_margin * sx)))
            _r_margin = max(20, int(round(_r_margin * sx)))

    sy = 1.0
    if figsize[1] is not None:
        min_core_h = max(80.0, _height * 0.35)
        needed_h = _t_margin + _b_margin + y_chrome_px + min_core_h
        if _height < needed_h and needed_h > 0:
            sy = max(0.15, _height / needed_h)
            _t_margin = max(15, int(round(_t_margin * sy)))
            _b_margin = min(
                max(40, int(round(_b_margin * sy))),
                int(_height * 0.58),
            )

    scale_factor = min(sx, sy)
    eff_font_size = max(7, int(round(font_size * scale_factor))) if scale_factor < 1.0 else font_size
    font_scale = eff_font_size / max(font_size, 1)

    # Recompute bottom offsets using actual rendered eff_font_size so colorbar
    # and legends never collide with vertical column ticks or row-annotation names.
    if scale_factor < 1.0:
        eff_char_w = eff_font_size * 0.72
        _col_label_px = (
            int(max_col_label_len * eff_char_w + 14)
            if (showticklabels and has_col_labels)
            else 0
        )
        _cb_offset_px = max(int(round(36 * font_scale)), _col_label_px)
        _row_ann_label_px = (
            int(max((len(str(k)) for k in row_annotations_reordered), default=0) * eff_char_w + 18)
            if row_annotations_reordered
            else 0
        )
        _cb_block_h = int(round(62 * font_scale + 18))
        _legend_start_px = max(_cb_offset_px + _cb_block_h, _row_ann_label_px + 14)
        _legend_gap = max(8, int(round(16 * font_scale)))
        # Ensure bottom margin leaves room for column labels + colorbar without
        # ever starving plot_height below ~35% of the explicit canvas height.
        _min_b_for_cb = min(int(_height * 0.55), _cb_offset_px + _cb_block_h)
        _b_margin = min(max(_b_margin, _min_b_for_cb), int(_height * 0.58))
    figsize = (_width, _height)

    # Domain layout
    plot_w = max(figsize[0] - _l_margin - _r_margin, 1)
    plot_h = max(figsize[1] - _t_margin - _b_margin, 1)

    gap_per_x = (annot_gap_px * sx) / plot_w
    gap_per_y = (annot_gap_px * sy) / plot_h
    annot_w_per = (x_annot_px_per * sx) / plot_w
    annot_h_per = (y_annot_px_per * sy) / plot_h

    x_dendro_w = (dendro_px * sx) / plot_w if cluster_rows else 0.0
    x_annot_gap = gap_per_x if n_row_annots > 0 else 0.0
    x_annot_w_total = annot_w_per * n_row_annots + gap_per_x * max(0, n_row_annots - 1)
    x_heatmap_left = x_dendro_w + x_annot_w_total + 2 * x_annot_gap
    if x_heatmap_left > 0.60:
        shrink_x = 0.60 / x_heatmap_left
        x_dendro_w *= shrink_x
        annot_w_per *= shrink_x
        gap_per_x *= shrink_x
        x_annot_gap *= shrink_x
        x_annot_w_total *= shrink_x
        x_heatmap_left = x_dendro_w + x_annot_w_total + 2 * x_annot_gap

    y_dendro_h = (dendro_px * sy) / plot_h if cluster_cols else 0.0
    y_annot_gap = gap_per_y if n_col_annots > 0 else 0.0
    y_annot_h_total = annot_h_per * n_col_annots + gap_per_y * max(0, n_col_annots - 1)
    y_chrome_frac = y_dendro_h + y_annot_h_total + 2 * y_annot_gap
    if y_chrome_frac > 0.60:
        shrink_y = 0.60 / y_chrome_frac
        y_dendro_h *= shrink_y
        annot_h_per *= shrink_y
        gap_per_y *= shrink_y
        y_annot_gap *= shrink_y
        y_annot_h_total *= shrink_y
        y_chrome_frac = y_dendro_h + y_annot_h_total + 2 * y_annot_gap
    y_heatmap_top = 1.0 - y_chrome_frac

    # Register x-axis for each row annotation dimension
    if n_row_annots > 0:
        for idx, ann_name in enumerate(row_annotations_reordered.keys()):
            xaxis_name = f"x{3 + idx}" if n_row_annots > 1 else "x3"
            # trace references axis as "x3", but layout property name is "xaxis3"
            layout_xaxis_name = "xaxis" + xaxis_name[1:]
            domain_start = x_dendro_w + x_annot_gap + idx * (annot_w_per + gap_per_x)
            domain_end = domain_start + annot_w_per
            fig.update_layout(**{
                layout_xaxis_name: dict(
                    domain=[domain_start, domain_end],
                    range=[0, 1],
                    showticklabels=False,
                    showline=False,
                    automargin=False,
                    mirror=False,
                    showgrid=False,
                    zeroline=False,
                    ticks="",
                )
            })
            # 100% label (above annotation column) only when stacked
            if _is_stacked(row_annotations_reordered):
                fig.add_annotation(
                    xref="paper",
                    yref="paper",
                    x=(domain_start + domain_end) / 2,
                    y=y_heatmap_top + gap_per_y,
                    text="100%",
                    showarrow=False,
                    xanchor="center",
                    yanchor="bottom",
                    font=dict(size=eff_font_size),
                )

            # Dimension name label (vertical, below annotation column)
            fig.add_annotation(
                xref=xaxis_name,
                yref="paper",
                x=0.5,
                y=-3.0 / plot_h,
                text=ann_name,
                showarrow=False,
                textangle=-90,
                xanchor="center",
                yanchor="top",
                font=dict(size=eff_font_size),
            )

    # Register y-axis for each column annotation dimension
    if n_col_annots > 0:
        for idx, ann_name in enumerate(col_annotations_reordered.keys()):
            yaxis_name = f"y{3 + idx}" if n_col_annots > 1 else "y3"
            layout_yaxis_name = "yaxis" + yaxis_name[1:]
            domain_start = y_heatmap_top + y_annot_gap + idx * (annot_h_per + gap_per_y)
            domain_end = domain_start + annot_h_per
            fig.update_layout(**{
                layout_yaxis_name: dict(
                    domain=[domain_start, domain_end],
                    range=[0, 1],
                    showticklabels=False,
                    showline=False,
                    automargin=False,
                    mirror=False,
                    showgrid=False,
                    zeroline=False,
                    ticks="",
                )
            })
            # 100% label (vertical, to the right of annotation row) only when stacked
            if _is_stacked(col_annotations_reordered):
                fig.add_annotation(
                    xref="paper",
                    yref="paper",
                    x=1.0 + gap_per_x,
                    y=(domain_start + domain_end) / 2,
                    text="100%",
                    showarrow=False,
                    textangle=-90,
                    xanchor="left",
                    yanchor="middle",
                    font=dict(size=eff_font_size),
                )

            # Dimension name label (horizontal, to the right of annotation row)
            fig.add_annotation(
                xref="paper",
                yref=yaxis_name,
                x=1.0 + 3.0 / plot_w,
                y=0.5,
                text=ann_name,
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                font=dict(size=eff_font_size),
            )

    # Add legend entries — one legend per annotation dimension
    legend_infos = []  # list of (legend_id, title, names)
    legend_idx = 0
    for ann_name, palette in all_row_palettes.items():
        legend_id = f"legend{legend_idx + 1}" if legend_idx > 0 else "legend"
        for cat, color in palette.items():
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode="markers",
                marker=dict(size=12, color=color, symbol="square"),
                showlegend=True,
                name=cat,
                legend=legend_id,
            ))
        legend_infos.append((legend_id, ann_name, list(palette.keys())))
        legend_idx += 1
    for ann_name, palette in all_col_palettes.items():
        legend_id = f"legend{legend_idx + 1}" if legend_idx > 0 else "legend"
        for cat, color in palette.items():
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode="markers",
                marker=dict(size=12, color=color, symbol="square"),
                showlegend=True,
                name=cat,
                legend=legend_id,
            ))
        legend_infos.append((legend_id, ann_name, list(palette.keys())))
        legend_idx += 1

    # ---- Legend layout placement ----
    plot_height = max(_height - _t_margin - _b_margin, 1)

    # Center colorbar horizontally directly under the heatmap core so it never
    # collides with row-annotation dimension labels on the left.
    heatmap_center_x = (x_heatmap_left + 1.0) / 2.0
    heatmap_domain_w = max(1.0 - x_heatmap_left, 0.1)
    cb_len = min(0.4, max(0.15, heatmap_domain_w * 0.85))
    cb_y = max(-1.95, -_cb_offset_px / plot_height)
    cb_thickness = max(8, int(round(15 * scale_factor)))
    fig.update_traces(
        selector=dict(type="heatmap"),
        colorbar=dict(
            x=heatmap_center_x,
            xanchor="center",
            y=cb_y,
            yanchor="top",
            len=cb_len,
            thickness=cb_thickness,
        ),
    )

    # Build per-dimension legend layout params, stacked vertically below both
    # the colorbar and any vertical row-annotation labels. Never crush legends
    # below their actual rendered height; if a tight explicit figsize cannot
    # fit all legends inside Plotly's valid paper y floor (-1.95), hide only
    # the overflowing legends cleanly instead of overlapping them.
    legend_layouts = {}
    legend_marker_size = max(6, int(round(12 * font_scale)))
    if scale_factor < 1.0:
        fig.update_traces(
            selector=dict(type="scatter", mode="markers"),
            marker=dict(size=legend_marker_size),
        )
    est_heights = [
        _estimate_legend_layout(names, title, _avail_width, eff_font_size)[1]
        for _, title, names in legend_infos
    ]

    current_y_offset_px = float(_legend_start_px)
    hidden_legends: list[str] = []
    for (legend_id, title, _), h in zip(legend_infos, est_heights):
        override = kwargs.get(legend_id)
        if isinstance(override, dict) and override.get("visible") is False:
            legend_layouts[legend_id] = dict(visible=False)
            continue
        y_pos = -current_y_offset_px / plot_height
        # Check whether this legend fits within the bottom margin and Plotly's [-1.95, 1.0] y bounds
        fits_canvas = (
            scale_factor >= 1.0
            or (y_pos >= -1.95 and (current_y_offset_px + h * 0.5) <= _b_margin + 10)
        )
        if not fits_canvas:
            hidden_legends.append(title)
            legend_layouts[legend_id] = dict(visible=False)
            continue
        legend_layouts[legend_id] = dict(
            orientation="h",
            yanchor="top",
            y=max(-1.95, y_pos),
            x=0.5,
            xanchor="center",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=eff_font_size),
            title=dict(text=title, side="top", font=dict(size=eff_font_size)),
        )
        current_y_offset_px += h + _legend_gap
    if hidden_legends:
        logger.warning(
            "Explicit figsize=(%d, %d) is too compact to display all annotation legends; "
            "hiding overflowing legend(s): %s. Increase figsize height or use figsize=None.",
            figsize[0],
            figsize[1],
            ", ".join(hidden_legends),
        )
    layout_font_override = dict(font=dict(size=eff_font_size)) if scale_factor < 1.0 else {}
    # Always populate ticktext when labels exist (or from symmetric row_labels in distance
    # heatmaps) so Plotly hover %{x}/%{y} renders sample/motif names even when tick labels
    # are visually hidden via showticklabels=False.
    hover_col_ticktext = (
        col_labels_reordered
        if has_col_labels
        else (
            [row_labels[i] for i in col_order]
            if (is_distance and has_row_labels and n_rows == n_cols)
            else []
        )
    )
    fig.update_layout(
        xaxis=dict( # heatmap
            domain=[x_heatmap_left, 1],
            range=[-0.5, n_cols - 0.5],
            tickvals=list(range(n_cols)),
            ticktext=hover_col_ticktext,
            tickangle=90,
            showticklabels=showticklabels and has_col_labels,
            showline=False,
            automargin=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="outside" if (showticklabels and has_col_labels) else "",
        ),
        xaxis2=dict( # row dendrogram
            domain=[0, x_dendro_w],
            range=[0, row_max_dist],
            showticklabels=False,
            showline=False,
            automargin=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
        ),
        yaxis=dict( # heatmap
            domain=[0, y_heatmap_top],
            range=[-0.5, n_rows - 0.5],
            tickvals=list(range(n_rows)),
            ticktext=row_labels_reordered if has_row_labels else [],
            showticklabels=showticklabels and has_row_labels,
            side="right",
            showline=False,
            automargin=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="outside" if (showticklabels and has_row_labels) else "",
        ),
        yaxis2=dict( # column dendrogram
            domain=[y_heatmap_top + y_annot_h_total + 2 * y_annot_gap, 1],
            range=[0, col_max_dist],
            showticklabels=False,
            showline=False,
            automargin=False,
            mirror=False,
            showgrid=False,
            zeroline=False,
            ticks="",
        ),
        bargap=0,
        barmode="overlay",
        width=figsize[0],
        height=figsize[1],
        **layout_font_override,
        **legend_layouts,
        margin=dict(l=_l_margin, r=_r_margin, t=_t_margin, b=_b_margin),
    )

    fig.update_layout(**kwargs)

    if save:
        _save_figure(fig, save, "heatmap_from_matrix")

    return fig


def motif_abundance_heatmap(
    adata: "ad.AnnData",
    *,
    layer: str | None = None,
    standard_scale: Literal["obs", "var", "zscore_obs", "zscore_var"] | None = "obs",
    deduplicate = False,
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    row_cluster_method: str = "average",
    col_cluster_method: str = "average",
    row_cluster_metric: str = "euclidean",
    col_cluster_metric: str = "euclidean",
    colormap: str | list[str] | None = None,
    showticklabels: bool = True,
    vmax: float | None = None,
    vmin: float | None = None,
    row_annotation: str | list[str] | dict[str, dict[str, str]] | None = None,
    row_annotation_colormap: (
        dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None
    ) = None,
    col_annotation: str | list[str] | dict[str, dict[str, str]] | None = None,
    col_annotation_colormap: (
        dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None
    ) = None,
    figsize: tuple[int | None, int | None] | None = (None, None),
    save: str | bool | None = None,
    **kwargs,
) -> "go.Figure":
    """
    Plot a sample × motif abundance heatmap with hierarchical clustering
    and dendrograms.

    This is a convenience wrapper around :func:`heatmap_from_matrix` that
    extracts the motif abundance matrix from an ``AnnData`` object.

    Parameters
    ----------
    adata : ad.AnnData
        Annotated data object generated from ``pp.read_anno()``.
    layer : str, optional
        Layer in ``adata.layers`` to use.  If ``None``, uses ``adata.X``.
    standard_scale : {"obs", "var", "zscore_obs", "zscore_var"}, optional, default is ``"obs"``
        Standard scaling mode:

        - ``"obs"`` — min-max scale each row (sample) to [0, 1]
        - ``"var"`` — min-max scale each column (motif) to [0, 1]
        - ``"zscore_obs"`` — z-score standardize each row (sample)
        - ``"zscore_var"`` — z-score standardize each column (motif)

    deduplicate : bool, default=False
        If True, collapse samples with identical motif arrays into a single
        row. The track label shows the first sample name followed by
        ``... (n=X)`` where X is the number of collapsed samples, ordered
        by first occurrence in ``adata.obs``.
    cluster_rows : bool, default=True
        Whether to hierarchically cluster rows (samples).
    cluster_cols : bool, default=True
        Whether to hierarchically cluster columns (motifs).
    row_cluster_method : str, default="average"
        Linkage method for row clustering.
    col_cluster_method : str, default="average"
        Linkage method for column clustering.
    row_cluster_metric : str, default="euclidean"
        Distance metric for row clustering.
    col_cluster_metric : str, default="euclidean"
        Distance metric for column clustering.
    colormap : str or list[str], optional
        Plotly colormap name. Defaults to a white-to-red sequential scale
        (or a diverging blue–white–red scale when z-score scaling yields
        signed values).
    showticklabels : bool, default=True
        Whether to display row and column tick labels.
    vmax : float, optional
        Upper bound for clipping the heatmap color scale.
        Values above ``vmax`` are clipped for visualization only.
    vmin : float, optional
        Lower bound for clipping the heatmap color scale.
        Values below ``vmin`` are clipped for visualization only.
    row_annotation : str | list[str] | dict[str, dict[str, str]] | None, optional
        Categorical annotation(s) for each row.

        - ``str`` — column name in ``adata.obs``; values are read and
          wrapped into the unified dict format.
        - ``list[str]`` — multiple column names in ``adata.obs``; each
          becomes a separate annotation dimension.
        - ``dict[str, dict[str, str]]`` — keys are dimension names and
          values are ``{sample_name -> category}`` mappings. Looked up
          by sample name so the order is safe.

        When ``deduplicate=True``, inputs are aggregated per sample group
        so collapsed rows show stacked proportions.
    row_annotation_colormap : dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None, optional
        Color specification for row annotations. Non-nested values apply
        to all dimensions; nested dict keys must match dimension names.
    col_annotation : str | list[str] | dict[str, dict[str, str]] | None, optional
        Categorical annotation(s) for each column. Same semantics as
        ``row_annotation``, but reads from ``adata.var`` instead of
        ``adata.obs``.
    col_annotation_colormap : dict[str, str] | list[str] | str |
        dict[str, dict[str, str] | list[str] | str] | None, optional
        Color specification for column annotations. Non-nested values apply
        to all dimensions; nested dict keys must match dimension names.
    figsize : tuple[int | None, int | None] | None, default=(None, None)
        Figure size in pixels.  ``(None, None)`` triggers auto-computation
        from the matrix dimensions so that heatmap cells are square and
        labels are not clipped.
    save : str | bool | None, default=None
        If ``True`` or a ``str``, save the figure. A string ending with
        {``'.pdf'``, ``'.png'``, ``'.svg'``, ``'.html'``} is used as the
        output path; any other string is prepended as a filename prefix
        to the default stem (saving as ``.pdf``).
    **kwargs
        Additional keyword arguments forwarded to
        :func:`heatmap_from_matrix` and ``fig.update_layout()``.

    Returns
    -------
    go.Figure
        A Plotly figure containing the clustered heatmap with
        dendrograms.

    Examples
    --------
    >>> import vampire as vp
    >>> vp.anno.pl.set_default_plotstyle()
    >>> adata = vp.datasets.wdr7_hprc()
    >>> vp.anno.pl.motif_abundance_heatmap(
    ...     adata,
    ...     cluster_rows=True,
    ...     cluster_cols=True,
    ...     standard_scale="obs",
    ... )
    """
    # Extract data matrix
    X = adata.X if layer is None else adata.layers[layer]
    if hasattr(X, "toarray"):
        X = X.toarray()

    row_labels = [str(l) for l in adata.obs.index]
    col_labels = [str(l) for l in adata.var.index]

    if deduplicate:
        if "unique_group" not in adata.obs.columns:
            logger.warning(
                "unique_group not found in adata.obs. "
                "vp.anno.pp.markdup() has not been run. Running it automatically."
            )
            adata = markdup(adata)

        obs = adata.obs.copy()
        name_to_group: dict[str, int] = obs["unique_group"].to_dict()
        group_to_names: dict[int, list[str]] = {}
        for name, group in name_to_group.items():
            if group not in group_to_names:
                group_to_names[group] = []
            group_to_names[group].append(name)

        # keep first occurrence of each group
        seen_groups = {}
        keep_idx = []
        for i, name in enumerate(obs.index.astype(str)):
            gid = obs.loc[name, "unique_group"]
            if gid not in seen_groups:
                seen_groups[gid] = i
                keep_idx.append(name)

        # subset matrix
        X = X[adata.obs.index.get_indexer(keep_idx), :]

        # update labels
        row_labels = []
        for name in keep_idx:
            gid = name_to_group[name]
            gsize = len(group_to_names[gid])
            if gsize == 1:
                row_labels.append(name)
            else:
                row_labels.append(f"{name} ... (n={gsize})")

    # resolve row_annotation into dict[str, list[list[str]]] | None
    row_annotation_dict: dict[str, list[list[str]]] | None = None
    if row_annotation is not None:
        if isinstance(row_annotation, str):
            row_annotation = [row_annotation]

        if isinstance(row_annotation, list):
            row_annotation_dict = {}
            for col_name in row_annotation:
                if col_name not in adata.obs.columns:
                    raise ValueError(
                        f"row_annotation column '{col_name}' not found in adata.obs.columns"
                    )
                if deduplicate:
                    row_annotation_dict[col_name] = [
                        [
                            str(adata.obs.loc[s, col_name])
                            for s in group_to_names[name_to_group[_extract_original_name(l)]]
                        ]
                        for l in row_labels
                    ]
                else:
                    row_annotation_dict[col_name] = [
                        [str(adata.obs.loc[i, col_name])]
                        for i in row_labels
                    ]
        elif isinstance(row_annotation, dict):
            row_annotation_dict = {}
            for name, mapping in row_annotation.items():
                if deduplicate:
                    row_annotation_dict[name] = [
                        [
                            str(mapping.get(s, ""))
                            for s in group_to_names[name_to_group[_extract_original_name(l)]]
                        ]
                        for l in row_labels
                    ]
                else:
                    row_annotation_dict[name] = [
                        [str(mapping.get(i, ""))]
                        for i in row_labels
                    ]
        else:
            raise TypeError(
                f"row_annotation must be str, list[str], dict[str, dict[str, str]] or None, "
                f"got {type(row_annotation)}"
            )

    # resolve col_annotation into dict[str, list[list[str]]] | None
    col_annotation_dict: dict[str, list[list[str]]] | None = None
    if col_annotation is not None:
        if isinstance(col_annotation, str):
            col_annotation = [col_annotation]

        if isinstance(col_annotation, list):
            col_annotation_dict = {}
            for col_name in col_annotation:
                if col_name not in adata.var.columns:
                    raise ValueError(
                        f"col_annotation column '{col_name}' not found in adata.var.columns"
                    )
                col_annotation_dict[col_name] = [
                    [str(adata.var.loc[i, col_name])]
                    for i in col_labels
                ]
        elif isinstance(col_annotation, dict):
            col_annotation_dict = {
                name: [
                    [str(mapping.get(i, ""))]
                    for i in col_labels
                ]
                for name, mapping in col_annotation.items()
            }
        else:
            raise TypeError(
                f"col_annotation must be str, list[str], dict[str, dict[str, str]] or None, "
                f"got {type(col_annotation)}"
            )

    fig = heatmap_from_matrix(
        matrix=X,
        is_distance=False,
        row_labels=row_labels,
        col_labels=col_labels,
        standard_scale=standard_scale,
        cluster_rows=cluster_rows,
        cluster_cols=cluster_cols,
        row_cluster_method=row_cluster_method,
        col_cluster_method=col_cluster_method,
        row_cluster_metric=row_cluster_metric,
        col_cluster_metric=col_cluster_metric,
        colormap=colormap,
        showticklabels=showticklabels,
        figsize=figsize,
        vmax=vmax,
        vmin=vmin,
        row_annotation=row_annotation_dict,
        row_annotation_colormap=row_annotation_colormap,
        col_annotation=col_annotation_dict,
        col_annotation_colormap=col_annotation_colormap,
        colorbar_title="Abundance",
        hover_template="Sample: %{y}<br>Motif: %{x}<br>Value: %{hovertext}<extra></extra>",
        **kwargs,
    )

    if save:
        _save_figure(fig, save, "motif_abundance_heatmap")

    return fig


def haplotype_distance_heatmap(
    adata: "ad.AnnData",
    *,
    store_key: str = "haplotype",
    metric: str = "structural",
    deduplicate: bool = False,
    reorder: bool = True,
    cluster: bool = False,
    colormap: str | list[str] | None = None,
    figsize: tuple[int | None, int | None] | None = (None, None),
    save: str | bool | None = None,
    **kwargs,
) -> "go.Figure":
    """Plot sample pairwise distance matrix from haplotype analysis.

    Visualises one of the distance matrices stored in ``obsp`` by
    ``vp.anno.tl.haplotype_neighbor()``.  Samples are annotated by their haplotype
    assignment so that the block structure is visible.

    Parameters
    ----------
    adata : ad.AnnData
        Annotated data with haplotype results from
        ``vp.anno.tl.haplotype_neighbor()`` and ``vp.anno.tl.haplotype_leiden()``
        (requires ``adata.obs[store_key]``).
    store_key : str, default="haplotype"
        Key prefix matching ``store_key`` used in ``vp.anno.tl.haplotype_neighbor()``
        and ``vp.anno.tl.haplotype_leiden()``.
    metric : str, default="structural"
        Which distance matrix to visualise (looks up
        ``adata.obsp[f"{store_key}_{metric}_distance"]``). Built-in options
        are ``"structural"``, ``"cnv"``, and ``"composition"``; custom
        callable metric names are also supported.
    deduplicate : bool, default=False
        If True, collapse samples with identical motif arrays into a single
        row. The track label shows the first sample name followed by
        ``... (n=X)`` where X is the number of collapsed samples, ordered
        by first occurrence in ``adata.obs``.
    reorder : bool, default=True
        If ``True``, rows and columns are sorted by haplotype label
        so that samples from the same haplotype are adjacent.
    cluster : bool, default=False
        If ``True``, hierarchically cluster rows and columns
        (overrides ``reorder``).
    colormap : str | list[str] | None, default=None
        Plotly colormap for the heatmap. If ``None``, defaults to a red-to-white scale.
    figsize : tuple[int | None, int | None] | None, default=(None, None)
        Figure size in pixels.  ``(None, None)`` triggers auto-computation
        from the matrix dimensions so that heatmap cells are square and
        labels are not clipped.
    save : str | bool | None, default=None
        If ``True`` or a ``str``, save the figure. A string ending with
        {``'.pdf'``, ``'.png'``, ``'.svg'``, ``'.html'``} is used as the
        output path; any other string is prepended as a filename prefix
        to the default stem (saving as ``.pdf``).
    **kwargs
        Additional arguments passed to ``heatmap_from_matrix``.

    Returns
    -------
    go.Figure
        Plotly figure with the distance matrix heatmap.

    Examples
    --------
    >>> import vampire as vp
    >>> vp.anno.pl.set_default_plotstyle()
    >>> adata = vp.datasets.wdr7_hprc()
    >>> vp.anno.tl.sample_msa(adata)
    >>> vp.anno.tl.haplotype_neighbor(adata)
    >>> vp.anno.tl.haplotype_leiden(adata)
    >>> vp.anno.pl.haplotype_distance_heatmap(adata, metric = "structural")
    """
    import numpy as np

    metric_key = f"{store_key}_{metric}_distance"
    dist_mat = adata.obsp.get(metric_key)
    if dist_mat is None:
        raise KeyError(
            f"Distance matrix not found at obsp['{metric_key}']. "
            f"Run tl.haplotype_neighbor() first."
        )

    if store_key not in adata.obs.columns:
        raise KeyError(
            f"'{store_key}' not found at adata.obs. "
            f"Run vp.anno.tl.haplotype_leiden() first."
        )

    if deduplicate:
        if "unique_group" not in adata.obs.columns:
            logger.warning(
                "unique_group not found in adata.obs. "
                "vp.anno.pp.markdup() has not been run. Running it automatically."
            )
            adata = markdup(adata)

        obs = adata.obs.copy()
        name_to_group: dict[str, int] = obs["unique_group"].to_dict()
        group_to_names: dict[int, list[str]] = {}
        for name, group in name_to_group.items():
            if group not in group_to_names:
                group_to_names[group] = []
            group_to_names[group].append(name)

        # keep first occurrence of each group
        seen_groups = {}
        keep_idx = []
        for i, name in enumerate(obs.index.astype(str)):
            gid = obs.loc[name, "unique_group"]
            if gid not in seen_groups:
                seen_groups[gid] = i
                keep_idx.append(name)

        # subset matrix (keep symmetric)
        keep_positions = adata.obs.index.get_indexer(keep_idx)
        dist_mat = dist_mat[np.ix_(keep_positions, keep_positions)]

        # update labels
        names: list[str] = []
        annotation: dict[str, Any] = {}
        for name in keep_idx:
            gid = name_to_group[name]
            gsize = len(group_to_names[gid])
            if gsize == 1:
                names.append(name)
                annotation[name] = adata.obs.loc[name, store_key]
            else:
                compact_name = f"{name} ... (n={gsize})"
                names.append(compact_name)
                annotation[compact_name] = adata.obs.loc[name, store_key]

        annotation_list: list[str] = [annotation[i] for i in names]
    else:
        annotation: dict[str, str] = adata.obs[store_key].to_dict()
        names: list[str] = list(adata.obs_names)
        annotation_list: list[str] = [annotation[i] for i in names]

    # sort by haplotype
    def _haplotype_sort_key(x):
        import re
        m = re.search(r"\d+", str(x))
        if m:
            return int(m.group())
        return float("inf")
    
    if reorder and not cluster:
        ###sort_idx = np.argsort(annotation_list)
        sort_idx = sorted(
            range(len(annotation_list)),
            key=lambda i: _haplotype_sort_key(annotation_list[i])
        )
        dist_mat = dist_mat[np.ix_(sort_idx, sort_idx)]
        names = [names[i] for i in sort_idx]
        annotation_list = [annotation[i] for i in names]

    _DEFAULT_COLORMAP = [
        [0.0, "rgb(178, 34, 34)"],
        [1.0, "rgb(255, 255, 255)"],
    ]

    row_annotation_dict = {"Haplotype": [[h] for h in annotation_list]}

    kwargs.setdefault("legend2", dict(visible=False))

    fig = heatmap_from_matrix(
        matrix=dist_mat,
        is_distance=True,
        row_labels=names,
        col_labels=None,
        cluster_rows=cluster,
        cluster_cols=cluster,
        colormap=colormap or _DEFAULT_COLORMAP,
        figsize=figsize,
        colorbar_title="Distance",
        row_annotation=row_annotation_dict,
        col_annotation={"Haplotype": [[v] for v in annotation_list]},
        hover_template="Sample: %{y}<br>Sample: %{x}<br>Distance: %{hovertext}<extra></extra>",
        **kwargs,
    )

    if save:
         _save_figure(fig, save, "haplotype_distance_heatmap")

    return fig