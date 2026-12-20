"""EasyPlot high-order composite statistical & two-stage SVG handoff primitives.

This standalone module complements ``easyplot_hierarchy_py.py`` with eight
production-grade composite statistical and layout primitives plus a Stage-1 to
Stage-2 SVG data-layer integrity verifier for the ``easyplot -> scansci-svg``
two-stage publication pipeline:

1. ``plot_raincloud``: three-layer raincloud (half-KDE + jittered raw points +
   embedded IQR boxplot and median marker), horizontal or vertical.
2. ``plot_offset_waterfall_bars``: horizontal or vertical offset stepped
   waterfall two-segment bars with dynamic multiplier/delta labels.
3. ``plot_asymmetric_butterfly_bars``: mirrored positive stacked horizontal
   butterfly bars with independent left/right physical scales.
4. ``plot_scatter_asymmetric_marginals``: multi-group scatter + exact OLS
   regression with 95% confidence band + dynamic Spearman rho/P callout +
   asymmetric top/right grouped marginal boxplots.
5. ``plot_sidecar_benchmark_bars``: axisless muted-gray sidecar benchmark bars
   strictly 1:1 row-aligned with a main dumbbell/bar axes plus dynamic right-end
   value labels.
6. ``add_angled_matrix_legend``: compact M x N matrix legend with angled column
   headers and swatch or marker cells.
7. ``plot_axisless_decomposition_table``: frameless baseline decomposition
   table bars (gray total bar + colored amplification bottom strip starting at
   baseline + optional dynamic right-hand amplification factor column).
8. ``export_svg_data_panel`` & ``verify_locked_svg_integrity``: exports pure
   editable-text (``svg.fonttype='none'``) Stage-1 data panels with a tamper-
   evident ``.manifest.json`` (physical mm size, per-gid bboxes, anchors, text/
   numeric fingerprints, and canonical SHA256 hashes) and verifies Stage-2 SVGs
   against any data-layer alteration.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Mapping, Sequence
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg", force=True)

from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd
from scipy import stats

try:
    from .easyplot_hierarchy_py import (
        NATURE_HIERARCHY_PALETTE,
        add_kpi_callout,
        get_hierarchy_palette,
        hierarchy_context,
        style_hierarchy_axes,
        style_panel_header,
    )
except ImportError:
    from easyplot_hierarchy_py import (
        NATURE_HIERARCHY_PALETTE,
        add_kpi_callout,
        get_hierarchy_palette,
        hierarchy_context,
        style_hierarchy_axes,
        style_panel_header,
    )


EASYPLOT_COMPOSITE_VERSION = "0.1.0-py"

_SVG_NS = "http://www.w3.org/2000/svg"
_NUMBER_TOKEN_RE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?")
_GEOM_TAGS = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline", "use"}
)
_GEOM_ATTRS = (
    "d",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "width",
    "height",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "points",
    "transform",
    "href",
    "xlink:href",
)


class SVGIntegrityError(ValueError):
    """Raised when a Stage-2 SVG fails Stage-1 locked data-layer verification."""


def _default_series_colors(n: int, palette: Mapping[str, str] | None = None) -> list[str]:
    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)
    base_cycle = [
        pal["primary_teal"],
        pal["primary_navy"],
        pal["accent_orange"],
        pal["accent_crimson"],
        pal["map_slope_edge"],
        pal["l3_raw"],
    ]
    return [base_cycle[i % len(base_cycle)] for i in range(n)]


def _normalize_color_seq(
    colors: str | Sequence[str] | None,
    n: int,
    palette: Mapping[str, str] | None = None,
    name: str = "colors",
) -> list[str]:
    if colors is None:
        return _default_series_colors(n, palette)
    if isinstance(colors, str):
        return [colors] * n
    seq = list(colors)
    if len(seq) != n:
        raise ValueError(f"{name} length ({len(seq)}) must match item count ({n})")
    return [str(c) for c in seq]


def _format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "P = NA"
    if p_value < 0.001:
        return "P < 0.001"
    if p_value < 0.01:
        return f"P = {p_value:.3f}"
    return f"P = {p_value:.2f}"


def _format_clean_tick(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    return f"{val:g}"


def _evaluate_half_kde(
    values: np.ndarray,
    *,
    grid_points: int = 200,
    bw_method: str | float | None = None,
    cut: float = 0.25,
    clip_to_data: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = vmax - vmin
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    if len(values) < 2 or std <= 1e-12 or span <= 1e-12:
        half_w = max(abs(vmin) * 0.05, 0.5)
        grid = np.linspace(vmin - half_w, vmax + half_w, grid_points)
        sigma = half_w / 3.5
        density = np.exp(-0.5 * ((grid - vmin) / sigma) ** 2)
        return grid, density / max(float(np.max(density)), 1e-12)

    pad = 0.0 if clip_to_data else max(span * cut, std * 0.6)
    grid = np.linspace(vmin - pad, vmax + pad, grid_points)
    try:
        kde = stats.gaussian_kde(values, bw_method=bw_method)
        density = kde(grid)
    except np.linalg.LinAlgError:
        sigma = max(std * 0.5, span * 0.08)
        density = np.mean(
            np.exp(-0.5 * ((grid[:, None] - values[None, :]) / sigma) ** 2),
            axis=1,
        )
    max_d = float(np.max(density))
    if max_d <= 0 or not np.isfinite(max_d):
        density = np.zeros_like(grid)
    else:
        density = density / max_d
    return grid, density


def plot_raincloud(
    ax: plt.Axes,
    data_groups: Sequence[Sequence[float] | np.ndarray | pd.Series],
    labels: Sequence[str],
    colors: str | Sequence[str] | None = None,
    orientation: str = "horizontal",
    *,
    positions: Sequence[float] | None = None,
    cloud_width: float = 0.36,
    cloud_offset: float = 0.09,
    box_width: float = 0.11,
    rain_width: float = 0.22,
    rain_offset: float = 0.12,
    kde_alpha: float = 0.42,
    kde_lw: float = 0.95,
    point_size: float = 10.0,
    point_alpha: float = 0.62,
    bw_method: str | float | None = None,
    kde_cut: float = 0.25,
    clip_to_data: bool = False,
    top_to_bottom: bool = True,
    seed: int = 42,
    xlabel: str | None = None,
    ylabel: str | None = None,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plot a complete three-layer raincloud (half-KDE + jittered rain + boxplot).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    data_groups : sequence of 1D array-like
        Numeric sample vectors per group. Non-finite entries are dropped after
        validation (at least one finite observation per group is required).
    labels : sequence of str
        Category labels matching ``data_groups``.
    colors : str or sequence of str, optional
        Group colors; defaults to L2/L1 hierarchy palette tones.
    orientation : {"horizontal", "vertical"}
        Layout axis for categories (default ``"horizontal"``).
    """
    if orientation not in {"horizontal", "vertical"}:
        raise ValueError(f"orientation must be 'horizontal' or 'vertical', got {orientation!r}")
    groups_raw = list(data_groups)
    label_list = [str(lb) for lb in labels]
    n_groups = len(groups_raw)
    if n_groups == 0:
        raise ValueError("data_groups must be non-empty")
    if len(label_list) != n_groups:
        raise ValueError(
            f"labels length ({len(label_list)}) must match data_groups length ({n_groups})"
        )

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)
    color_list = _normalize_color_seq(colors, n_groups, pal)

    if positions is not None:
        pos = np.asarray(positions, dtype=float)
        if pos.shape != (n_groups,):
            raise ValueError(f"positions length ({len(pos)}) must match data_groups ({n_groups})")
    elif orientation == "horizontal" and top_to_bottom:
        pos = np.arange(n_groups - 1, -1, -1, dtype=float)
    else:
        pos = np.arange(n_groups, dtype=float)

    cleaned: list[np.ndarray] = []
    for idx, grp in enumerate(groups_raw):
        arr = np.asarray(grp, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError(f"data_groups[{idx}] ({label_list[idx]!r}) has no finite values")
        cleaned.append(arr)

    rng = np.random.default_rng(seed)
    cloud_fills = []
    cloud_lines = []
    box_patches = []
    median_artists = []
    rain_scatters = []
    summary_stats: list[dict[str, float | int | str]] = []

    for idx, (vals, p_center, col, lbl) in enumerate(zip(cleaned, pos, color_list, label_list)):
        q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
        iqr = float(q3 - q1)
        low_candidates = vals[vals >= q1 - 1.5 * iqr]
        high_candidates = vals[vals <= q3 + 1.5 * iqr]
        w_low = float(np.min(low_candidates)) if low_candidates.size else float(np.min(vals))
        w_high = float(np.max(high_candidates)) if high_candidates.size else float(np.max(vals))

        grid, density = _evaluate_half_kde(
            vals, bw_method=bw_method, cut=kde_cut, clip_to_data=clip_to_data
        )
        jitter = rng.uniform(
            p_center - rain_offset - rain_width,
            p_center - rain_offset,
            size=vals.size,
        )

        if orientation == "horizontal":
            y_base = np.full_like(grid, p_center + cloud_offset)
            y_top = y_base + density * cloud_width
            fill = ax.fill_between(
                grid, y_base, y_top, facecolor=col, alpha=kde_alpha, edgecolor="none", zorder=2.5
            )
            (line,) = ax.plot(grid, y_top, color=col, linewidth=kde_lw, zorder=3.0)

            ax.plot([w_low, w_high], [p_center, p_center], color=col, linewidth=0.95, zorder=3.8)
            rect = Rectangle(
                (q1, p_center - box_width / 2.0),
                max(float(q3 - q1), 1e-12),
                box_width,
                facecolor="white",
                edgecolor=col,
                linewidth=1.0,
                zorder=4.2,
            )
            ax.add_patch(rect)
            (med_pt,) = ax.plot(
                [med],
                [p_center],
                marker="o",
                markersize=4.4,
                markerfacecolor=col,
                markeredgecolor="white",
                markeredgewidth=0.75,
                linestyle="none",
                zorder=5.0,
            )
            rain = ax.scatter(
                vals,
                jitter,
                s=point_size,
                facecolor=col,
                edgecolor="white",
                linewidths=0.25,
                alpha=point_alpha,
                zorder=3.4,
            )
        else:
            x_base = np.full_like(grid, p_center + cloud_offset)
            x_top = x_base + density * cloud_width
            fill = ax.fill_betweenx(
                grid, x_base, x_top, facecolor=col, alpha=kde_alpha, edgecolor="none", zorder=2.5
            )
            (line,) = ax.plot(x_top, grid, color=col, linewidth=kde_lw, zorder=3.0)

            ax.plot([p_center, p_center], [w_low, w_high], color=col, linewidth=0.95, zorder=3.8)
            rect = Rectangle(
                (p_center - box_width / 2.0, q1),
                box_width,
                max(float(q3 - q1), 1e-12),
                facecolor="white",
                edgecolor=col,
                linewidth=1.0,
                zorder=4.2,
            )
            ax.add_patch(rect)
            (med_pt,) = ax.plot(
                [p_center],
                [med],
                marker="o",
                markersize=4.4,
                markerfacecolor=col,
                markeredgecolor="white",
                markeredgewidth=0.75,
                linestyle="none",
                zorder=5.0,
            )
            rain = ax.scatter(
                jitter,
                vals,
                s=point_size,
                facecolor=col,
                edgecolor="white",
                linewidths=0.25,
                alpha=point_alpha,
                zorder=3.4,
            )

        cloud_fills.append(fill)
        cloud_lines.append(line)
        box_patches.append(rect)
        median_artists.append(med_pt)
        rain_scatters.append(rain)
        summary_stats.append(
            {
                "label": lbl,
                "n": int(vals.size),
                "median": float(med),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": iqr,
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        )

    low_margin = rain_offset + rain_width + 0.18
    high_margin = cloud_offset + cloud_width + 0.16
    if orientation == "horizontal":
        ax.set_yticks(pos)
        ax.set_yticklabels(label_list)
        ax.set_ylim(float(np.min(pos)) - low_margin, float(np.max(pos)) + high_margin)
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(label_list)
        ax.set_xlim(float(np.min(pos)) - low_margin, float(np.max(pos)) + high_margin)

    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=3.0)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=3.0)
    style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)

    return {
        "orientation": orientation,
        "positions": pos,
        "stats": summary_stats,
        "clouds": cloud_fills,
        "cloud_lines": cloud_lines,
        "boxes": box_patches,
        "medians": median_artists,
        "rain": rain_scatters,
    }


def _default_waterfall_label(
    base: float,
    delta: float,
    total: float,
    ratio: float | None,
    mode: str,
) -> str:
    if mode == "multiplier":
        if ratio is not None and np.isfinite(ratio):
            return f"{ratio:.2f}×"
        return f"{delta:+.1f}"
    if mode == "delta":
        return f"{delta:+.1f}"
    if mode == "pct":
        if abs(base) > 1e-12:
            pct = 100.0 * delta / base
            return f"{pct:+.0f}%"
        return f"{delta:+.1f}"
    if mode == "total_and_multiplier":
        if ratio is not None and np.isfinite(ratio):
            return f"{total:.1f} ({ratio:.2f}×)"
        return f"{total:.1f} ({delta:+.1f})"
    if mode == "delta_and_multiplier":
        if ratio is not None and np.isfinite(ratio):
            return f"{delta:+.1f} ({ratio:.2f}×)"
        return f"{delta:+.1f}"
    raise ValueError(
        f"Unsupported label_mode {mode!r}; choose from "
        "'total_and_multiplier', 'delta_and_multiplier', 'multiplier', 'delta', 'pct', or None"
    )


def plot_offset_waterfall_bars(
    ax: plt.Axes,
    base_vals: Sequence[float] | np.ndarray,
    delta_vals: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    *,
    orientation: str = "horizontal",
    mode: str = "offset",
    base_color: str | Sequence[str] | None = None,
    delta_color: str | Sequence[str] | None = None,
    neg_delta_color: str | None = None,
    bar_width: float = 0.34,
    bar_offset: float = 0.18,
    label_mode: str | None = "total_and_multiplier",
    label_fmt: Callable[[float, float, float, float | None], str] | None = None,
    show_connectors: bool = True,
    show_zero_line: bool = True,
    top_to_bottom: bool = True,
    headroom_ratio: float = 0.22,
    value_fontsize: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plot horizontal or vertical offset stepped two-segment waterfall bars.

    Each category displays an L3 baseline bar ``[0, base_i]`` paired with a
    stepped L2/L1 increment bar starting at ``base_i`` and ending at
    ``base_i + delta_i`` (offset sideways by ``bar_offset`` with a thin step
    connector at ``base_i``). All multiplier/delta value labels are computed
    dynamically from the input arrays.
    """
    if orientation not in {"horizontal", "vertical"}:
        raise ValueError(f"orientation must be 'horizontal' or 'vertical', got {orientation!r}")
    if mode not in {"offset", "cumulative"}:
        raise ValueError(f"mode must be 'offset' or 'cumulative', got {mode!r}")

    bases = np.asarray(base_vals, dtype=float).ravel()
    deltas = np.asarray(delta_vals, dtype=float).ravel()
    label_list = [str(lb) for lb in labels]
    n = len(label_list)
    if n == 0:
        raise ValueError("labels must be non-empty")
    if bases.size != n or deltas.size != n:
        raise ValueError(
            f"base_vals ({bases.size}), delta_vals ({deltas.size}), and labels ({n}) must match in length"
        )
    if not (np.all(np.isfinite(bases)) and np.all(np.isfinite(deltas))):
        raise ValueError("base_vals and delta_vals must contain only finite numbers")

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    base_colors = _normalize_color_seq(
        pal["l3_raw_cloud"] if base_color is None else base_color, n, pal, "base_color"
    )
    pos_delta_colors = _normalize_color_seq(
        pal["primary_teal"] if delta_color is None else delta_color, n, pal, "delta_color"
    )
    neg_col = pal["accent_crimson"] if neg_delta_color is None else str(neg_delta_color)
    delta_colors = [
        neg_col if float(d) < 0 else c for d, c in zip(deltas, pos_delta_colors)
    ]

    if mode == "cumulative":
        starts = np.empty(n, dtype=float)
        running = float(bases[0])
        for i in range(n):
            starts[i] = running
            running += float(deltas[i])
        effective_bases = starts
    else:
        effective_bases = bases

    totals = effective_bases + deltas
    ratios: list[float | None] = [
        (float(t) / float(b)) if abs(float(b)) > 1e-12 else None
        for b, t in zip(effective_bases, totals)
    ]

    if orientation == "horizontal" and top_to_bottom:
        pos = np.arange(n - 1, -1, -1, dtype=float)
    else:
        pos = np.arange(n, dtype=float)

    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    val_fs = max(6.5, base_fs - 0.8) if value_fontsize is None else float(value_fontsize)

    all_extents = np.concatenate([[0.0], effective_bases, totals])
    data_min = float(np.min(all_extents))
    data_max = float(np.max(all_extents))
    span = max(data_max - data_min, 1e-6)
    pad = span * 0.025

    base_bars = []
    delta_bars = []
    connectors = []
    text_artists = []
    formatted_labels: list[str] = []

    if show_zero_line:
        if orientation == "horizontal":
            ax.axvline(0.0, color=pal["l3_zero_cross"], linewidth=0.65, zorder=1.0)
        else:
            ax.axhline(0.0, color=pal["l3_zero_cross"], linewidth=0.65, zorder=1.0)

    for i in range(n):
        b_val = float(effective_bases[i])
        d_val = float(deltas[i])
        t_val = float(totals[i])
        r_val = ratios[i]
        p_c = float(pos[i])

        if orientation == "horizontal":
            y_base = p_c + bar_offset
            y_delta = p_c - bar_offset
            b_bar = ax.barh(
                y_base,
                b_val,
                height=bar_width,
                color=base_colors[i],
                edgecolor=pal["l3_raw"],
                linewidth=0.55,
                zorder=2.5,
            )
            d_bar = ax.barh(
                y_delta,
                d_val,
                left=b_val,
                height=bar_width,
                color=delta_colors[i],
                edgecolor="white",
                linewidth=0.45,
                zorder=3.0,
            )
            if show_connectors:
                (conn,) = ax.plot(
                    [b_val, b_val],
                    [y_delta - bar_width / 2.0, y_base + bar_width / 2.0],
                    color=pal["l3_connector"],
                    linestyle="--",
                    linewidth=0.70,
                    zorder=2.0,
                )
                connectors.append(conn)
        else:
            x_base = p_c - bar_offset
            x_delta = p_c + bar_offset
            b_bar = ax.bar(
                x_base,
                b_val,
                width=bar_width,
                color=base_colors[i],
                edgecolor=pal["l3_raw"],
                linewidth=0.55,
                zorder=2.5,
            )
            d_bar = ax.bar(
                x_delta,
                d_val,
                bottom=b_val,
                width=bar_width,
                color=delta_colors[i],
                edgecolor="white",
                linewidth=0.45,
                zorder=3.0,
            )
            if show_connectors:
                (conn,) = ax.plot(
                    [x_base - bar_width / 2.0, x_delta + bar_width / 2.0],
                    [b_val, b_val],
                    color=pal["l3_connector"],
                    linestyle="--",
                    linewidth=0.70,
                    zorder=2.0,
                )
                connectors.append(conn)

        base_bars.append(b_bar)
        delta_bars.append(d_bar)

        if label_fmt is not None:
            lbl_str = str(label_fmt(b_val, d_val, t_val, r_val))
        elif label_mode is not None:
            lbl_str = _default_waterfall_label(b_val, d_val, t_val, r_val, label_mode)
        else:
            lbl_str = ""

        formatted_labels.append(lbl_str)
        if lbl_str:
            if orientation == "horizontal":
                if t_val >= 0:
                    tx = max(t_val, b_val) + pad
                    ha = "left"
                else:
                    tx = min(t_val, b_val) - pad
                    ha = "right"
                txt = ax.text(
                    tx,
                    y_delta,
                    lbl_str,
                    ha=ha,
                    va="center",
                    fontsize=val_fs,
                    fontweight="bold",
                    color=delta_colors[i],
                    zorder=5.0,
                )
            else:
                if t_val >= 0:
                    ty = max(t_val, b_val) + pad
                    va = "bottom"
                else:
                    ty = min(t_val, b_val) - pad
                    va = "top"
                txt = ax.text(
                    x_delta,
                    ty,
                    lbl_str,
                    ha="center",
                    va=va,
                    fontsize=val_fs,
                    fontweight="bold",
                    color=delta_colors[i],
                    zorder=5.0,
                )
            text_artists.append(txt)

    extra_high = span * min(max(headroom_ratio, 0.08), 0.25) if any(formatted_labels) else span * 0.06
    extra_low = span * 0.16 if (data_min < 0 and any(formatted_labels)) else (span * 0.06 if data_min < 0 else 0.0)

    if orientation == "horizontal":
        ax.set_yticks(pos)
        ax.set_yticklabels(label_list)
        ax.set_ylim(float(np.min(pos)) - 0.56, float(np.max(pos)) + 0.56)
        ax.set_xlim(min(0.0, data_min) - extra_low, max(0.0, data_max) + extra_high)
    else:
        ax.set_xticks(pos)
        ax.set_xticklabels(label_list)
        ax.set_xlim(float(np.min(pos)) - 0.56, float(np.max(pos)) + 0.56)
        ax.set_ylim(min(0.0, data_min) - extra_low, max(0.0, data_max) + extra_high)

    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=3.0)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=3.0)
    style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)

    return {
        "orientation": orientation,
        "mode": mode,
        "bases": effective_bases,
        "deltas": deltas,
        "totals": totals,
        "ratios": ratios,
        "label_texts": formatted_labels,
        "base_bars": base_bars,
        "delta_bars": delta_bars,
        "connectors": connectors,
        "texts": text_artists,
    }


def _coerce_nonneg_dataframe(data: Any, name: str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, pd.Series):
        df = data.to_frame(name=str(data.name) if data.name is not None else name)
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            df = pd.DataFrame({name: arr})
        elif arr.ndim == 2:
            df = pd.DataFrame(arr, columns=[f"{name}_{j + 1}" for j in range(arr.shape[1])])
        else:
            raise ValueError(f"{name} must be a 1D/2D array, Series, or DataFrame")
    if df.empty:
        raise ValueError(f"{name} must be non-empty")
    vals = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{name} must contain only finite numeric values")
    if np.any(vals < 0):
        raise ValueError(f"{name} must contain non-negative values for positive mirrored butterfly bars")
    return df


def _nice_axis_max(val: float) -> float:
    if val <= 0:
        return 1.0
    locator = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10])
    ticks = locator.tick_values(0.0, val)
    pos_ticks = ticks[ticks >= val - 1e-12]
    return float(pos_ticks[0]) if pos_ticks.size else float(val * 1.1)


def plot_asymmetric_butterfly_bars(
    ax: plt.Axes,
    left_df: pd.DataFrame | pd.Series | np.ndarray,
    right_df: pd.DataFrame | pd.Series | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    left_colors: str | Sequence[str] | None = None,
    right_colors: str | Sequence[str] | None = None,
    left_lim: float | None = None,
    right_lim: float | None = None,
    left_ticks: Sequence[float] | None = None,
    right_ticks: Sequence[float] | None = None,
    left_xlabel: str | None = None,
    right_xlabel: str | None = None,
    center_gap: float = 0.0,
    bar_height: float = 0.62,
    bar_edgecolor: str = "white",
    bar_linewidth: float = 0.5,
    show_totals: bool = False,
    left_total_fmt: str = "{:.1f}",
    right_total_fmt: str = "{:.1f}",
    top_to_bottom: bool = True,
    xlabel_pad_pt: float = 16.0,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plot mirrored positive stacked horizontal butterfly bars with independent scales.

    Left bars extend leftward from ``-center_gap/2`` scaled to ``[0, left_max]``
    and right bars extend rightward from ``+center_gap/2`` scaled to
    ``[0, right_max]``. Tick labels on both wings are displayed as positive
    physical magnitudes.
    """
    ldf = _coerce_nonneg_dataframe(left_df, "left_df")
    rdf = _coerce_nonneg_dataframe(right_df, "right_df")
    if len(ldf) != len(rdf):
        raise ValueError(f"left_df ({len(ldf)} rows) and right_df ({len(rdf)} rows) must have equal rows")
    if center_gap < 0:
        raise ValueError("center_gap must be non-negative")

    n_rows = len(ldf)
    if labels is not None:
        row_labels = [str(x) for x in labels]
        if len(row_labels) != n_rows:
            raise ValueError(f"labels length ({len(row_labels)}) must match row count ({n_rows})")
    else:
        row_labels = [str(x) for x in ldf.index]

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    l_cols = list(ldf.columns)
    r_cols = list(rdf.columns)
    l_colors = _normalize_color_seq(
        left_colors,
        len(l_cols),
        pal,
        "left_colors",
    )
    if right_colors is None:
        default_r = [
            pal["primary_navy"],
            pal["accent_orange"],
            pal["accent_crimson"],
            pal["primary_teal"],
            pal["map_slope_edge"],
        ]
        r_colors = [default_r[i % len(default_r)] for i in range(len(r_cols))]
    else:
        r_colors = _normalize_color_seq(right_colors, len(r_cols), pal, "right_colors")

    left_totals = ldf.sum(axis=1).to_numpy(dtype=float)
    right_totals = rdf.sum(axis=1).to_numpy(dtype=float)

    left_max = float(left_lim) if left_lim is not None else _nice_axis_max(float(np.max(left_totals)) * (1.16 if show_totals else 1.05))
    right_max = float(right_lim) if right_lim is not None else _nice_axis_max(float(np.max(right_totals)) * (1.16 if show_totals else 1.05))
    if left_max <= 0 or right_max <= 0:
        raise ValueError("left_lim and right_lim must be strictly positive")

    half_gap = float(center_gap) / 2.0
    pos = np.arange(n_rows - 1, -1, -1, dtype=float) if top_to_bottom else np.arange(n_rows, dtype=float)

    def _to_left_x(val: float | np.ndarray) -> float | np.ndarray:
        return -half_gap - np.asarray(val, dtype=float) / left_max

    def _to_right_x(val: float | np.ndarray) -> float | np.ndarray:
        return half_gap + np.asarray(val, dtype=float) / right_max

    left_bar_containers = []
    cum_left = np.zeros(n_rows, dtype=float)
    for col_name, col_color in zip(l_cols, l_colors):
        seg = ldf[col_name].to_numpy(dtype=float)
        seg_norm = seg / left_max
        left_edges = -half_gap - (cum_left + seg) / left_max
        cont = ax.barh(
            pos,
            seg_norm,
            left=left_edges,
            height=bar_height,
            color=col_color,
            edgecolor=bar_edgecolor,
            linewidth=bar_linewidth,
            label=str(col_name),
            zorder=3.0,
        )
        left_bar_containers.append(cont)
        cum_left += seg

    right_bar_containers = []
    cum_right = np.zeros(n_rows, dtype=float)
    for col_name, col_color in zip(r_cols, r_colors):
        seg = rdf[col_name].to_numpy(dtype=float)
        seg_norm = seg / right_max
        left_edges = half_gap + cum_right / right_max
        cont = ax.barh(
            pos,
            seg_norm,
            left=left_edges,
            height=bar_height,
            color=col_color,
            edgecolor=bar_edgecolor,
            linewidth=bar_linewidth,
            label=str(col_name),
            zorder=3.0,
        )
        right_bar_containers.append(cont)
        cum_right += seg

    # Center baseline divider(s)
    if half_gap == 0.0:
        ax.axvline(0.0, color=pal["frame"], linewidth=0.80, zorder=4.0)
    else:
        ax.axvline(-half_gap, color=pal["frame"], linewidth=0.70, zorder=4.0)
        ax.axvline(half_gap, color=pal["frame"], linewidth=0.70, zorder=4.0)

    # Dynamic end total labels if requested
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    total_texts = []
    if show_totals:
        t_fs = max(6.5, base_fs - 1.0)
        for y_i, lt, rt in zip(pos, left_totals, right_totals):
            t_l = ax.text(
                float(_to_left_x(lt)) - 0.025,
                y_i,
                left_total_fmt.format(lt),
                ha="right",
                va="center",
                fontsize=t_fs,
                color=pal["ink"],
                zorder=5.0,
            )
            t_r = ax.text(
                float(_to_right_x(rt)) + 0.025,
                y_i,
                right_total_fmt.format(rt),
                ha="left",
                va="center",
                fontsize=t_fs,
                color=pal["ink"],
                zorder=5.0,
            )
            total_texts.extend([t_l, t_r])

    # Independent positive mirrored ticks
    if left_ticks is None:
        loc_l = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10])
        l_ticks = [float(t) for t in loc_l.tick_values(0.0, left_max) if 0.0 <= t <= left_max + 1e-9]
    else:
        l_ticks = [float(t) for t in left_ticks]
    if right_ticks is None:
        loc_r = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10])
        r_ticks = [float(t) for t in loc_r.tick_values(0.0, right_max) if 0.0 <= t <= right_max + 1e-9]
    else:
        r_ticks = [float(t) for t in right_ticks]

    tick_positions: list[float] = []
    tick_labels: list[str] = []
    for t in sorted(set(l_ticks), reverse=True):
        if half_gap == 0.0 and abs(t) < 1e-12:
            continue
        tick_positions.append(float(_to_left_x(t)))
        tick_labels.append(_format_clean_tick(t))
    if half_gap == 0.0:
        tick_positions.append(0.0)
        tick_labels.append("0")
    for t in sorted(set(r_ticks)):
        if half_gap == 0.0 and abs(t) < 1e-12:
            continue
        tick_positions.append(float(_to_right_x(t)))
        tick_labels.append(_format_clean_tick(t))

    wing_pad = 0.14 if show_totals else 0.03
    ax.set_xlim(-half_gap - 1.0 - wing_pad, half_gap + 1.0 + wing_pad)
    ax.set_ylim(float(np.min(pos)) - 0.56, float(np.max(pos)) + 0.56)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(pos)
    ax.set_yticklabels(row_labels)

    style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)

    # Independent wing x-axis titles placed cleanly in points below x tick labels
    wing_label_artists = {}
    lbl_trans = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, x=0.0, y=-xlabel_pad_pt, units="points")
    lbl_fs = float(matplotlib.rcParams.get("axes.labelsize", base_fs))
    if left_xlabel:
        wing_label_artists["left"] = ax.text(
            -half_gap - 0.5,
            0.0,
            str(left_xlabel),
            transform=lbl_trans,
            ha="center",
            va="top",
            fontsize=lbl_fs,
            color=pal["ink"],
            clip_on=False,
        )
    if right_xlabel:
        wing_label_artists["right"] = ax.text(
            half_gap + 0.5,
            0.0,
            str(right_xlabel),
            transform=lbl_trans,
            ha="center",
            va="top",
            fontsize=lbl_fs,
            color=pal["ink"],
            clip_on=False,
        )

    legend_handles = [
        Patch(facecolor=c, edgecolor=bar_edgecolor, linewidth=bar_linewidth, label=str(name))
        for name, c in list(zip(l_cols, l_colors)) + list(zip(r_cols, r_colors))
    ]
    legend_labels = [h.get_label() for h in legend_handles]

    return {
        "left_max": left_max,
        "right_max": right_max,
        "left_totals": left_totals,
        "right_totals": right_totals,
        "left_ticks": l_ticks,
        "right_ticks": r_ticks,
        "tick_labels": tick_labels,
        "left_bars": left_bar_containers,
        "right_bars": right_bar_containers,
        "total_texts": total_texts,
        "wing_labels": wing_label_artists,
        "legend_handles": legend_handles,
        "legend_labels": legend_labels,
        "transform_left": _to_left_x,
        "transform_right": _to_right_x,
    }


def _ols_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ci_level: float = 0.95,
    n_grid: int = 120,
) -> dict[str, Any]:
    if x.size < 3 or float(np.ptp(x)) <= 1e-12:
        raise ValueError("OLS with confidence interval requires >= 3 points with non-zero x spread")
    res = stats.linregress(x, y)
    x_grid = np.linspace(float(np.min(x)), float(np.max(x)), n_grid)
    y_hat_pts = res.intercept + res.slope * x
    resid = y - y_hat_pts
    dof = x.size - 2
    s_err = float(np.sqrt(np.sum(resid**2) / dof))
    x_mean = float(np.mean(x))
    sxx = float(np.sum((x - x_mean) ** 2))
    t_crit = float(stats.t.ppf(0.5 + ci_level / 2.0, df=dof))
    y_grid = res.intercept + res.slope * x_grid
    se_mean = s_err * np.sqrt((1.0 / x.size) + ((x_grid - x_mean) ** 2) / sxx)
    half_ci = t_crit * se_mean
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r_value": float(res.rvalue),
        "r2": float(res.rvalue**2),
        "p_value": float(res.pvalue),
        "std_err": float(res.stderr),
        "n": int(x.size),
        "ci_level": float(ci_level),
        "x_grid": x_grid,
        "y_grid": y_grid,
        "ci_low": y_grid - half_ci,
        "ci_high": y_grid + half_ci,
    }


def _rank_open_corners(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> list[str]:
    x_mid = 0.5 * (xlim[0] + xlim[1])
    y_mid = 0.5 * (ylim[0] + ylim[1])
    counts = {
        "upper left": int(np.sum((x < x_mid) & (y >= y_mid))),
        "lower right": int(np.sum((x >= x_mid) & (y < y_mid))),
        "upper right": int(np.sum((x >= x_mid) & (y >= y_mid))),
        "lower left": int(np.sum((x < x_mid) & (y < y_mid))),
    }
    preference = ["upper left", "lower right", "upper right", "lower left"]
    return sorted(preference, key=lambda c: (counts[c], preference.index(c)))


def _corner_coords(loc: str) -> tuple[float, float, str, str]:
    mapping = {
        "upper left": (0.04, 0.95, "left", "top"),
        "upper right": (0.96, 0.95, "right", "top"),
        "lower left": (0.04, 0.06, "left", "bottom"),
        "lower right": (0.96, 0.06, "right", "bottom"),
    }
    if loc not in mapping:
        raise ValueError(f"Unsupported corner location {loc!r}; choose from {sorted(mapping)}")
    return mapping[loc]


def plot_scatter_asymmetric_marginals(
    fig: plt.Figure,
    spec: SubplotSpec | None,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    groups: Sequence[Any] | np.ndarray | None = None,
    *,
    group_order: Sequence[Any] | None = None,
    colors: Mapping[Any, str] | Sequence[str] | None = None,
    markers: Mapping[Any, str] | Sequence[str] | None = None,
    fit_scope: str = "overall",
    ci_level: float = 0.95,
    show_spearman: bool = True,
    show_r2: bool = False,
    callout_loc: str = "auto",
    show_legend: bool = True,
    legend_loc: str = "auto",
    marginal_ratio: float = 0.22,
    wspace: float = 0.04,
    hspace: float = 0.04,
    scatter_size: float = 22.0,
    scatter_alpha: float = 0.76,
    fit_color: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plot grouped scatter + OLS 95% CI + Spearman callout + asymmetric marginals.

    Uses ``scipy.stats.linregress``, ``scipy.stats.t``, and
    ``scipy.stats.spearmanr`` (no ``statsmodels`` dependency required) to
    compute exact OLS mean confidence bands and dynamic Spearman statistics.
    """
    if fit_scope not in {"overall", "per_group", "both", "none"}:
        raise ValueError(
            f"fit_scope must be 'overall', 'per_group', 'both', or 'none', got {fit_scope!r}"
        )
    if not (0.5 < ci_level < 1.0):
        raise ValueError("ci_level must be strictly between 0.5 and 1.0")

    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.size != y_arr.size or x_arr.size < 3:
        raise ValueError("x and y must have equal length >= 3")

    if groups is None:
        grp_arr = np.full(x_arr.size, "All", dtype=object)
    else:
        grp_arr = np.asarray(groups, dtype=object).ravel()
        if grp_arr.size != x_arr.size:
            raise ValueError(f"groups length ({grp_arr.size}) must match x/y length ({x_arr.size})")

    finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_fin = x_arr[finite_mask]
    y_fin = y_arr[finite_mask]
    g_fin = grp_arr[finite_mask]
    if x_fin.size < 3:
        raise ValueError("At least 3 finite (x, y) pairs are required")

    if group_order is not None:
        ordered_groups = list(group_order)
    else:
        ordered_groups = list(dict.fromkeys(g_fin.tolist()))

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    n_grp = len(ordered_groups)
    default_cols = _default_series_colors(n_grp, pal)
    if colors is None:
        color_map = {g: default_cols[i] for i, g in enumerate(ordered_groups)}
    elif isinstance(colors, Mapping):
        color_map = {g: str(colors.get(g, default_cols[i])) for i, g in enumerate(ordered_groups)}
    else:
        c_seq = _normalize_color_seq(colors, n_grp, pal)
        color_map = {g: c_seq[i] for i, g in enumerate(ordered_groups)}

    default_markers = ["o", "s", "^", "D", "v", "P"]
    if markers is None:
        marker_map = {g: default_markers[i % len(default_markers)] for i, g in enumerate(ordered_groups)}
    elif isinstance(markers, Mapping):
        marker_map = {g: str(markers.get(g, default_markers[i % len(default_markers)])) for i, g in enumerate(ordered_groups)}
    else:
        m_seq = list(markers)
        if len(m_seq) != n_grp:
            raise ValueError(f"markers length ({len(m_seq)}) must match group count ({n_grp})")
        marker_map = {g: str(m_seq[i]) for i, g in enumerate(ordered_groups)}

    if spec is None:
        spec = GridSpec(1, 1, figure=fig)[0, 0]

    sub = spec.subgridspec(
        2,
        2,
        width_ratios=[1.0, float(marginal_ratio)],
        height_ratios=[float(marginal_ratio), 1.0],
        wspace=wspace,
        hspace=hspace,
    )
    ax_main = fig.add_subplot(sub[1, 0])
    ax_top = fig.add_subplot(sub[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(sub[1, 1], sharey=ax_main)

    # Scatter layers per group
    scatter_artists = {}
    per_group_stats: dict[Any, dict[str, Any]] = {}
    for grp in ordered_groups:
        mask = g_fin == grp
        gx = x_fin[mask]
        gy = y_fin[mask]
        if gx.size == 0:
            continue
        sc = ax_main.scatter(
            gx,
            gy,
            s=scatter_size,
            marker=marker_map[grp],
            facecolor=color_map[grp],
            edgecolor="white",
            linewidths=0.45,
            alpha=scatter_alpha,
            label=str(grp),
            zorder=4.0,
        )
        scatter_artists[grp] = sc
        g_rho, g_p = (stats.spearmanr(gx, gy) if gx.size >= 3 else (np.nan, np.nan))
        g_entry: dict[str, Any] = {
            "n": int(gx.size),
            "spearman_rho": float(g_rho),
            "spearman_p": float(g_p),
            "x_median": float(np.median(gx)),
            "y_median": float(np.median(gy)),
        }
        if fit_scope in {"per_group", "both"} and gx.size >= 3 and float(np.ptp(gx)) > 1e-12:
            g_ols = _ols_with_ci(gx, gy, ci_level=ci_level)
            ax_main.fill_between(
                g_ols["x_grid"],
                g_ols["ci_low"],
                g_ols["ci_high"],
                color=color_map[grp],
                alpha=0.16,
                edgecolor="none",
                zorder=2.5,
            )
            ax_main.plot(
                g_ols["x_grid"],
                g_ols["y_grid"],
                color=color_map[grp],
                linewidth=1.35,
                zorder=3.2,
            )
            g_entry["ols"] = g_ols
        per_group_stats[grp] = g_entry

    # Overall OLS + 95% CI & Spearman
    overall_ols = _ols_with_ci(x_fin, y_fin, ci_level=ci_level)
    sp_res = stats.spearmanr(x_fin, y_fin)
    overall_spearman = {
        "rho": float(sp_res.statistic),
        "p_value": float(sp_res.pvalue),
        "n": int(x_fin.size),
    }

    fit_artists: dict[str, Any] = {}
    if fit_scope in {"overall", "both"}:
        fcol = pal["ink"] if fit_color is None else str(fit_color)
        ci_poly = ax_main.fill_between(
            overall_ols["x_grid"],
            overall_ols["ci_low"],
            overall_ols["ci_high"],
            color=fcol,
            alpha=0.14,
            edgecolor="none",
            zorder=2.2,
        )
        (fit_ln,) = ax_main.plot(
            overall_ols["x_grid"],
            overall_ols["y_grid"],
            color=fcol,
            linewidth=1.55,
            linestyle="-",
            zorder=3.5,
        )
        fit_artists["overall_ci"] = ci_poly
        fit_artists["overall_line"] = fit_ln

    if xlim is not None:
        ax_main.set_xlim(xlim)
    if ylim is not None:
        ax_main.set_ylim(ylim)
    cur_xlim = ax_main.get_xlim()
    cur_ylim = ax_main.get_ylim()

    # Smart corner allocation so Spearman callout and legend never collide
    ranked_corners = _rank_open_corners(x_fin, y_fin, cur_xlim, cur_ylim)
    chosen_callout_loc = ranked_corners[0] if callout_loc == "auto" else callout_loc
    if legend_loc == "auto":
        chosen_legend_loc = next(
            (c for c in ranked_corners if c != chosen_callout_loc), ranked_corners[-1]
        )
    else:
        chosen_legend_loc = legend_loc

    callout_artists: list[matplotlib.text.Text] = []
    if show_spearman:
        cx, cy, ha, va = _corner_coords(chosen_callout_loc)
        lines = [f"Spearman ρ = {overall_spearman['rho']:.2f}, {_format_p_value(overall_spearman['p_value'])}"]
        if show_r2:
            lines.append(f"OLS R² = {overall_ols['r2']:.2f}")
        callout_artists = add_kpi_callout(
            ax_main,
            cx,
            cy,
            lines,
            colors=pal["ink"],
            weights=["bold"] + (["normal"] if len(lines) > 1 else []),
            ha=ha,
            va=va,
            line_spacing=0.095,
        )

    legend_artist = None
    if show_legend and groups is not None and len(scatter_artists) > 1:
        base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
        legend_artist = ax_main.legend(
            loc=chosen_legend_loc,
            frameon=False,
            fontsize=max(6.5, base_fs - 1.0),
            handletextpad=0.3,
            borderaxespad=0.4,
            markerscale=0.95,
        )

    if xlabel is not None:
        ax_main.set_xlabel(xlabel, labelpad=3.0)
    if ylabel is not None:
        ax_main.set_ylabel(ylabel, labelpad=3.0)
    style_hierarchy_axes(ax_main, closed_frame=False, direction="in", palette=pal)

    # Asymmetric grouped marginal boxplots (top: horizontal, right: vertical)
    active_groups = [g for g in ordered_groups if np.any(g_fin == g)]
    m_pos = np.arange(len(active_groups), dtype=float)
    box_w = 0.56

    def _draw_marginal_boxes(target_ax: plt.Axes, is_top: bool) -> list[dict[str, Any]]:
        drawn = []
        for idx, grp in enumerate(active_groups):
            vals = x_fin[g_fin == grp] if is_top else y_fin[g_fin == grp]
            col = color_map[grp]
            q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
            iqr = float(q3 - q1)
            lo_c = vals[vals >= q1 - 1.5 * iqr]
            hi_c = vals[vals <= q3 + 1.5 * iqr]
            w_lo = float(np.min(lo_c)) if lo_c.size else float(np.min(vals))
            w_hi = float(np.max(hi_c)) if hi_c.size else float(np.max(vals))
            p = float(m_pos[idx])
            if is_top:
                target_ax.plot([w_lo, w_hi], [p, p], color=col, linewidth=0.85, zorder=2.0)
                rect = Rectangle(
                    (q1, p - box_w / 2.0),
                    max(float(q3 - q1), 1e-12),
                    box_w,
                    facecolor=col,
                    alpha=0.38,
                    edgecolor=col,
                    linewidth=0.85,
                    zorder=3.0,
                )
                target_ax.add_patch(rect)
                target_ax.plot([med, med], [p - box_w / 2.0, p + box_w / 2.0], color=col, linewidth=1.35, zorder=4.0)
            else:
                target_ax.plot([p, p], [w_lo, w_hi], color=col, linewidth=0.85, zorder=2.0)
                rect = Rectangle(
                    (p - box_w / 2.0, q1),
                    box_w,
                    max(float(q3 - q1), 1e-12),
                    facecolor=col,
                    alpha=0.38,
                    edgecolor=col,
                    linewidth=0.85,
                    zorder=3.0,
                )
                target_ax.add_patch(rect)
                target_ax.plot([p - box_w / 2.0, p + box_w / 2.0], [med, med], color=col, linewidth=1.35, zorder=4.0)
            drawn.append({"group": grp, "rect": rect, "q1": float(q1), "median": float(med), "q3": float(q3)})
        return drawn

    top_boxes = _draw_marginal_boxes(ax_top, is_top=True)
    right_boxes = _draw_marginal_boxes(ax_right, is_top=False)

    ax_top.set_ylim(-0.6, len(active_groups) - 0.4)
    ax_right.set_xlim(-0.6, len(active_groups) - 0.4)

    for m_ax in (ax_top, ax_right):
        for side in ("top", "right", "bottom", "left"):
            m_ax.spines[side].set_visible(False)
        m_ax.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labelleft=False,
        )

    handles, leg_labels = ax_main.get_legend_handles_labels()
    return {
        "axes": {"main": ax_main, "top": ax_top, "right": ax_right},
        "stats": {
            "overall_spearman": overall_spearman,
            "overall_ols": overall_ols,
            "per_group": per_group_stats,
        },
        "artists": {
            "scatters": scatter_artists,
            "fit": fit_artists,
            "callout": callout_artists,
            "legend": legend_artist,
            "top_boxes": top_boxes,
            "right_boxes": right_boxes,
        },
        "callout_loc": chosen_callout_loc,
        "legend_loc": chosen_legend_loc,
        "legend_handles": handles,
        "legend_labels": leg_labels,
    }


def plot_sidecar_benchmark_bars(
    ax_main: plt.Axes,
    ax_side: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float] | np.ndarray,
    value_fmt: str | Callable[[float], str] = "{:.1f}",
    *,
    y_positions: Sequence[float] | np.ndarray | None = None,
    bar_color: str | None = None,
    highlight_mask: Sequence[bool] | np.ndarray | None = None,
    highlight_color: str | None = None,
    bar_height: float = 0.56,
    title: str | None = None,
    xlim_pad_ratio: float = 0.48,
    value_fontsize: float | None = None,
    palette: Mapping[str, str] | None = None,
    verify_alignment: bool = True,
) -> dict[str, Any]:
    """Plot axisless muted-gray sidecar benchmark bars strictly 1:1 aligned with ``ax_main``.

    Copies ``ax_main``'s exact row y-positions and ``ylim`` so every benchmark
    bar aligns horizontally 1:1 with its corresponding row in a main dumbbell or
    categorical bar plot, while dynamically formatting right-end numeric labels.
    """
    label_list = [str(lb) for lb in labels]
    vals = np.asarray(values, dtype=float).ravel()
    n = len(label_list)
    if n == 0:
        raise ValueError("labels must be non-empty")
    if vals.size != n:
        raise ValueError(f"values length ({vals.size}) must match labels length ({n})")
    if not np.all(np.isfinite(vals)):
        raise ValueError("values must contain only finite numbers")
    if np.any(vals < 0):
        raise ValueError("sidecar benchmark values must be non-negative")

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    main_ylim = ax_main.get_ylim()
    main_yticks = np.asarray(ax_main.get_yticks(), dtype=float)
    if y_positions is not None:
        y_pos = np.asarray(y_positions, dtype=float).ravel()
        if y_pos.size != n:
            raise ValueError(f"y_positions length ({y_pos.size}) must match labels length ({n})")
    elif main_yticks.size == n:
        y_pos = main_yticks
    else:
        y_pos = np.arange(n, dtype=float)

    if highlight_mask is None:
        hmask = np.zeros(n, dtype=bool)
    else:
        hmask = np.asarray(highlight_mask, dtype=bool).ravel()
        if hmask.size != n:
            raise ValueError(f"highlight_mask length ({hmask.size}) must match labels length ({n})")

    base_col = "#CBD5E1" if bar_color is None else str(bar_color)
    hi_col = pal["l3_raw"] if highlight_color is None else str(highlight_color)
    bar_colors = [hi_col if is_hi else base_col for is_hi in hmask]

    bars = ax_side.barh(
        y_pos,
        vals,
        height=bar_height,
        color=bar_colors,
        edgecolor="none",
        zorder=2.5,
    )

    vmax = max(float(np.max(vals)), 1e-6)
    pad = vmax * 0.05
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    val_fs = max(6.5, base_fs - 1.0) if value_fontsize is None else float(value_fontsize)

    formatted: list[str] = []
    texts: list[matplotlib.text.Text] = []
    for y_i, v, is_hi in zip(y_pos, vals, hmask):
        label_str = value_fmt(float(v)) if callable(value_fmt) else str(value_fmt).format(float(v))
        formatted.append(label_str)
        t = ax_side.text(
            float(v) + pad,
            float(y_i),
            label_str,
            ha="left",
            va="center",
            fontsize=val_fs,
            fontweight="bold" if is_hi else "normal",
            color=pal["ink"] if is_hi else pal["l3_raw_text"],
            zorder=4.0,
        )
        texts.append(t)

    ax_side.set_ylim(main_ylim)
    ax_side.set_xlim(0.0, vmax * (1.0 + max(float(xlim_pad_ratio), 0.15)))

    for side in ("top", "right", "bottom", "left"):
        ax_side.spines[side].set_visible(False)
    ax_side.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )

    title_artist = None
    if title:
        title_artist = ax_side.set_title(
            str(title),
            fontsize=max(6.5, base_fs - 0.9),
            fontweight="bold",
            color=pal["l3_raw_text"],
            loc="left",
            pad=4.0,
        )

    aligned = (
        abs(ax_side.get_ylim()[0] - main_ylim[0]) < 1e-9
        and abs(ax_side.get_ylim()[1] - main_ylim[1]) < 1e-9
        and y_pos.size == n
    )
    if verify_alignment and not aligned:
        raise ValueError(
            f"Sidecar y-alignment failed: ax_main ylim={main_ylim}, ax_side ylim={ax_side.get_ylim()}"
        )

    return {
        "y_positions": y_pos,
        "ylim": ax_side.get_ylim(),
        "values": vals,
        "formatted_labels": formatted,
        "bars": bars,
        "texts": texts,
        "title": title_artist,
        "alignment_verified": aligned,
    }


def _coerce_2d_matrix(
    items: Any,
    n_rows: int,
    n_cols: int,
    *,
    by: str = "row",
    name: str = "colors",
) -> list[list[Any]]:
    if isinstance(items, str):
        return [[items for _ in range(n_cols)] for _ in range(n_rows)]
    seq = list(items)
    if seq and not isinstance(seq[0], str) and isinstance(seq[0], (list, tuple, np.ndarray)):
        mat = [list(row) for row in seq]
        if len(mat) != n_rows or any(len(row) != n_cols for row in mat):
            raise ValueError(f"{name} 2D shape must be ({n_rows}, {n_cols})")
        return mat
    if by == "row" and len(seq) == n_rows:
        return [[seq[r] for _ in range(n_cols)] for r in range(n_rows)]
    if by == "col" and len(seq) == n_cols:
        return [[seq[c] for c in range(n_cols)] for _ in range(n_rows)]
    if len(seq) == n_rows:
        return [[seq[r] for _ in range(n_cols)] for r in range(n_rows)]
    if len(seq) == n_cols:
        return [[seq[c] for c in range(n_cols)] for _ in range(n_rows)]
    raise ValueError(
        f"{name} must be a ({n_rows}, {n_cols}) 2D sequence or a 1D sequence of length {n_rows} or {n_cols}"
    )


def add_angled_matrix_legend(
    ax: plt.Axes,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    colors: Any,
    markers: Any = None,
    angle: float = 45.0,
    *,
    colors_by: str = "row",
    markers_by: str = "col",
    hollow_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
    swatch_size: float = 0.68,
    marker_size: float = 44.0,
    cell_edgecolor: str = "white",
    cell_linewidth: float = 0.7,
    title: str | None = None,
    row_fontsize: float | None = None,
    col_fontsize: float | None = None,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Render a compact M x N matrix legend with angled column headers.

    Each cell ``(r, c)`` displays either a solid/hollow colored swatch (when
    ``markers=None``) or a styled scatter marker, paired with crisp left row
    labels and ``angle``-degree rotated column headers above the top row.
    """
    r_labels = [str(x) for x in row_labels]
    c_labels = [str(x) for x in col_labels]
    m, n = len(r_labels), len(c_labels)
    if m == 0 or n == 0:
        raise ValueError("row_labels and col_labels must both be non-empty")

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    color_grid = _coerce_2d_matrix(colors, m, n, by=colors_by, name="colors")
    marker_grid = (
        None
        if markers is None
        else _coerce_2d_matrix(markers, m, n, by=markers_by, name="markers")
    )
    if hollow_mask is None:
        h_grid = [[False] * n for _ in range(m)]
    else:
        h_arr = np.asarray(hollow_mask, dtype=bool)
        if h_arr.shape != (m, n):
            raise ValueError(f"hollow_mask shape {h_arr.shape} must match ({m}, {n})")
        h_grid = h_arr.tolist()

    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    r_fs = max(6.5, base_fs - 1.1) if row_fontsize is None else float(row_fontsize)
    c_fs = max(6.5, base_fs - 1.1) if col_fontsize is None else float(col_fontsize)

    cells = []
    for r in range(m):
        y_c = float(m - 1 - r)
        for c in range(n):
            x_c = float(c)
            col = str(color_grid[r][c])
            is_hollow = bool(h_grid[r][c])
            if marker_grid is None:
                rect = Rectangle(
                    (x_c - swatch_size / 2.0, y_c - swatch_size / 2.0),
                    swatch_size,
                    swatch_size,
                    facecolor="white" if is_hollow else col,
                    edgecolor=col if is_hollow else cell_edgecolor,
                    linewidth=1.1 if is_hollow else cell_linewidth,
                    zorder=3.0,
                )
                ax.add_patch(rect)
                cells.append(rect)
            else:
                mk = str(marker_grid[r][c])
                sc = ax.scatter(
                    [x_c],
                    [y_c],
                    s=marker_size,
                    marker=mk,
                    facecolor="white" if is_hollow else col,
                    edgecolor=col if is_hollow else "white",
                    linewidths=1.05 if is_hollow else 0.45,
                    zorder=3.0,
                )
                cells.append(sc)

    row_texts = []
    for r, r_lbl in enumerate(r_labels):
        y_c = float(m - 1 - r)
        t = ax.text(
            -0.58,
            y_c,
            r_lbl,
            ha="right",
            va="center",
            fontsize=r_fs,
            color=pal["ink"],
            clip_on=False,
        )
        row_texts.append(t)

    col_texts = []
    for c, c_lbl in enumerate(c_labels):
        t = ax.text(
            float(c),
            float(m) - 0.42,
            c_lbl,
            ha="left",
            va="bottom",
            rotation=float(angle),
            rotation_mode="anchor",
            fontsize=c_fs,
            color=pal["ink"],
            clip_on=False,
        )
        col_texts.append(t)

    title_artist = None
    if title:
        title_artist = ax.text(
            -0.58,
            float(m) - 0.35,
            str(title),
            ha="right",
            va="bottom",
            fontsize=max(6.5, r_fs),
            fontweight="bold",
            color=pal["ink"],
            clip_on=False,
        )

    ax.set_xlim(-0.7, float(n) - 0.3)
    ax.set_ylim(-0.6, float(m) - 0.1)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    return {
        "shape": (m, n),
        "angle": float(angle),
        "cells": cells,
        "row_texts": row_texts,
        "col_texts": col_texts,
        "title": title_artist,
    }


def plot_axisless_decomposition_table(
    ax: plt.Axes,
    total_matrix: Sequence[Sequence[float]] | np.ndarray | pd.DataFrame,
    baseline_matrix: Sequence[Sequence[float]] | np.ndarray | pd.DataFrame,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    row_colors: str | Sequence[str],
    af_labels: Sequence[str] | str | None = None,
    *,
    af_col_label: str = "AF",
    normalize: str = "per_col",
    col_maxes: Sequence[float] | None = None,
    total_color: str | None = None,
    bar_height: float = 0.52,
    band_height_ratio: float = 0.44,
    col_gap: float = 0.24,
    row_dividers: bool = True,
    show_baseline_tick: bool = True,
    show_values: bool = False,
    value_fmt: str = "{:.1f}",
    fontsize: float | None = None,
    header_fontsize: float | None = None,
    palette: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Plot a frameless baseline decomposition table with gray total & colored amplification strips.

    Each table cell ``(r, c)`` renders a muted gray total bar ``[0, total]``
    overlaid along its bottom edge with a colored amplification strip spanning
    ``[baseline, total]``. Optionally adds a right-hand amplification factor
    column (``af_labels='auto'`` dynamically computes per-row min–max ratios).
    """
    if normalize not in {"per_col", "global"}:
        raise ValueError(f"normalize must be 'per_col' or 'global', got {normalize!r}")

    tot = np.asarray(total_matrix, dtype=float)
    base = np.asarray(baseline_matrix, dtype=float)
    if tot.ndim != 2 or base.ndim != 2 or tot.shape != base.shape:
        raise ValueError(
            f"total_matrix {tot.shape} and baseline_matrix {base.shape} must be 2D arrays of identical shape"
        )
    n_rows, n_cols = tot.shape
    if n_rows == 0 or n_cols == 0:
        raise ValueError("total_matrix and baseline_matrix must be non-empty")
    if not (np.all(np.isfinite(tot)) and np.all(np.isfinite(base))):
        raise ValueError("total_matrix and baseline_matrix must contain only finite values")
    if np.any(tot < 0) or np.any(base < 0):
        raise ValueError("total_matrix and baseline_matrix must contain non-negative values")

    r_labels = [str(x) for x in row_labels]
    c_labels = [str(x) for x in col_labels]
    if len(r_labels) != n_rows:
        raise ValueError(f"row_labels length ({len(r_labels)}) must match matrix rows ({n_rows})")
    if len(c_labels) != n_cols:
        raise ValueError(f"col_labels length ({len(c_labels)}) must match matrix cols ({n_cols})")

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)
    r_colors = _normalize_color_seq(row_colors, n_rows, pal, "row_colors")
    tot_col = "#D6DDE3" if total_color is None else str(total_color)

    # Dynamic amplification factor matrix (total / baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        af_matrix = np.where(base > 1e-12, tot / base, np.nan)

    af_summary: list[str] = []
    if af_labels == "auto":
        for r in range(n_rows):
            valid = af_matrix[r, np.isfinite(af_matrix[r])]
            if valid.size == 0:
                af_summary.append("—")
            elif float(np.max(valid) - np.min(valid)) < 0.05:
                af_summary.append(f"{float(np.mean(valid)):.1f}×")
            else:
                af_summary.append(f"{float(np.min(valid)):.1f}–{float(np.max(valid)):.1f}×")
    elif af_labels is not None:
        af_summary = [str(x) for x in af_labels]
        if len(af_summary) != n_rows:
            raise ValueError(f"af_labels length ({len(af_summary)}) must match matrix rows ({n_rows})")

    if col_maxes is not None:
        scales = np.asarray(col_maxes, dtype=float).ravel()
        if scales.size != n_cols or np.any(scales <= 0):
            raise ValueError("col_maxes must have length n_cols with strictly positive entries")
    elif normalize == "global":
        gmax = max(float(np.max(np.maximum(tot, base))), 1e-6)
        scales = np.full(n_cols, gmax, dtype=float)
    else:
        scales = np.maximum(np.max(np.maximum(tot, base), axis=0), 1e-6)

    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    txt_fs = max(6.5, base_fs - 0.9) if fontsize is None else float(fontsize)
    hdr_fs = max(6.5, base_fs - 0.8) if header_fontsize is None else float(header_fontsize)

    col_step = 1.0 + float(col_gap)
    band_h = bar_height * float(band_height_ratio)
    total_patches = []
    amp_patches = []
    value_texts = []
    row_texts = []
    col_texts = []
    af_texts = []

    for r in range(n_rows):
        y_c = float(n_rows - 1 - r)
        y_bot = y_c - bar_height / 2.0
        r_txt = ax.text(
            -0.16,
            y_c,
            r_labels[r],
            ha="right",
            va="center",
            fontsize=txt_fs,
            fontweight="bold",
            color=pal["ink"],
            clip_on=False,
        )
        row_texts.append(r_txt)

        if row_dividers and r < n_rows - 1:
            right_edge = n_cols * col_step - col_gap + (0.95 if af_summary else 0.05)
            ax.plot(
                [-0.08, right_edge],
                [y_c - 0.5, y_c - 0.5],
                color="#E5E9EE",
                linewidth=0.55,
                zorder=1.0,
            )

        for c in range(n_cols):
            x0 = c * col_step
            t_norm = float(tot[r, c] / scales[c])
            b_norm = float(base[r, c] / scales[c])
            # Baseline left guide
            ax.plot([x0, x0], [y_bot, y_bot + bar_height], color=pal["l3_divider"], linewidth=0.55, zorder=1.5)

            # Gray total bar [0, total]
            tot_rect = Rectangle(
                (x0, y_bot),
                t_norm,
                bar_height,
                facecolor=tot_col,
                edgecolor="none",
                zorder=2.0,
            )
            ax.add_patch(tot_rect)
            total_patches.append(tot_rect)

            # Colored amplification bottom strip [baseline, total]
            amp_start = min(b_norm, t_norm)
            amp_w = max(t_norm - b_norm, 0.0)
            if amp_w > 0:
                amp_rect = Rectangle(
                    (x0 + amp_start, y_bot),
                    amp_w,
                    band_h,
                    facecolor=r_colors[r],
                    edgecolor="none",
                    zorder=3.0,
                )
                ax.add_patch(amp_rect)
                amp_patches.append(amp_rect)

            if show_baseline_tick and b_norm > 0:
                ax.plot(
                    [x0 + b_norm, x0 + b_norm],
                    [y_bot, y_bot + bar_height],
                    color=pal["l3_raw_text"],
                    linewidth=0.70,
                    linestyle="-",
                    zorder=3.5,
                )

            if show_values:
                vt = ax.text(
                    x0 + max(t_norm, b_norm) + 0.03,
                    y_c + 0.04,
                    value_fmt.format(float(tot[r, c])),
                    ha="left",
                    va="center",
                    fontsize=max(6.0, txt_fs - 0.7),
                    color=pal["l3_raw_text"],
                    zorder=4.0,
                )
                value_texts.append(vt)

        if af_summary:
            af_x = n_cols * col_step + 0.08
            af_t = ax.text(
                af_x,
                y_c,
                af_summary[r],
                ha="left",
                va="center",
                fontsize=txt_fs,
                fontweight="bold",
                color=r_colors[r],
                clip_on=False,
            )
            af_texts.append(af_t)

    header_y = float(n_rows) - 0.34
    for c, c_lbl in enumerate(c_labels):
        ct = ax.text(
            c * col_step,
            header_y,
            c_lbl,
            ha="left",
            va="bottom",
            fontsize=hdr_fs,
            fontweight="bold",
            color=pal["ink"],
            clip_on=False,
        )
        col_texts.append(ct)

    if af_summary:
        af_hdr = ax.text(
            n_cols * col_step + 0.08,
            header_y,
            str(af_col_label),
            ha="left",
            va="bottom",
            fontsize=hdr_fs,
            fontweight="bold",
            color=pal["ink"],
            clip_on=False,
        )
        col_texts.append(af_hdr)

    x_right = n_cols * col_step - col_gap + (0.95 if af_summary else 0.12)
    ax.set_xlim(-0.22, x_right)
    ax.set_ylim(-0.55, float(n_rows) - 0.05)
    ax.axis("off")

    return {
        "shape": (n_rows, n_cols),
        "scales": scales,
        "amplification_factors": af_matrix,
        "af_summary": af_summary,
        "total_patches": total_patches,
        "amp_patches": amp_patches,
        "row_texts": row_texts,
        "col_texts": col_texts,
        "af_texts": af_texts,
        "value_texts": value_texts,
    }


# ---------------------------------------------------------------------------
# Stage-1 -> Stage-2 SVG Data-Panel Handoff & Tamper-Evident Verification
# ---------------------------------------------------------------------------


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


_SAFE_ROOT_TRANSFORM_RE = re.compile(
    r"^\s*(?:"
    r"translate\(\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[\s,]+[+-]?(?:\d+(?:\.\d+)?|\.\d+))?\s*\)"
    r"|scale\(\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*,\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?\s*\)"
    r")(?:\s+(?:"
    r"translate\(\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[\s,]+[+-]?(?:\d+(?:\.\d+)?|\.\d+))?\s*\)"
    r"|scale\(\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*,\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?\s*\)"
    r"))*\s*$"
)


def _is_rigid_uniform_transform(transform_str: str) -> bool:
    """Return True iff transform consists solely of translations and uniform scales."""
    if not transform_str or not transform_str.strip():
        return True
    if not _SAFE_ROOT_TRANSFORM_RE.match(transform_str):
        return False
    for m in re.finditer(
        r"scale\(\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*,\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?\s*\)",
        transform_str,
    ):
        sx = float(m.group(1))
        sy = sx if m.group(2) is None else float(m.group(2))
        if sx <= 0 or sy <= 0 or abs(sx - sy) > 1e-6:
            return False
    return True


def _canonicalize_svg_element(elem: ET.Element, *, ignore_root_wrapper_attrs: bool = True) -> str:
    """Serialize an SVG subtree into a whitespace- and prefix-normalized canonical string."""
    parts: list[str] = []

    def _visit(node: ET.Element, inside_text: bool, is_root: bool) -> None:
        tag = _local_tag(node.tag)
        raw_attrs = []
        for k, v in node.attrib.items():
            lk = _local_tag(k) if k.startswith("{") else k
            if is_root and ignore_root_wrapper_attrs and lk in {"data-locked", "transform"}:
                continue
            raw_attrs.append((lk, v))
        attrs = sorted(raw_attrs)
        attr_str = "".join(f' {k}="{v}"' for k, v in attrs)
        parts.append(f"<{tag}{attr_str}>")
        is_text_node = inside_text or tag in {"text", "tspan"}
        if node.text is not None:
            text_val = node.text if is_text_node else node.text.strip()
            if text_val:
                parts.append(text_val)
        for child in node:
            _visit(child, is_text_node, False)
            if child.tail is not None:
                tail_val = child.tail if is_text_node else child.tail.strip()
                if tail_val:
                    parts.append(tail_val)
        parts.append(f"</{tag}>")

    _visit(elem, False, True)
    return "".join(parts)


def _extract_group_fingerprint(group_elem: ET.Element) -> dict[str, Any]:
    """Compute canonical XML, geometry, text, and numeric fingerprints for a locked <g>."""
    canonical_xml = _canonicalize_svg_element(group_elem)
    data_layer_sha256 = hashlib.sha256(canonical_xml.encode("utf-8")).hexdigest()

    text_values: list[str] = []
    numeric_values: list[str] = []
    geom_records: list[str] = []
    elem_counts: dict[str, int] = {}

    for node in group_elem.iter():
        tag = _local_tag(node.tag)
        elem_counts[tag] = elem_counts.get(tag, 0) + 1
        if tag == "text":
            full_text = "".join(node.itertext()).strip()
            if full_text:
                text_values.append(full_text)
                numeric_values.extend(_NUMBER_TOKEN_RE.findall(full_text))
        if tag in _GEOM_TAGS:
            g_attrs = []
            for k, v in sorted(node.attrib.items()):
                lk = _local_tag(k) if k.startswith("{") else k
                if lk in _GEOM_ATTRS or lk in {"style", "fill", "stroke", "stroke-width"}:
                    g_attrs.append(f"{lk}={v}")
            geom_records.append(f"{tag}:{'|'.join(g_attrs)}")

    text_sha256 = hashlib.sha256(
        json.dumps(text_values, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    numeric_sha256 = hashlib.sha256(
        json.dumps(numeric_values, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    geometry_sha256 = hashlib.sha256(
        "\n".join(geom_records).encode("utf-8")
    ).hexdigest()

    return {
        "data_layer_sha256": data_layer_sha256,
        "geometry_sha256": geometry_sha256,
        "text_sha256": text_sha256,
        "numeric_sha256": numeric_sha256,
        "text_values": text_values,
        "numeric_values": numeric_values,
        "element_counts": dict(sorted(elem_counts.items())),
    }


def _find_groups_by_id(root: ET.Element, target_id: str) -> list[ET.Element]:
    found: list[ET.Element] = []
    for node in root.iter():
        if _local_tag(node.tag) == "g" and node.attrib.get("id") == target_id:
            found.append(node)
    return found


def _atomic_write_text(path: Path, content: str, *, overwrite: bool) -> Path:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


_CHEM_SUB_MAP = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_CHEM_SUP_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_CHEM_EXACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\$\s*(?:\\mathrm\{)?CO_2\}?\s*\$"), "CO₂"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?CH_4\}?\s*\$"), "CH₄"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?N_2O\}?\s*\$"), "N₂O"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?H_2O\}?\s*\$"), "H₂O"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?O_2\}?\s*\$"), "O₂"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?O_3\}?\s*\$"), "O₃"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?N_2\}?\s*\$"), "N₂"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?GWP_\{100\}\}?\s*\$"), "GWP₁₀₀"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?yr\^\{-1\}\}?\s*\$"), "yr⁻¹"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?ha\^\{-1\}\}?\s*\$"), "ha⁻¹"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?m\^\{-2\}\}?\s*\$"), "m⁻²"),
    (re.compile(r"\$\s*(?:\\mathrm\{)?m\^\{-3\}\}?\s*\$"), "m⁻³"),
)
_MATH_SPAN_RE = re.compile(r"\$([^$]+)\$")


def normalize_chem_label(text: str) -> str:
    """Convert common Matplotlib LaTeX mathtext chemical/unit labels into clean Unicode.

    Prevents Matplotlib ``svg.fonttype='none'`` from falling back to DejaVu/CM math fonts
    or splitting strings such as ``$CO_2$``, ``$CH_4$``, ``$N_2O$``, ``$GWP_{100}$``, and
    ``$yr^{-1}$`` across multiple fragmented ``<text>`` nodes. Complex LaTeX expressions
    containing unsupported commands (e.g., ``\\frac``, ``\\int``) are returned unchanged.
    """
    if not text or "$" not in text:
        return str(text)

    out = str(text)
    for pat, repl in _CHEM_EXACT_PATTERNS:
        out = pat.sub(repl, out)

    def _convert_math_span(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return match.group(0)
        # Leave complex math commands untouched
        if re.search(r"\\(?:frac|sqrt|sum|int|prod|left|right|begin|end|overline|hat|vec|bar)\b", inner):
            return match.group(0)
        s = re.sub(r"\\(?:mathrm|text|mathit)\{([^{}]+)\}", r"\1", inner)
        s = s.replace(r"^\circ", "°").replace(r"\circ", "°")
        s = s.replace(r"\pm", "±").replace(r"\times", "×").replace(r"\cdot", "·")
        s = s.replace(r"\mu", "µ").replace(r"\delta", "δ").replace(r"\Delta", "Δ")
        s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\ ", " ")
        # Replace _{...} / _x and ^{...} / ^x when all inner chars map cleanly
        failed = False

        def _sub_braced(m: re.Match[str]) -> str:
            nonlocal failed
            tok = m.group(1)
            if all(ch in "0123456789+-=()" for ch in tok):
                return tok.translate(_CHEM_SUB_MAP)
            failed = True
            return m.group(0)

        def _sup_braced(m: re.Match[str]) -> str:
            nonlocal failed
            tok = m.group(1)
            if all(ch in "0123456789+-=()ni" for ch in tok):
                return tok.translate(_CHEM_SUP_MAP)
            failed = True
            return m.group(0)

        s = re.sub(r"_\{([^{}]+)\}", _sub_braced, s)
        s = re.sub(r"\^\{([^{}]+)\}", _sup_braced, s)
        s = re.sub(r"_([0-9+-])", lambda m: m.group(1).translate(_CHEM_SUB_MAP), s)
        s = re.sub(r"\^([0-9+-n])", lambda m: m.group(1).translate(_CHEM_SUP_MAP), s)
        if failed or "\\" in s or "_" in s or "^" in s or "{" in s or "}" in s:
            return match.group(0)
        return s

    return _MATH_SPAN_RE.sub(_convert_math_span, out)


def export_svg_data_panel(
    fig: plt.Figure,
    svg_path: str | Path,
    panel_ids: Mapping[str, plt.Axes] | Sequence[str] | None = None,
    anchors: Mapping[str, Any] | None = None,
    manifest_path: str | Path | None = None,
    *,
    overwrite: bool = True,
    hashsalt: str = "easyplot-stage1-v1",
    transparent: bool = True,
) -> dict[str, Any]:
    """Export a Stage-1 vector data panel SVG (``svg.fonttype='none'``) and manifest.

    Assigns deterministic ``locked-data-*`` SVG group IDs to target Axes, saves
    the figure atomically with editable ``<text>`` elements, computes physical
    mm and SVG pt bounding boxes and anchors, and writes a tamper-evident
    ``.manifest.json`` containing canonical data-layer, geometry, and numeric
    text SHA256 hashes for Stage-2 verification.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered Matplotlib figure.
    svg_path : str or Path
        Destination ``.svg`` file path.
    panel_ids : mapping {id: Axes} or sequence of str, optional
        Logical panel identifiers mapped to figure axes. Automatically prefixed
        with ``"locked-data-"`` unless already prefixed. If omitted, every axes
        in ``fig.axes`` receives ``locked-data-axes-{i}``.
    anchors : mapping {name: (x_mm, y_mm) or (ax, x_data, y_data)}, optional
        Named handoff anchor coordinates recorded in both mm and SVG pt
        (top-left origin) for Stage-2 leader arrows/icons.
    manifest_path : str or Path, optional
        Destination ``.manifest.json`` path (defaults to ``svg_path`` with
        ``.manifest.json`` suffix).
    """
    svg_file = Path(svg_path)
    if svg_file.suffix.lower() != ".svg":
        raise ValueError(f"svg_path must end with '.svg', got {svg_file!s}")
    if svg_file.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing SVG: {svg_file}")

    man_file = (
        Path(manifest_path)
        if manifest_path is not None
        else svg_file.with_suffix(".manifest.json")
    )
    if man_file.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest: {man_file}")

    # Resolve target axes -> locked gid mapping
    gid_to_ax: dict[str, plt.Axes] = {}
    if panel_ids is None:
        for idx, ax in enumerate(fig.axes):
            existing = ax.get_gid()
            gid = (
                existing
                if (existing and existing.startswith("locked-data-"))
                else f"locked-data-axes-{idx}"
            )
            gid_to_ax[gid] = ax
    elif isinstance(panel_ids, Mapping):
        for raw_id, ax in panel_ids.items():
            pid = str(raw_id).strip()
            if not pid:
                raise ValueError("panel_ids keys must be non-empty strings")
            gid = pid if pid.startswith("locked-data-") else f"locked-data-{pid}"
            gid_to_ax[gid] = ax
    else:
        pid_list = [str(x).strip() for x in panel_ids]
        if len(pid_list) > len(fig.axes):
            raise ValueError(
                f"panel_ids length ({len(pid_list)}) exceeds fig.axes count ({len(fig.axes)})"
            )
        for pid, ax in zip(pid_list, fig.axes):
            if not pid:
                raise ValueError("panel_ids entries must be non-empty strings")
            gid = pid if pid.startswith("locked-data-") else f"locked-data-{pid}"
            gid_to_ax[gid] = ax

    if not gid_to_ax:
        raise ValueError("Figure contains no axes to export as locked data panels")

    w_in, h_in = fig.get_size_inches()
    width_mm = float(w_in * 25.4)
    height_mm = float(h_in * 25.4)
    width_pt = float(w_in * 72.0)
    height_pt = float(h_in * 72.0)

    # Save and restore original gids and figure patch style around SVG serialization
    prior_gids = {ax: ax.get_gid() for ax in gid_to_ax.values()}
    prior_fig_alpha = fig.patch.get_alpha()
    prior_fig_facecolor = fig.patch.get_facecolor()
    svg_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{svg_file.stem}-", suffix=".svg", dir=svg_file.parent)
    os.close(fd)
    tmp_svg = Path(tmp_name)

    try:
        for gid, ax in gid_to_ax.items():
            ax.set_gid(gid)

        if transparent:
            fig.patch.set_alpha(0.0)
            fig.patch.set_facecolor("none")

        fig.canvas.draw()
        with matplotlib.rc_context(
            {
                "svg.fonttype": "none",
                "svg.hashsalt": str(hashsalt),
                "savefig.bbox": None,
            }
        ):
            fig.savefig(
                tmp_svg,
                format="svg",
                facecolor="none" if transparent else "white",
                edgecolor="none" if transparent else "white",
                transparent=bool(transparent),
                bbox_inches=None,
            )

        # Compute exact per-gid bounding boxes (top-left origin in mm & pt)
        gid_bboxes: dict[str, dict[str, Any]] = {}
        for gid, ax in gid_to_ax.items():
            box = ax.get_position()  # figure fraction, bottom-left origin
            x_mm = float(box.x0 * width_mm)
            y_mm = float((1.0 - box.y1) * height_mm)
            bw_mm = float(box.width * width_mm)
            bh_mm = float(box.height * height_mm)
            x_pt = float(box.x0 * width_pt)
            y_pt = float((1.0 - box.y1) * height_pt)
            bw_pt = float(box.width * width_pt)
            bh_pt = float(box.height * height_pt)
            gid_bboxes[gid] = {
                "bbox_mm": {
                    "x": round(x_mm, 4),
                    "y": round(y_mm, 4),
                    "width": round(bw_mm, 4),
                    "height": round(bh_mm, 4),
                },
                "bbox_pt": {
                    "x": round(x_pt, 4),
                    "y": round(y_pt, 4),
                    "width": round(bw_pt, 4),
                    "height": round(bh_pt, 4),
                },
                "panel_anchors_mm": {
                    "top_left": [round(x_mm, 4), round(y_mm, 4)],
                    "top_right": [round(x_mm + bw_mm, 4), round(y_mm, 4)],
                    "bottom_left": [round(x_mm, 4), round(y_mm + bh_mm, 4)],
                    "bottom_right": [round(x_mm + bw_mm, 4), round(y_mm + bh_mm, 4)],
                    "center": [round(x_mm + bw_mm / 2.0, 4), round(y_mm + bh_mm / 2.0, 4)],
                },
            }

        # Resolve user-supplied named anchors
        resolved_anchors: dict[str, dict[str, float | str]] = {}
        if anchors:
            inv_fig = fig.transFigure.inverted()
            for a_name, a_spec in anchors.items():
                key = str(a_name)
                if isinstance(a_spec, (tuple, list)) and len(a_spec) == 3 and isinstance(a_spec[0], plt.Axes):
                    a_ax, dx, dy = a_spec
                    disp_xy = a_ax.transData.transform((float(dx), float(dy)))
                    fx, fy = inv_fig.transform(disp_xy)
                    ax_mm = float(fx * width_mm)
                    ay_mm = float((1.0 - fy) * height_mm)
                    source_kind = "data"
                elif isinstance(a_spec, (tuple, list)) and len(a_spec) == 2:
                    ax_mm = float(a_spec[0])
                    ay_mm = float(a_spec[1])
                    source_kind = "mm"
                else:
                    raise ValueError(
                        f"Anchor {key!r} must be (x_mm, y_mm) or (ax, x_data, y_data)"
                    )
                resolved_anchors[key] = {
                    "x_mm": round(ax_mm, 4),
                    "y_mm": round(ay_mm, 4),
                    "x_pt": round(ax_mm * 72.0 / 25.4, 4),
                    "y_pt": round(ay_mm * 72.0 / 25.4, 4),
                    "source": source_kind,
                }

        os.replace(tmp_svg, svg_file)
    finally:
        for ax, prev_gid in prior_gids.items():
            ax.set_gid(prev_gid)
        fig.patch.set_facecolor(prior_fig_facecolor)
        fig.patch.set_alpha(prior_fig_alpha)
        if tmp_svg.exists():
            tmp_svg.unlink()

    # Parse written SVG and build tamper-evident fingerprints
    svg_text = svg_file.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    locked_groups: dict[str, dict[str, Any]] = {}
    agg_hasher = hashlib.sha256()

    for gid in gid_to_ax:
        matches = _find_groups_by_id(root, gid)
        if len(matches) != 1:
            raise SVGIntegrityError(
                f"Expected exactly 1 SVG <g id={gid!r}> in Stage-1 export, found {len(matches)}"
            )
        fp = _extract_group_fingerprint(matches[0])
        locked_groups[gid] = {
            **gid_bboxes[gid],
            **fp,
        }
        agg_hasher.update(f"{gid}:{fp['data_layer_sha256']}\n".encode("utf-8"))

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "module_version": EASYPLOT_COMPOSITE_VERSION,
        "svg_fonttype": "none",
        "transparent": bool(transparent),
        "svg_path": str(svg_file.resolve()),
        "manifest_path": str(man_file.resolve()),
        "viewBox": root.attrib.get("viewBox", ""),
        "physical_size_mm": {
            "width": round(width_mm, 4),
            "height": round(height_mm, 4),
        },
        "physical_size_pt": {
            "width": round(width_pt, 4),
            "height": round(height_pt, 4),
        },
        "stage1_file_sha256": hashlib.sha256(svg_text.encode("utf-8")).hexdigest(),
        "all_locked_sha256": agg_hasher.hexdigest(),
        "integrity": {
            "stage1_file_sha256": hashlib.sha256(svg_text.encode("utf-8")).hexdigest(),
            "all_locked_sha256": agg_hasher.hexdigest(),
            "locked_group_ids": list(locked_groups.keys()),
        },
        "panels": {
            gid: {
                "bbox_mm": info["bbox_mm"],
                "bbox_pt": info["bbox_pt"],
                "element_counts": info["element_counts"],
            }
            for gid, info in locked_groups.items()
        },
        "locked_groups": locked_groups,
        "anchors": resolved_anchors,
    }

    _atomic_write_text(man_file, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", overwrite=overwrite)
    return manifest


def verify_locked_svg_integrity(
    stage1_manifest: str | Path | Mapping[str, Any],
    stage2_svg_path: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify that Stage-2 SVG preserved every Stage-1 locked data group verbatim.

    Checks that every ``locked-data-*`` group recorded in ``stage1_manifest``
    still exists exactly once in ``stage2_svg_path`` with identical text tokens,
    numeric values, graphical primitive geometry hash, and canonical XML
    SHA256. Stage-2 annotations, icons, arrows, or outer wrapper transforms
    outside the locked ``<g>`` elements are freely permitted.

    Raises ``SVGIntegrityError`` (subclass of ``ValueError``) when
    ``strict=True`` and any tampering or missing group is detected.
    """
    if isinstance(stage1_manifest, (str, Path)):
        man_path = Path(stage1_manifest)
        if not man_path.exists():
            raise FileNotFoundError(f"Stage-1 manifest not found: {man_path}")
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    elif isinstance(stage1_manifest, Mapping):
        manifest = dict(stage1_manifest)
    else:
        raise TypeError("stage1_manifest must be a manifest file path or mapping")

    stage2_path = Path(stage2_svg_path)
    if not stage2_path.exists():
        raise FileNotFoundError(f"Stage-2 SVG not found: {stage2_path}")

    locked_spec = manifest.get("locked_groups")
    if not isinstance(locked_spec, Mapping) or not locked_spec:
        raise ValueError("stage1_manifest does not contain a non-empty 'locked_groups' section")

    root = ET.fromstring(stage2_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    verified_groups: list[str] = []
    group_reports: dict[str, dict[str, Any]] = {}
    agg_hasher = hashlib.sha256()

    for gid, expected in locked_spec.items():
        matches = _find_groups_by_id(root, gid)
        if len(matches) == 0:
            errors.append(f"Missing locked group {gid!r} in Stage-2 SVG")
            group_reports[gid] = {"passed": False, "reason": "missing"}
            continue
        if len(matches) > 1:
            errors.append(f"Duplicate locked group {gid!r} ({len(matches)} occurrences) in Stage-2 SVG")
            group_reports[gid] = {"passed": False, "reason": "duplicate"}
            continue

        group_node = matches[0]
        actual = _extract_group_fingerprint(group_node)
        g_errors: list[str] = []

        root_transform = group_node.attrib.get("transform", "")
        if root_transform and not _is_rigid_uniform_transform(root_transform):
            g_errors.append(
                f"non-uniform or unsupported transform on locked group {gid!r}: {root_transform!r}"
            )

        exp_texts = expected.get("text_values", [])
        act_texts = actual["text_values"]
        if act_texts != exp_texts:
            diff_hint = _describe_sequence_diff(exp_texts, act_texts)
            g_errors.append(f"text tampering in {gid!r}: {diff_hint}")

        exp_nums = expected.get("numeric_values", [])
        act_nums = actual["numeric_values"]
        if act_nums != exp_nums:
            diff_hint = _describe_sequence_diff(exp_nums, act_nums)
            g_errors.append(f"numeric tampering in {gid!r}: {diff_hint}")

        if actual["geometry_sha256"] != expected.get("geometry_sha256"):
            g_errors.append(
                f"geometry tampering in {gid!r}: expected {expected.get('geometry_sha256')[:12]}, "
                f"got {actual['geometry_sha256'][:12]}"
            )

        if actual["data_layer_sha256"] != expected.get("data_layer_sha256"):
            g_errors.append(
                f"data-layer SHA256 mismatch in {gid!r}: expected {expected.get('data_layer_sha256')[:12]}, "
                f"got {actual['data_layer_sha256'][:12]}"
            )

        agg_hasher.update(f"{gid}:{actual['data_layer_sha256']}\n".encode("utf-8"))
        if g_errors:
            errors.extend(g_errors)
            group_reports[gid] = {"passed": False, "errors": g_errors}
        else:
            verified_groups.append(gid)
            group_reports[gid] = {
                "passed": True,
                "data_layer_sha256": actual["data_layer_sha256"],
                "n_texts": len(act_texts),
                "n_numerics": len(act_nums),
            }

    expected_agg = manifest.get("all_locked_sha256")
    actual_agg = agg_hasher.hexdigest()
    if not errors and expected_agg and actual_agg != expected_agg:
        errors.append(
            f"Aggregate locked-layer SHA256 mismatch: expected {expected_agg[:12]}, got {actual_agg[:12]}"
        )

    report = {
        "passed": len(errors) == 0,
        "stage1_svg": manifest.get("svg_path"),
        "stage2_svg": str(stage2_path.resolve()),
        "verified_groups": verified_groups,
        "group_reports": group_reports,
        "all_locked_sha256": actual_agg,
        "errors": errors,
    }
    if strict and errors:
        raise SVGIntegrityError("Stage-2 SVG integrity verification failed: " + "; ".join(errors))
    return report


def _describe_sequence_diff(expected: Sequence[str], actual: Sequence[str]) -> str:
    for idx, (e, a) in enumerate(zip(expected, actual)):
        if e != a:
            return f"index {idx} expected {e!r}, found {a!r}"
    if len(expected) != len(actual):
        return f"length mismatch (expected {len(expected)}, found {len(actual)})"
    return "content mismatch"


__all__ = [
    "EASYPLOT_COMPOSITE_VERSION",
    "SVGIntegrityError",
    "plot_raincloud",
    "plot_offset_waterfall_bars",
    "plot_asymmetric_butterfly_bars",
    "plot_scatter_asymmetric_marginals",
    "plot_sidecar_benchmark_bars",
    "add_angled_matrix_legend",
    "plot_axisless_decomposition_table",
    "normalize_chem_label",
    "export_svg_data_panel",
    "verify_locked_svg_integrity",
]
