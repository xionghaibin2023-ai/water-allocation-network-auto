"""EasyPlot Nature-grade visual hierarchy primitives for Python/Matplotlib.

This standalone, low-coupling module complements ``easyplot_py.py`` without
modifying it. It implements the three-tier visual-strength grammar (L3 receding
baselines, L2 low-luminance high-saturation protagonists, L1 scarce focal
accents), WCAG contrast verification, borderless KPI micro-callouts, panel
headers with subtitles off by default, and four high-frequency composite
primitives for asymmetric spatial-plus-statistical scientific plates.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.colors as mcolors
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd


EASYPLOT_HIERARCHY_VERSION = "0.1.0-py"

# Default three-tier visual hierarchy palette ("teal_navy").
# - L3: receding cool grays, low-alpha density layers, subtle reference guides.
# - L2: low-luminance, high-saturation protagonists (deep teal & deep navy).
# - L1: scarce focal accents (dark crimson & WCAG-verified dark burnt orange).
# Note: #A85A17 (contrast 5.07:1 on white) is a WCAG AA-compliant deep burnt
# orange slightly darkened from #B5651D (4.34:1) so all L2/L1 tones strictly
# clear >= 4.5:1 on white while staying visually faithful to dark ochre-orange.
NATURE_HIERARCHY_PALETTE: dict[str, str] = {
    # Structural ink and spines
    "ink": "#1F2429",
    "frame": "#2E353B",
    # L3 receding baselines & context
    "l3_raw": "#858E96",
    "l3_raw_text": "#6E7780",
    "l3_raw_cloud": "#B8C0C8",
    "l3_raw_fill": "#DFE4E9",
    "l3_coreg_cloud": "#8FB3C9",
    "l3_coreg_spaghetti": "#94C1BA",
    "l3_connector": "#AAB4BE",
    "l3_ref_line": "#7E8FA6",
    "l3_zero_cross": "#C5D2DD",
    "l3_divider": "#CFD8DC",
    "group_band": "#EDF6F5",
    # L2 primary protagonists (low luminance, high saturation)
    "primary_teal": "#1F6F66",
    "primary_navy": "#1E4B6E",
    # L1 scarce focal accents
    "accent_crimson": "#9E2A2B",
    "accent_orange": "#A85A17",
    # Restrained semantic spatial overlays
    "map_lake_fill": "#CBD5E1",
    "map_lake_edge": "#8A9BB0",
    "map_slope_edge": "#5E3C99",
    "map_glacier_edge": "#9A5B25",
    "map_glacier_badge": "#9E5E2A",
    "white": "#FFFFFF",
}

_HIERARCHY_THEMES: dict[str, dict[str, str]] = {
    "teal_navy": dict(NATURE_HIERARCHY_PALETTE),
    "forest_slate": {
        **NATURE_HIERARCHY_PALETTE,
        "primary_teal": "#1E5E3B",
        "primary_navy": "#2B4666",
        "l3_coreg_cloud": "#8FA9C4",
        "l3_coreg_spaghetti": "#92BCA3",
        "group_band": "#EEF6F1",
        "accent_crimson": "#9E2A2B",
        "accent_orange": "#A85A17",
    },
    "plum_teal": {
        **NATURE_HIERARCHY_PALETTE,
        "primary_teal": "#1F6F66",
        "primary_navy": "#592E5A",
        "l3_coreg_cloud": "#B79BB8",
        "l3_coreg_spaghetti": "#94C1BA",
        "group_band": "#F4EFF5",
        "accent_crimson": "#9E2A2B",
        "accent_orange": "#A85A17",
    },
}

_DARK_DIVERGING_STOPS: tuple[str, ...] = (
    "#541A23",
    "#8E323B",
    "#C8736B",
    "#F5F5F4",
    "#6B92B3",
    "#2E5474",
    "#1B3147",
)


def get_hierarchy_palette(theme: str = "teal_navy") -> dict[str, str]:
    """Return a fresh semantic color dictionary for the named hierarchy theme.

    Supported themes: ``"teal_navy"`` (default), ``"forest_slate"``, and
    ``"plum_teal"``.
    """
    if theme not in _HIERARCHY_THEMES:
        supported = ", ".join(sorted(_HIERARCHY_THEMES))
        raise ValueError(f"Unknown hierarchy theme {theme!r}; choose from: {supported}")
    return dict(_HIERARCHY_THEMES[theme])


def make_dark_diverging_cmap(
    name: str = "nature_dark_diverging",
    colors: Sequence[str] | None = None,
    N: int = 256,
) -> mcolors.LinearSegmentedColormap:
    """Build a restrained low-luminance diverging colormap harmonized with L2/L1.

    Transitions from deep wine-burgundy (negative) through soft near-white
    (neutral zero) to deep slate-navy (positive), maintaining balanced print
    and grayscale legibility without neon glare.
    """
    if N < 3:
        raise ValueError("N must be at least 3")
    stops = list(colors) if colors is not None else list(_DARK_DIVERGING_STOPS)
    if len(stops) < 3:
        raise ValueError("Diverging colormap requires at least 3 color stops")
    return mcolors.LinearSegmentedColormap.from_list(name, stops, N=N)


def relative_luminance(color: str | Sequence[float]) -> float:
    """Compute WCAG 2.1 relative luminance in ``[0, 1]`` for any Matplotlib color."""
    r, g, b = mcolors.to_rgb(color)

    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    return float(0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b))


def contrast_ratio(color_a: str | Sequence[float], color_b: str | Sequence[float] = "#FFFFFF") -> float:
    """Compute WCAG 2.1 contrast ratio in ``[1, 21]`` between two colors."""
    lum_a = relative_luminance(color_a)
    lum_b = relative_luminance(color_b)
    lighter = max(lum_a, lum_b)
    darker = min(lum_a, lum_b)
    return float((lighter + 0.05) / (darker + 0.05))


def assert_hierarchy_contrast(
    palette: Mapping[str, str] | None = None,
    *,
    min_contrast: float = 4.5,
    min_luminance_gap: float = 0.06,
    background: str = "#FFFFFF",
    l2_keys: Sequence[str] = ("primary_teal", "primary_navy"),
    l1_keys: Sequence[str] = ("accent_crimson", "accent_orange"),
    l3_key: str = "l3_raw",
) -> dict[str, object]:
    """Validate that L2/L1 tones achieve >= 4.5:1 on white and are clearly darker than L3.

    Raises ``ValueError`` with concrete diagnostics if any foreground color fails
    WCAG contrast or lacks sufficient luminance separation from the L3 baseline.
    """
    pal = dict(NATURE_HIERARCHY_PALETTE if palette is None else palette)
    required = list(dict.fromkeys([*l2_keys, *l1_keys, l3_key]))
    missing = [key for key in required if key not in pal]
    if missing:
        raise ValueError(f"Palette is missing required hierarchy key(s): {', '.join(missing)}")

    bg_lum = relative_luminance(background)
    l3_color = pal[l3_key]
    l3_lum = relative_luminance(l3_color)
    if l3_lum >= bg_lum:
        raise ValueError(
            f"L3 baseline {l3_key}={l3_color!r} (L={l3_lum:.4f}) must be darker than "
            f"background {background!r} (L={bg_lum:.4f})"
        )

    contrast_ratios: dict[str, float] = {}
    luminances: dict[str, float] = {l3_key: round(l3_lum, 4)}
    gaps: dict[str, float] = {}
    failures: list[str] = []

    for key in [*l2_keys, *l1_keys]:
        color = pal[key]
        lum = relative_luminance(color)
        cr = contrast_ratio(color, background)
        gap = l3_lum - lum
        contrast_ratios[key] = round(cr, 3)
        luminances[key] = round(lum, 4)
        gaps[key] = round(gap, 4)
        if cr < min_contrast:
            failures.append(
                f"{key}={color} contrast against {background} is {cr:.2f}:1 (< {min_contrast:.2f}:1)"
            )
        if gap < min_luminance_gap:
            failures.append(
                f"{key}={color} (L={lum:.4f}) is not sufficiently darker than "
                f"{l3_key}={l3_color} (L={l3_lum:.4f}); luminance gap={gap:.4f} (< {min_luminance_gap:.4f})"
            )

    if failures:
        raise ValueError("Hierarchy contrast check failed: " + "; ".join(failures))

    return {
        "passed": True,
        "background": background,
        "min_contrast": min_contrast,
        "min_luminance_gap": min_luminance_gap,
        "l3_key": l3_key,
        "l3_luminance": round(l3_lum, 4),
        "contrast_ratios": contrast_ratios,
        "luminances": luminances,
        "luminance_gaps": gaps,
        "min_gap_observed": round(min(gaps.values()), 4) if gaps else 0.0,
    }


def resolve_font_family(requested: str = "Arial", fallback: str = "DejaVu Sans") -> tuple[str, bool]:
    """Return an installed font family name and whether the requested family was found."""
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    if requested in available:
        return requested, True
    if fallback in available:
        return fallback, False
    raise ValueError(f"Neither requested font {requested!r} nor fallback {fallback!r} is installed")


def check_font_glyphs(
    text: str,
    families: Sequence[str],
    *,
    weight: str = "normal",
    style: str = "normal",
) -> dict[str, object]:
    """Verify cmap glyph coverage for a declared font family chain."""
    if not families or isinstance(families, str):
        raise ValueError("families must be a non-empty sequence of installed family names")
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    missing_families = sorted(set(families) - available)
    if missing_families:
        raise ValueError(f"Font families are not installed: {missing_families}")

    fonts: list[dict[str, str]] = []
    covered: set[int] = set()
    for family in dict.fromkeys(families):
        path = font_manager.findfont(
            font_manager.FontProperties(family=family, weight=weight, style=style),
            fallback_to_default=False,
        )
        face = font_manager.get_font(path)
        covered.update(face.get_charmap())
        fonts.append({"family": family, "path": path, "resolved_style": face.style_name})

    required = {ord(ch) for ch in text if not ch.isspace()}
    absent = sorted(required - covered)
    if absent:
        raise ValueError(
            "Missing glyphs in declared font chain: " + ", ".join(f"U+{cp:04X}" for cp in absent)
        )
    return {
        "fonts": fonts,
        "checked_codepoints": len(required),
        "weight": weight,
        "style": style,
    }


@contextmanager
def hierarchy_context(
    base_size: float = 8.0,
    font_family: str = "Arial",
    fallback_family: str = "DejaVu Sans",
    cjk_family: str | None = None,
    glyphs: str = "",
):
    """Scoped Nature-hierarchy Matplotlib styling context.

    Enforces Arial 8 pt typography, inward crisp ticks, open top/right spines,
    0.65 pt structural strokes, and embedded TrueType vector fonts
    (``pdf.fonttype=42``, ``ps.fonttype=42``, ``svg.fonttype="none"``).
    """
    if base_size <= 0:
        raise ValueError("base_size must be positive")
    resolved_family, requested_available = resolve_font_family(font_family, fallback_family)
    families = list(dict.fromkeys([resolved_family] + ([cjk_family] if cjk_family else [])))
    coverage = check_font_glyphs(glyphs, families)

    rc = {
        "font.family": families,
        "font.size": base_size,
        "axes.titlesize": base_size,
        "axes.labelsize": base_size,
        "xtick.labelsize": max(6.5, base_size - 0.7),
        "ytick.labelsize": max(6.5, base_size - 0.7),
        "legend.fontsize": max(6.5, base_size - 0.8),
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.48,
        "ytick.minor.width": 0.48,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "axes.edgecolor": NATURE_HIERARCHY_PALETTE["frame"],
        "axes.labelcolor": NATURE_HIERARCHY_PALETTE["ink"],
        "xtick.color": NATURE_HIERARCHY_PALETTE["ink"],
        "ytick.color": NATURE_HIERARCHY_PALETTE["ink"],
        "text.color": NATURE_HIERARCHY_PALETTE["ink"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.default": "regular",
    }
    with matplotlib.rc_context(rc):
        yield {
            "requested_font": font_family,
            "resolved_font": resolved_family,
            "requested_font_available": requested_available,
            "font_families": families,
            "glyph_coverage": coverage,
        }


def style_hierarchy_axes(
    ax,
    *,
    closed_frame: bool = False,
    direction: str = "in",
    linewidth: float = 0.65,
    tick_length: float = 2.8,
    grid: bool = False,
    palette: Mapping[str, str] | None = None,
):
    """Apply clean Nature-hierarchy spine and inward-tick geometry to an Axes."""
    pal = NATURE_HIERARCHY_PALETTE if palette is None else palette
    frame_color = pal.get("frame", NATURE_HIERARCHY_PALETTE["frame"])
    ink_color = pal.get("ink", NATURE_HIERARCHY_PALETTE["ink"])

    ax.spines["top"].set_visible(closed_frame)
    ax.spines["right"].set_visible(closed_frame)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_linewidth(linewidth)
        ax.spines[side].set_color(frame_color)

    ax.tick_params(
        which="major",
        direction=direction,
        width=linewidth,
        length=tick_length,
        colors=ink_color,
        top=False,
        right=False,
    )
    ax.tick_params(
        which="minor",
        direction=direction,
        width=linewidth * 0.75,
        length=tick_length * 0.58,
        colors=ink_color,
        top=False,
        right=False,
    )
    ax.xaxis.label.set_color(ink_color)
    ax.yaxis.label.set_color(ink_color)
    ax.set_axisbelow(True)
    if grid:
        ax.yaxis.grid(True, color="#E8ECEF", linewidth=0.45)
    else:
        ax.grid(False)
    return ax


def style_panel_header(
    ax,
    tag: str,
    subtitle: str | None = None,
    *,
    show_subtitle: bool = False,
    x: float = -0.02,
    y: float = 1.06,
    tag_fontsize: float | None = None,
    subtitle_fontsize: float | None = None,
    gap_pt: float = 12.0,
    color: str | None = None,
) -> dict[str, object]:
    """Place an outside lowercase bold panel tag and optional bold short subtitle.

    By default ``show_subtitle=False`` suppresses the subtitle to honor the
    figure style policy (panel subtitles disabled by default). Pass ``show_subtitle=True`` explicitly
    when a journal style or user prompt asks for inline bold panel subtitles.
    """
    clean_tag = str(tag).strip()
    if not clean_tag:
        raise ValueError("tag must be a non-empty string")
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    t_fs = base_fs + 1.5 if tag_fontsize is None else float(tag_fontsize)
    s_fs = base_fs + 0.3 if subtitle_fontsize is None else float(subtitle_fontsize)
    ink = NATURE_HIERARCHY_PALETTE["ink"] if color is None else color

    tag_artist = ax.text(
        x,
        y,
        clean_tag,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=t_fs,
        fontweight="bold",
        color=ink,
        clip_on=False,
        zorder=10,
    )

    subtitle_artist = None
    if show_subtitle and subtitle is not None and str(subtitle).strip():
        trans = offset_copy(ax.transAxes, fig=ax.figure, x=gap_pt, y=0.0, units="points")
        subtitle_artist = ax.text(
            x,
            y,
            str(subtitle).strip(),
            transform=trans,
            ha="left",
            va="bottom",
            fontsize=s_fs,
            fontweight="bold",
            color=ink,
            clip_on=False,
            zorder=10,
        )

    return {"tag": tag_artist, "subtitle": subtitle_artist}


def add_kpi_callout(
    ax,
    x: float,
    y: float,
    lines: str | Sequence[str],
    *,
    colors: str | Sequence[str] | None = None,
    weights: str | Sequence[str] | None = None,
    ha: str = "left",
    va: str = "top",
    fontsize: float | None = None,
    line_spacing: float = 0.11,
    transform=None,
    zorder: float = 8.0,
) -> list[matplotlib.text.Text]:
    """Add a borderless, color-matched KPI micro-callout of at most 2 lines.

    Strictly raises ``ValueError`` if more than 2 lines are supplied so this
    primitive can never degrade into a multi-line bordered summary box.
    """
    if isinstance(lines, str):
        parsed = [part.strip() for part in lines.splitlines() if part.strip()]
    else:
        parsed = []
        for item in lines:
            for part in str(item).splitlines():
                if part.strip():
                    parsed.append(part.strip())

    if not parsed:
        raise ValueError("lines must contain 1 or 2 non-empty KPI lines")
    if len(parsed) > 2:
        raise ValueError(
            f"add_kpi_callout allows at most 2 lines (received {len(parsed)}); "
            "move multi-line statistics into the figure notes instead of crowding the canvas."
        )

    n = len(parsed)
    if colors is None:
        color_list = [NATURE_HIERARCHY_PALETTE["ink"]] * n
    elif isinstance(colors, str):
        color_list = [colors] * n
    else:
        color_list = list(colors)
        if len(color_list) != n:
            raise ValueError(f"colors length ({len(color_list)}) must match lines length ({n})")

    if weights is None:
        weight_list = ["bold"] * n
    elif isinstance(weights, str):
        weight_list = [weights] * n
    else:
        weight_list = list(weights)
        if len(weight_list) != n:
            raise ValueError(f"weights length ({len(weight_list)}) must match lines length ({n})")

    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    fs = max(6.5, base_fs - 0.5) if fontsize is None else float(fontsize)
    tr = ax.transAxes if transform is None else transform

    if va == "top":
        ys = [y - idx * line_spacing for idx in range(n)]
    elif va == "bottom":
        ys = [y + (n - 1 - idx) * line_spacing for idx in range(n)]
    elif va == "center":
        mid = (n - 1) / 2.0
        ys = [y + (mid - idx) * line_spacing for idx in range(n)]
    else:
        raise ValueError(f"Unsupported vertical alignment va={va!r}")

    artists: list[matplotlib.text.Text] = []
    for text_line, y_pos, col, wt in zip(parsed, ys, color_list, weight_list):
        artist = ax.text(
            x,
            y_pos,
            text_line,
            transform=tr,
            ha=ha,
            va=va,
            fontsize=fs,
            fontweight=wt,
            color=col,
            bbox=None,
            zorder=zorder,
        )
        artists.append(artist)
    return artists


def add_point_leader(
    ax,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    text: str,
    *,
    color: str,
    marker_color: str | None = None,
    marker_edge_color: str = "white",
    marker_size: float = 5.4,
    marker_edge_width: float = 0.9,
    line_width: float = 0.85,
    ha: str = "right",
    va: str = "center",
    fontsize: float | None = None,
    fontweight: str = "bold",
    textcoords: str = "data",
    zorder: float = 9.0,
) -> dict[str, object]:
    """Place a white-haloed focal marker, thin straight leader line, and micro-label."""
    if not str(text).strip():
        raise ValueError("text must be non-empty")
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    fs = max(6.5, base_fs - 0.6) if fontsize is None else float(fontsize)
    face_col = color if marker_color is None else marker_color

    (point_artist,) = ax.plot(
        [xy[0]],
        [xy[1]],
        marker="o",
        linestyle="none",
        markersize=marker_size,
        markerfacecolor=face_col,
        markeredgecolor=marker_edge_color,
        markeredgewidth=marker_edge_width,
        zorder=zorder + 1.0,
        clip_on=True,
    )
    annot_artist = ax.annotate(
        str(text).strip(),
        xy=xy,
        xytext=xytext,
        textcoords=textcoords,
        ha=ha,
        va=va,
        fontsize=fs,
        fontweight=fontweight,
        color=color,
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "linewidth": line_width,
            "shrinkA": 2.0,
            "shrinkB": max(2.2, marker_size * 0.52),
        },
        zorder=zorder,
    )
    return {"point": point_artist, "annotation": annot_artist}


def make_asymmetric_plate(
    width_mm: float = 160.0,
    height_mm: float = 185.0,
    layout: str = "left_map_dumbbell_right_three",
    dpi: int = 300,
    margins_mm: Mapping[str, float] | None = None,
) -> tuple[plt.Figure, dict[str, object]]:
    """Create a mm-exact asymmetric multi-panel canvas via nested GridSpec.

    Parameters
    ----------
    width_mm, height_mm : float
        Physical figure dimensions in millimetres (default 160 x 185 mm).
    layout : str
        Supported presets:
        - ``"left_map_dumbbell_right_three"``: 5-panel Nature evidence plate
          with paired maps + colorbar (``a_left``, ``a_right``, ``a_cbar``) and
          3-column shared-Y dumbbell (``d``) on the wide left column, plus
          stacked diagnostic panels (``b``, ``c``) and tall ECDF (``e``) on the
          narrow right column.
        - ``"left_wide_right_stack"``: general 2-column asymmetric skeleton
          (``left_top``, ``left_bottom``, ``right_top``, ``right_bottom``).
    dpi : int
        Rasterization DPI for preview PNG outputs.
    """
    if width_mm <= 0 or height_mm <= 0 or dpi <= 0:
        raise ValueError("width_mm, height_mm, and dpi must be positive")

    default_margins = {"left": 19.8, "right": 4.2, "top": 9.5, "bottom": 13.0}
    if margins_mm:
        default_margins.update(margins_mm)

    left = default_margins["left"] / width_mm
    right = 1.0 - default_margins["right"] / width_mm
    top = 1.0 - default_margins["top"] / height_mm
    bottom = default_margins["bottom"] / height_mm
    if not (0.0 < left < right < 1.0 and 0.0 < bottom < top < 1.0):
        raise ValueError("margins_mm exceed figure dimensions")

    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=dpi, facecolor="white")

    if layout == "left_map_dumbbell_right_three":
        outer = GridSpec(
            2,
            2,
            figure=fig,
            left=left,
            right=right,
            top=top,
            bottom=bottom,
            width_ratios=[58.0, 42.0],
            height_ratios=[48.0, 52.0],
            wspace=0.28,
            hspace=0.255,
        )

        # Panel a: slight top balance + paired maps + x-label spacer + slim colorbar
        sub_a = outer[0, 0].subgridspec(4, 1, height_ratios=[5.5, 71.0, 19.2, 4.3], hspace=0.0)
        sub_a_maps = sub_a[1].subgridspec(1, 2, wspace=0.08)
        ax_a_left = fig.add_subplot(sub_a_maps[0, 0])
        ax_a_right = fig.add_subplot(sub_a_maps[0, 1], sharey=ax_a_left)
        sub_a_cb = sub_a[3].subgridspec(1, 3, width_ratios=[4.0, 92.0, 4.0], wspace=0.0)
        ax_a_cbar = fig.add_subplot(sub_a_cb[0, 1])

        # Panels b and c stacked on top right; bottom of c aligns with a_cbar
        sub_bc = outer[0, 1].subgridspec(2, 1, height_ratios=[46.0, 54.0], hspace=0.45)
        ax_b = fig.add_subplot(sub_bc[0, 0])
        ax_c = fig.add_subplot(sub_bc[1, 0])

        # Panel d: 3-column shared-Y dumbbell on bottom left with clean inter-column breathing room
        sub_d = outer[1, 0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.22)
        ax_d0 = fig.add_subplot(sub_d[0, 0])
        ax_d1 = fig.add_subplot(sub_d[0, 1], sharey=ax_d0)
        ax_d2 = fig.add_subplot(sub_d[0, 2], sharey=ax_d0)

        # Panel e: tall ECDF on bottom right, aligned top & bottom with Panel d
        ax_e = fig.add_subplot(outer[1, 1])

        axes_dict: dict[str, object] = {
            "a_left": ax_a_left,
            "a_right": ax_a_right,
            "a_cbar": ax_a_cbar,
            "b": ax_b,
            "c": ax_c,
            "d": [ax_d0, ax_d1, ax_d2],
            "e": ax_e,
        }
        return fig, axes_dict

    if layout == "left_wide_right_stack":
        outer = GridSpec(
            2,
            2,
            figure=fig,
            left=left,
            right=right,
            top=top,
            bottom=bottom,
            width_ratios=[58.0, 42.0],
            height_ratios=[50.0, 50.0],
            wspace=0.28,
            hspace=0.24,
        )
        axes_dict = {
            "left_top": fig.add_subplot(outer[0, 0]),
            "left_bottom": fig.add_subplot(outer[1, 0]),
            "right_top": fig.add_subplot(outer[0, 1]),
            "right_bottom": fig.add_subplot(outer[1, 1]),
        }
        return fig, axes_dict

    raise ValueError(
        f"Unknown layout {layout!r}; expected 'left_map_dumbbell_right_three' or 'left_wide_right_stack'"
    )


def _coerce_xy(points, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Accept either an ``(N, 2)`` array/DataFrame or an ``(x, y)`` pair of 1D arrays."""
    if isinstance(points, pd.DataFrame):
        if points.shape[1] != 2:
            raise ValueError(f"{name} DataFrame must have exactly 2 columns")
        return points.iloc[:, 0].to_numpy(dtype=float), points.iloc[:, 1].to_numpy(dtype=float)
    if isinstance(points, tuple) and len(points) == 2:
        x_arr = np.asarray(points[0], dtype=float)
        y_arr = np.asarray(points[1], dtype=float)
        if x_arr.ndim == 1 and y_arr.ndim == 1 and len(x_arr) == len(y_arr):
            return x_arr, y_arr
    arr = np.asarray(points, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0], arr[:, 1]
    raise ValueError(f"{name} must be an (N, 2) array-like or a tuple of two equal-length 1D arrays")


def _format_clean_log_tick(value: float, _pos: int) -> str:
    if value <= 0 or not np.isfinite(value):
        return ""
    if value >= 1.0 and abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}"
    if value >= 0.1:
        return f"{value:g}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def plot_grouped_dumbbells(
    axes: Sequence[plt.Axes],
    df: pd.DataFrame,
    row_col: str,
    cols_spec: Sequence[Mapping[str, object]],
    highlight_mask: Sequence[bool] | np.ndarray | pd.Series | None = None,
    group_label: str | None = None,
    palette: Mapping[str, str] | None = None,
    *,
    group_label_col: int = 0,
    marker_size_raw: float = 20.0,
    marker_size_coreg: float = 26.0,
    stem_linewidth: float = 0.85,
) -> dict[str, object]:
    """Plot a multi-column shared-Y grouped dumbbell comparison.

    Each row links L3 hollow gray ``Raw`` circles (``○``) to L2 solid saturated
    ``Co-registered`` circles (``●``) via a thin connector stem. Highlighted
    rows receive a cross-column pale tint band, dashed group divider, bold Y
    labels, and an optional unobtrusive inline group tag.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas.DataFrame")
    if row_col not in df.columns:
        raise ValueError(f"df is missing row_col {row_col!r}")
    axes_list = list(axes)
    specs = list(cols_spec)
    if not axes_list or len(axes_list) != len(specs):
        raise ValueError("axes and cols_spec must be non-empty sequences of equal length")

    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    n_rows = len(df)
    y_pos = np.arange(n_rows, dtype=float)
    labels = df[row_col].astype(str).tolist()

    if highlight_mask is None:
        hmask = np.zeros(n_rows, dtype=bool)
    else:
        hmask = np.asarray(highlight_mask, dtype=bool)
        if hmask.shape != (n_rows,):
            raise ValueError(f"highlight_mask length ({len(hmask)}) must match df rows ({n_rows})")

    # Identify contiguous highlighted spans for clean shading and dividers
    spans: list[tuple[int, int]] = []
    idx = 0
    while idx < n_rows:
        if hmask[idx]:
            start = idx
            while idx + 1 < n_rows and hmask[idx + 1]:
                idx += 1
            spans.append((start, idx))
        idx += 1

    bands: list[object] = []
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))

    for col_idx, (ax, spec) in enumerate(zip(axes_list, specs)):
        raw_col = str(spec["raw_col"])
        coreg_col = str(spec["coreg_col"])
        for req in (raw_col, coreg_col):
            if req not in df.columns:
                raise ValueError(f"df is missing column {req!r} required by cols_spec[{col_idx}]")

        raw_vals = df[raw_col].to_numpy(dtype=float)
        coreg_vals = df[coreg_col].to_numpy(dtype=float)
        col_color = str(spec.get("color", pal["primary_teal"]))
        log_x = bool(spec.get("log_x", False))
        ref_x = spec.get("ref_x", None)

        if log_x:
            if np.any(raw_vals <= 0) or np.any(coreg_vals <= 0):
                raise ValueError(f"cols_spec[{col_idx}] sets log_x=True but contains non-positive values")
            ax.set_xscale("log")

        # Highlight band(s) and horizontal dashed divider(s)
        for start, end in spans:
            band = ax.axhspan(
                start - 0.5,
                end + 0.5,
                facecolor=pal["group_band"],
                edgecolor="none",
                zorder=0,
            )
            bands.append(band)
            if end < n_rows - 1:
                ax.axhline(
                    end + 0.5,
                    color=pal["l3_divider"],
                    linestyle="--",
                    linewidth=0.65,
                    zorder=0.8,
                )
            if start > 0:
                ax.axhline(
                    start - 0.5,
                    color=pal["l3_divider"],
                    linestyle="--",
                    linewidth=0.65,
                    zorder=0.8,
                )

        # Vertical reference line
        if ref_x is not None:
            ax.axvline(
                float(ref_x),
                color=pal["l3_ref_line"],
                linestyle="--",
                linewidth=0.75,
                zorder=1.2,
            )

        # Dumbbell stems & markers
        ax.hlines(
            y_pos,
            np.minimum(raw_vals, coreg_vals),
            np.maximum(raw_vals, coreg_vals),
            color=pal["l3_connector"],
            linewidth=stem_linewidth,
            zorder=2.0,
        )
        ax.scatter(
            raw_vals,
            y_pos,
            s=marker_size_raw,
            facecolor="white",
            edgecolor=pal["l3_raw"],
            linewidths=0.95,
            zorder=3.0,
        )
        ax.scatter(
            coreg_vals,
            y_pos,
            s=marker_size_coreg,
            facecolor=col_color,
            edgecolor="white",
            linewidths=0.45,
            zorder=4.0,
        )

        # Limits, ticks, titles
        if spec.get("xlim") is not None:
            ax.set_xlim(spec["xlim"])
        if spec.get("xticks") is not None:
            xticks = list(spec["xticks"])
            ax.set_xticks(xticks)
            if spec.get("xticklabels") is not None:
                ax.set_xticklabels(list(spec["xticklabels"]))
            elif log_x:
                ax.set_xticklabels([_format_clean_log_tick(v, i) for i, v in enumerate(xticks)])
        elif log_x:
            ax.xaxis.set_major_formatter(FuncFormatter(_format_clean_log_tick))

        if log_x:
            ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
            ax.xaxis.set_minor_formatter(NullFormatter())

        if spec.get("title"):
            ax.set_title(
                str(spec["title"]),
                fontsize=max(6.4, base_fs - 0.9),
                fontweight="bold",
                color=pal["l3_raw_text"],
                pad=4.0,
            )
        if spec.get("xlabel"):
            ax.set_xlabel(str(spec["xlabel"]), fontsize=max(6.4, base_fs - 1.0), labelpad=3.2)

        style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)
        ax.set_ylim(n_rows - 0.45, -0.55)
        ax.set_yticks(y_pos)
        if col_idx == 0:
            ax.set_yticklabels(labels, fontsize=max(6.4, base_fs - 0.9))
            for tick_label, is_hi in zip(ax.get_yticklabels(), hmask):
                tick_label.set_fontweight("bold" if is_hi else "normal")
                tick_label.set_color(pal["ink"] if is_hi else pal["frame"])
        else:
            ax.tick_params(axis="y", labelleft=False, length=2.2)

    # Optional inline group label placed cleanly at bottom-left of first highlight band
    group_label_artist = None
    if group_label and spans:
        target_col = min(max(0, int(group_label_col)), len(axes_list) - 1)
        ax_lbl = axes_list[target_col]
        _, end = spans[0]
        group_label_artist = ax_lbl.text(
            0.04,
            end - 0.05,
            str(group_label),
            transform=ax_lbl.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=max(6.2, base_fs - 1.1),
            fontweight="bold",
            color=pal["primary_teal"],
            zorder=6.0,
        )

    return {
        "axes": axes_list,
        "n_rows": n_rows,
        "n_highlighted": int(hmask.sum()),
        "spans": spans,
        "bands": bands,
        "group_label": group_label_artist,
    }


def plot_target_convergence(
    ax,
    bg_raw,
    bg_coreg,
    pts_raw,
    pts_coreg,
    rings: Sequence[float] = (0.5, 1.5),
    ring_labels: Sequence[str | None] | None = None,
    palette: Mapping[str, str] | None = None,
    *,
    bg_alpha_raw: float = 0.22,
    bg_alpha_coreg: float = 0.22,
    bg_size: float = 5.5,
    pt_size_raw: float = 24.0,
    pt_size_coreg: float = 30.0,
    ring_label_angle_deg: float = -38.0,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Plot a 1:1 isometric two-layer scatter convergence target diagram.

    Combines low-alpha background point clouds (density context), subtle zero
    crosshairs, concentric dashed/dotted target rings, and crisp foreground
    summary markers (L3 hollow gray ``○`` vs L2 white-haloed deep navy ``●``).
    """
    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    bx_r, by_r = _coerce_xy(bg_raw, "bg_raw")
    bx_c, by_c = _coerce_xy(bg_coreg, "bg_coreg")
    px_r, py_r = _coerce_xy(pts_raw, "pts_raw")
    px_c, py_c = _coerce_xy(pts_coreg, "pts_coreg")

    # Zero crosshairs
    ax.axhline(0.0, color=pal["l3_zero_cross"], linewidth=0.65, zorder=1.0)
    ax.axvline(0.0, color=pal["l3_zero_cross"], linewidth=0.65, zorder=1.0)

    # Concentric target rings
    ring_patches: list[Circle] = []
    ring_text_artists: list[matplotlib.text.Text] = []
    sorted_rings = [float(r) for r in rings if float(r) > 0]
    labels_seq = (
        list(ring_labels)
        if ring_labels is not None
        else [f"{r:g} m" if idx == 0 else None for idx, r in enumerate(sorted_rings)]
    )
    if len(labels_seq) < len(sorted_rings):
        labels_seq.extend([None] * (len(sorted_rings) - len(labels_seq)))

    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    angle_rad = np.deg2rad(ring_label_angle_deg)

    for idx, (radius, rlabel) in enumerate(zip(sorted_rings, labels_seq)):
        ls = "--" if idx == 0 else ":"
        rc = pal["l3_ref_line"] if idx == 0 else pal["l3_connector"]
        lw = 0.80 if idx == 0 else 0.72
        patch = Circle(
            (0.0, 0.0),
            radius=radius,
            facecolor="none",
            edgecolor=rc,
            linestyle=ls,
            linewidth=lw,
            zorder=2.0,
        )
        ax.add_patch(patch)
        ring_patches.append(patch)
        if rlabel:
            tx = radius * np.cos(angle_rad) + 0.14
            ty = radius * np.sin(angle_rad) - 0.14
            t = ax.text(
                tx,
                ty,
                str(rlabel),
                ha="left",
                va="top",
                fontsize=max(6.2, base_fs - 1.1),
                color=pal["l3_raw_text"],
                zorder=7.0,
            )
            ring_text_artists.append(t)

    # Low-alpha background density clouds
    cloud_raw = ax.scatter(
        bx_r,
        by_r,
        s=bg_size,
        color=pal["l3_raw_cloud"],
        alpha=bg_alpha_raw,
        linewidths=0.0,
        zorder=3.0,
    )
    cloud_coreg = ax.scatter(
        bx_c,
        by_c,
        s=bg_size,
        color=pal["l3_coreg_cloud"],
        alpha=bg_alpha_coreg,
        linewidths=0.0,
        zorder=3.5,
    )

    # High-contrast foreground summary points
    fg_raw = ax.scatter(
        px_r,
        py_r,
        s=pt_size_raw,
        facecolor="white",
        edgecolor=pal["l3_raw"],
        linewidths=0.95,
        zorder=5.0,
    )
    fg_coreg = ax.scatter(
        px_c,
        py_c,
        s=pt_size_coreg,
        facecolor=pal["primary_navy"],
        edgecolor="white",
        linewidths=0.65,
        zorder=6.0,
    )

    ax.set_aspect("equal", adjustable="box")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=3.0)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=3.0)

    style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)
    return {
        "rings": ring_patches,
        "ring_labels": ring_text_artists,
        "bg_raw": cloud_raw,
        "bg_coreg": cloud_coreg,
        "pts_raw": fg_raw,
        "pts_coreg": fg_coreg,
    }


def plot_spaghetti_ecdf(
    ax,
    curves_raw: Sequence[object],
    curves_coreg: Sequence[object],
    median_raw,
    median_coreg,
    ref_x: float | None = None,
    ref_label: str | None = None,
    callouts: Sequence[Mapping[str, object]] | None = None,
    log_x: bool = True,
    palette: Mapping[str, str] | None = None,
    *,
    spaghetti_lw: float = 0.55,
    spaghetti_alpha: float = 0.38,
    median_lw: float = 1.9,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] = (0.0, 102.0),
    ref_label_y: float = 96.5,
) -> dict[str, object]:
    """Plot a two-layer spaghetti ECDF with thick median trajectories and focal leaders.

    Draws low-alpha per-pair background trajectories beneath bold foreground
    medians (L3 dashed gray Raw vs L2 solid deep teal Co-registered), an
    optional vertical physical benchmark line (e.g., 1 GSD), and scarce L1
    quantile leader callouts.
    """
    pal = dict(NATURE_HIERARCHY_PALETTE)
    if palette:
        pal.update(palette)

    raw_bg_lines = []
    for idx, curve in enumerate(curves_raw):
        cx, cy = _coerce_xy(curve, f"curves_raw[{idx}]")
        (ln,) = ax.plot(
            cx,
            cy,
            color=pal["l3_raw_cloud"],
            linewidth=spaghetti_lw,
            alpha=spaghetti_alpha,
            zorder=1.0,
        )
        raw_bg_lines.append(ln)

    coreg_bg_lines = []
    for idx, curve in enumerate(curves_coreg):
        cx, cy = _coerce_xy(curve, f"curves_coreg[{idx}]")
        (ln,) = ax.plot(
            cx,
            cy,
            color=pal["l3_coreg_spaghetti"],
            linewidth=spaghetti_lw,
            alpha=spaghetti_alpha,
            zorder=1.5,
        )
        coreg_bg_lines.append(ln)

    ref_line_artist = None
    ref_text_artist = None
    base_fs = float(matplotlib.rcParams.get("font.size", 8.0))
    if ref_x is not None:
        rx = float(ref_x)
        ref_line_artist = ax.axvline(
            rx,
            color=pal["l3_ref_line"],
            linestyle="--",
            linewidth=0.80,
            zorder=2.0,
        )
        if ref_label:
            x_text = rx * 1.12 if log_x else rx
            ref_text_artist = ax.text(
                x_text,
                ref_label_y,
                str(ref_label),
                ha="left",
                va="top",
                fontsize=max(6.2, base_fs - 1.0),
                color=pal["l3_ref_line"],
                zorder=6.0,
            )

    mrx, mry = _coerce_xy(median_raw, "median_raw")
    mcx, mcy = _coerce_xy(median_coreg, "median_coreg")
    (med_raw_line,) = ax.plot(
        mrx,
        mry,
        color=pal["l3_raw_text"],
        linestyle="--",
        linewidth=median_lw * 0.9,
        zorder=4.0,
    )
    (med_coreg_line,) = ax.plot(
        mcx,
        mcy,
        color=pal["primary_teal"],
        linestyle="-",
        linewidth=median_lw,
        zorder=5.0,
    )

    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(_format_clean_log_tick))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
        ax.xaxis.set_minor_formatter(NullFormatter())

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=3.0)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=3.0)

    callout_artists: list[dict[str, object]] = []
    if callouts:
        for spec in callouts:
            c_color = str(spec.get("color", pal["accent_crimson"]))
            result = add_point_leader(
                ax,
                xy=spec["xy"],
                xytext=spec["xytext"],
                text=str(spec["text"]),
                color=c_color,
                marker_color=spec.get("marker_color", None),
                marker_edge_color=str(spec.get("marker_edge_color", "white")),
                marker_size=float(spec.get("marker_size", 5.4)),
                marker_edge_width=float(spec.get("marker_edge_width", 0.9)),
                line_width=float(spec.get("line_width", 0.85)),
                ha=str(spec.get("ha", "right")),
                va=str(spec.get("va", "center")),
                fontsize=spec.get("fontsize", None),
                fontweight=str(spec.get("fontweight", "bold")),
                textcoords=str(spec.get("textcoords", "data")),
            )
            callout_artists.append(result)

    style_hierarchy_axes(ax, closed_frame=False, direction="in", palette=pal)
    return {
        "curves_raw": raw_bg_lines,
        "curves_coreg": coreg_bg_lines,
        "median_raw": med_raw_line,
        "median_coreg": med_coreg_line,
        "ref_line": ref_line_artist,
        "ref_label": ref_text_artist,
        "callouts": callout_artists,
    }


def save_hierarchy_figure(
    fig: plt.Figure,
    filename: str | Path,
    *,
    dpi: int = 300,
    overwrite: bool = False,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically save a figure at exact physical size with embedded vector fonts."""
    path = Path(filename)
    if path.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("Supported export formats are .png, .pdf, and .svg")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi must be finite and positive")
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with matplotlib.rc_context(
            {
                "pdf.fonttype": 42,
                "pdf.use14corefonts": False,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "savefig.bbox": None,
            }
        ):
            fig.savefig(
                tmp_path,
                dpi=dpi,
                facecolor="white",
                edgecolor="white",
                transparent=False,
                bbox_inches=None,
                metadata=dict(metadata) if metadata else None,
            )
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


__all__ = [
    "EASYPLOT_HIERARCHY_VERSION",
    "NATURE_HIERARCHY_PALETTE",
    "get_hierarchy_palette",
    "make_dark_diverging_cmap",
    "relative_luminance",
    "contrast_ratio",
    "assert_hierarchy_contrast",
    "resolve_font_family",
    "check_font_glyphs",
    "hierarchy_context",
    "style_hierarchy_axes",
    "style_panel_header",
    "add_kpi_callout",
    "add_point_leader",
    "make_asymmetric_plate",
    "plot_grouped_dumbbells",
    "plot_target_convergence",
    "plot_spaghetti_ecdf",
    "save_hierarchy_figure",
]
