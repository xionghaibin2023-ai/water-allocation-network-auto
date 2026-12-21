# -*- coding: utf-8 -*-
"""Standalone evaluation visual style foundation for WRR Figures 3, 7, and 9.

Design pillars (aligned with Scheme A Figure 2 & Figures S7-S34):
  1. Warm-ivory geographic basemap (`#F3EFE7` land, `#F3F8FB` ice-blue sea [Variant A]
     or `#FFFFFF` pure-white sea [Variant B], refined warm-stone coastlines/borders).
  2. High-contrast zero-hatch Lock 4 (28-basin three groups, F3a/F3b/F7a/F7b 1:1 locked):
       - Core basins (12):      #1B4965 deep ocean blue    (marker 'o')
       - Extension basins (15): #52ABA2 luminous aqua-teal (marker '^', ZERO white hatching!)
       - Yangtze (1):           #D96B27 warm burnt amber   (marker 'D', echoes Figure 2 amber)
     Verified Machado (2009) full-severity CVD deltaE76 >= 37.3 across all pairs.
  3. Decoupled Lock 3 (Landform focus, F3c/F9a/F9b 1:1 locked, ZERO collision with Yangtze):
       - Irrigated delta:       #A62639 exclusive deep crimson
       - Other 6 landforms:     #8B9BA8 airy slate-blue
       - Non-delta, non-canal:  #3E4B56 crisp charcoal-slate
  4. Refined F9(c) hydrography contrast:
       - MERIT Hydro (nearest): #D97228 warm amber-ochre (replacing muddy brown #8C6A2E).
  5. Custom `SwatchAndMarkerHandler` pairing map fill rectangle + matching marker shape
     in one unified legend entry (linking Figure 3a map fill and Figure 3b marker shape 1:1).
"""
from __future__ import annotations

import os

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------------
# Output roots (configured via WAN_FIG_OUTPUT_DIR, defaulting to ./outputs/figures)
# ---------------------------------------------------------------------------
ROOT = HERE.parents[1]
FIG_OUT = pathlib.Path(os.environ.get("WAN_FIG_OUTPUT_DIR", str(ROOT / "outputs" / "figures")))
VAL_DIR = FIG_OUT / "validation"
PREV = VAL_DIR / "previews"
ZOOM_DIR = VAL_DIR / "zoom_qa"
OUT = FIG_OUT / "png"
PDF_OUT = FIG_OUT / "pdf"

# Read-only base world map layers (configured via WAN_STD_MAP_ROOT)
STD_MAP_ROOT = pathlib.Path(os.environ.get("WAN_STD_MAP_ROOT", "./data/basemaps/world_map"))

# ---------------------------------------------------------------------------
# Read-only upstream computational roots (configured via WAN_RESULTS_ROOT / WAN_DATA_ROOT)
# ---------------------------------------------------------------------------
P = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results"))
RES_CORE12 = P / "core_12_basins"
RES_HOLDOUT = P / "holdout_hydrography_benchmarks"
RES_EXT15 = P / "extension_15_basins"
RES_PUBLIC = pathlib.Path(os.environ.get("WAN_DATA_ROOT", str(P / "public_inputs")))


def rd(path: pathlib.Path | str) -> pd.DataFrame:
    """Read UTF-8-SIG CSV from read-only upstream data directories."""
    return pd.read_csv(path, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Unified L1-L3 neutral foundation & new v5_eval 1:1 COLOR_SEMANTICS ledger
# ---------------------------------------------------------------------------
STYLE_MODE = "scheme_a_v5_eval"

NEUTRAL: dict[str, str | float] = {
    "axes_lw": 0.65,
    "grid_lw": 0.45,
    "ink": "#1F2429",
    "frame": "#2E353B",
    "muted_txt": "#56606A",
    "ref": "#7A8590",
    "grid": "#E8ECEF",
    "band": "#F2F4F6",
    "connector": "#C4CCD4",
    # Warm-ivory Scheme A geographic map foundation (echoing Figure 2)
    "land_warm": "#F3EFE7",
    "land_edge": "#B8B3AA",
    "border_warm": "#C2BDB4",
    "disp_fill_warm": "#EAE5DC",
    "disp_line_warm": "#948F87",
    "sea_ice": "#F3F8FB",
    "sea_white": "#FFFFFF",
    "map_grid_ice": "#E2ECF2",
    "map_grid_white": "#E9ECEF",
    "map_frame": "#B0B8C0",
}

ENTITY_LOCKS_EVAL: dict[str, dict] = {
    # Lock 1 (unchanged for compatibility with F8/F1): 5 area relative error bins
    "area_error_bins": {
        "figures": ("F1", "F7", "F8"),
        "bins": [
            ("≤5%", "#16425B"),
            ("5–10%", "#3A7CA5"),
            ("10–20%", "#8FC0DF"),
            (">20%", "#C86D51"),
            ("Unmatched", "#D4D8DC"),
        ],
    },
    # New Lock 4: 28-basin 3-group palette (zero hatching, zero collision with Lock 3)
    "basin_groups": {
        "figures": ("F3a", "F3b", "F7a", "F7b"),
        "core": "#1B4965",      # Deep ocean blue
        "ext": "#52ABA2",       # Luminous aqua-teal (L~64%, zero white hatching needed)
        "yz": "#D96B27",        # Warm burnt amber (echoes Figure 2 amber diamonds)
        "markers": {"core": "o", "ext": "^", "yz": "D"},
    },
    # New Lock 3: Landform focal palette (exclusive crimson for Irrigated delta)
    "landform_delta": {
        "figures": ("F3c", "F9a", "F9b"),
        "delta_focus": "#A62639",      # Exclusive deep berry-crimson
        "landform_other": "#8B9BA8",   # Airy soft slate-blue
        "neither": "#3E4B56",          # Crisp charcoal-slate dashed control
    },
    # Refined F9(c) hydrography contrast (replacing muddy brown #8C6A2E)
    "hydrography_f9c": {
        "figures": ("F9c",),
        "this": "#1B4965",
        "merit": "#D97228",            # Clean warm amber-ochre
    },
}

# WCAG 2.1 >= 4.5:1 verified text tokens on white (#FFFFFF)
TXT_TOKENS: dict[str, str] = {
    "ink": "#1F2429",
    "muted": "#56606A",
    "this": "#1B4965",       # 9.60:1
    "hs": "#406587",         # 6.13:1
    "core": "#1B4965",       # 9.60:1
    "ext": "#1D6B64",        # 6.29:1 (darkened aqua-teal for crisp white-bg labels)
    "yz": "#B04D12",         # 5.36:1 (darkened warm amber for crisp white-bg labels)
    "delta": "#961E30",      # 8.32:1 (deep crimson for bold landform callouts)
    "neither": "#3E4B56",    # 8.95:1
    "merit": "#A84E10",      # 5.58:1
}

COLOR_SEMANTICS: dict[str, dict] = {
    "entity_locks": ENTITY_LOCKS_EVAL,
    "neutral": NEUTRAL,
    "txt_tokens": TXT_TOKENS,
}

# Flat exports
C_TXT = str(NEUTRAL["ink"])
C_FRAME = str(NEUTRAL["frame"])
C_MUTED_TXT = str(NEUTRAL["muted_txt"])
C_REF = str(NEUTRAL["ref"])
C_GRID = str(NEUTRAL["grid"])
C_BAND = str(NEUTRAL["band"])
C_CONNECTOR = str(NEUTRAL["connector"])

C_THIS = ENTITY_LOCKS_EVAL["hydrography_f9c"]["this"]
C_MERIT = ENTITY_LOCKS_EVAL["hydrography_f9c"]["merit"]
C_HS = "#4A7CA5"

BINS = list(ENTITY_LOCKS_EVAL["area_error_bins"]["bins"])

C_DELTA_FOCUS = ENTITY_LOCKS_EVAL["landform_delta"]["delta_focus"]
C_LANDFORM_OTHER = ENTITY_LOCKS_EVAL["landform_delta"]["landform_other"]
C_NEITHER = ENTITY_LOCKS_EVAL["landform_delta"]["neither"]

LANDFORMS = [
    ("Mountain", C_LANDFORM_OTHER),
    ("Arid", C_LANDFORM_OTHER),
    ("Cold", C_LANDFORM_OTHER),
    ("Endorheic", C_LANDFORM_OTHER),
    ("Delta", C_LANDFORM_OTHER),
    ("Plain canal", C_LANDFORM_OTHER),
    ("Irrigated delta", C_DELTA_FOCUS),
]

GROUPS = [
    ("core", "Core basins", ENTITY_LOCKS_EVAL["basin_groups"]["core"]),
    ("ext", "Extension basins", ENTITY_LOCKS_EVAL["basin_groups"]["ext"]),
    ("yz", "Yangtze", ENTITY_LOCKS_EVAL["basin_groups"]["yz"]),
]
GCOL = {k: c for k, _, c in GROUPS}
GMARKER = dict(ENTITY_LOCKS_EVAL["basin_groups"]["markers"])

C_THIS_TXT = TXT_TOKENS["this"]
C_HS_TXT = TXT_TOKENS["hs"]
C_CORE_TXT = TXT_TOKENS["core"]
C_EXT_TXT = TXT_TOKENS["ext"]
C_YZ_TXT = TXT_TOKENS["yz"]
C_DELTA_TXT = TXT_TOKENS["delta"]
C_NEITHER_TXT = TXT_TOKENS["neither"]
C_MERIT_TXT = TXT_TOKENS["merit"]

# ---------------------------------------------------------------------------
# Typography, physical sizing, and publication rcParams (WRR hard floor)
# ---------------------------------------------------------------------------
W2 = 7.48           # Full WRR two-column width (190.0 mm <= 190.5 mm)
MAX_WIDTH_MM = 190.5
FS_MIN = 6.5        # Hard minimum font size across all canvas text
DPI = 600

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "axes.labelcolor": C_TXT,
    "text.color": C_TXT,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.color": C_TXT,
    "ytick.color": C_TXT,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": float(NEUTRAL["axes_lw"]),
    "axes.edgecolor": C_FRAME,
    "xtick.major.width": float(NEUTRAL["axes_lw"]),
    "ytick.major.width": float(NEUTRAL["axes_lw"]),
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "grid.color": C_GRID,
    "grid.linewidth": float(NEUTRAL["grid_lw"]),
    "savefig.dpi": DPI,
    "figure.dpi": 150,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
})


# ---------------------------------------------------------------------------
# Custom Legend Handler: Paired Map Fill Swatch + Matching Point Marker
# ---------------------------------------------------------------------------
class SwatchAndMarkerHandler(HandlerBase):
    """Draw a map-polygon color rectangle beside its matching point marker (o / ^ / D).

    Bridges map fill color (Panel a) and point symbol (Panel b) in a single crisp legend entry.
    """

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        col = orig_handle.get_markerfacecolor()
        mk = orig_handle.get_marker()

        # Left 48% of handle box: crisp map polygon color swatch
        sw_w = width * 0.48
        sw_h = height * 0.88
        sw_y = ydescent + 0.5 * (height - sw_h)
        rect = Rectangle(
            (xdescent, sw_y),
            sw_w,
            sw_h,
            facecolor=col,
            edgecolor="none",
            linewidth=0.0,
            transform=trans,
        )

        # Right side of handle box: matching scatter marker (o / ^ / D)
        mk_x = xdescent + width * 0.78
        mk_y = ydescent + 0.5 * height
        ms = 5.4 if mk != "D" else 5.0
        pt = Line2D(
            [mk_x],
            [mk_y],
            linestyle="none",
            marker=mk,
            markersize=ms,
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.55,
            transform=trans,
        )
        return [rect, pt]


def apply_grid(ax: plt.Axes, axis: str = "y", zorder: float = 0.0) -> None:
    """Apply subtle publication gridlines matching the unified neutral grammar."""
    ax.set_axisbelow(True)
    ax.grid(
        True,
        axis=axis,
        color=C_GRID,
        linewidth=float(NEUTRAL["grid_lw"]),
        linestyle="-",
        zorder=zorder,
    )


def text_halo(
    alpha: float = 0.90,
    pad: float = 0.6,
    facecolor: str = "white",
    edgecolor: str = "none",
) -> dict:
    """Subtle translucent halo preventing reference/grid lines from crossing text."""
    return dict(facecolor=facecolor, alpha=alpha, edgecolor=edgecolor, pad=pad)


def plabel(
    ax: plt.Axes,
    s: str,
    x: float = -0.02,
    y: float = 1.03,
    fontsize: float = 9.5,
    ha: str = "right",
    va: str = "bottom",
) -> None:
    """Place bold lowercase parenthesized external panel label, e.g. (a), (b), (c)."""
    assert fontsize >= 9.0, f"Panel label fontsize {fontsize} should be 9.5-10 pt"
    ax.text(
        x,
        y,
        f"({s})",
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=C_TXT,
        ha=ha,
        va=va,
        clip_on=False,
    )


def save_fig(
    fig: plt.Figure,
    stem: str,
    pdf_name: str | None = None,
    out_dir: pathlib.Path | str | None = None,
    pdf_dir: pathlib.Path | str | None = None,
    prev_dir: pathlib.Path | str | None = None,
    bbox_inches: str | None = "tight",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Export 600 dpi PNG + TrueType PDF + optional 150 dpi preview, asserting width <= 190.5 mm."""
    w_in, h_in = fig.get_size_inches()
    w_mm, h_mm = w_in * 25.4, h_in * 25.4
    assert w_mm <= MAX_WIDTH_MM, f"Figure width {w_mm:.2f} mm exceeds {MAX_WIDTH_MM} mm limit"

    out_p = pathlib.Path(out_dir) if out_dir is not None else OUT
    pdf_p = pathlib.Path(pdf_dir) if pdf_dir is not None else PDF_OUT
    out_p.mkdir(parents=True, exist_ok=True)
    pdf_p.mkdir(parents=True, exist_ok=True)

    png_path = out_p / f"{stem}.png"
    pdf_path = pdf_p / f"{pdf_name or stem}.pdf"

    save_kw: dict = {"pad_inches": 0.04}
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches

    fig.savefig(png_path, dpi=DPI, **save_kw)
    fig.savefig(pdf_path, **save_kw)

    if prev_dir is not None:
        prev_p = pathlib.Path(prev_dir)
        prev_p.mkdir(parents=True, exist_ok=True)
        fig.savefig(prev_p / f"{stem}_preview.png", dpi=150, **save_kw)

    plt.close(fig)
    print(f"saved [{STYLE_MODE}] {png_path.name} & {pdf_path.name} ({w_mm:.1f} x {h_mm:.1f} mm)")
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Basin display-name registry (slug/canonical -> display label) and group mapping
# ---------------------------------------------------------------------------
EN = {
    "01_Krishna": "Krishna", "Krishna": "Krishna",
    "02_Indus": "Indus", "Indus": "Indus",
    "03_Columbia": "Columbia", "Columbia": "Columbia",
    "04_Sao_Francisco": "São Francisco", "São Francisco": "São Francisco", "Sao Francisco": "São Francisco",
    "05_Murray_Darling": "Murray–Darling", "Murray–Darling": "Murray–Darling", "Murray-Darling": "Murray–Darling",
    "06_Mississippi": "Mississippi", "Mississippi": "Mississippi",
    "07_Limpopo": "Limpopo", "Limpopo": "Limpopo",
    "08_Po": "Po", "Po": "Po",
    "09_Mekong": "Mekong", "Mekong": "Mekong",
    "10_Chao_Phraya": "Chao Phraya", "Chao Phraya": "Chao Phraya",
    "11_Colorado": "Colorado", "Colorado": "Colorado",
    "12_Rhine": "Rhine", "Rhine": "Rhine",
    "13_Yenisei": "Yenisei", "Yenisei": "Yenisei",
    "14_Danube": "Danube", "Danube": "Danube",
    "15_Great_Salt_Lake": "Great Salt Lake", "Great Salt Lake": "Great Salt Lake",
    "16_Orange": "Orange", "Orange": "Orange",
    "17_Parana": "Paraná", "Paraná": "Paraná", "Parana": "Paraná",
    "18_Godavari": "Godavari", "Godavari": "Godavari",
    "19_Rio_Grande": "Rio Grande", "Rio Grande": "Rio Grande",
    "20_Rhone": "Rhône", "Rhône": "Rhône", "Rhone": "Rhône",
    "21_Sacramento_San_Joaquin": "Sacramento–San Joaquin", "Sacramento–San Joaquin": "Sacramento–San Joaquin",
    "22_Zambezi": "Zambezi", "Zambezi": "Zambezi",
    "23_Ob": "Ob", "Ob": "Ob",
    "24_Syr_Darya": "Syr Darya", "Syr Darya": "Syr Darya",
    "25_Amu_Darya": "Amu Darya", "Amu Darya": "Amu Darya",
    "26_Awash": "Awash", "Awash": "Awash",
    "27_Kaveri": "Kaveri", "Kaveri": "Kaveri",
    "28_Yangtze": "Yangtze", "Yangtze": "Yangtze",
}
GKEY = {"Core": "core", "Extension": "ext", "Yangtze": "yz"}


def fmt_deg(val: float, pos: str, neg: str) -> str:
    """Format geographic degrees with strict '0°' at equator and prime meridian (never 0°N/E)."""
    if abs(val) < 1e-9:
        return "0°"
    return f"{abs(val):g}°{pos if val > 0 else neg}"
