# -*- coding: utf-8 -*-
"""Standalone Scheme A visual style foundation for evaluation figures (F4, F6, FS1, FS2, FS3).

Design pillars (100% harmonized with Scheme A F2 / F3 / F5 / F7 / F9):
  1. Lock 2 strict preservation (`F4 <-> F5`):
       - Snapping error:      #C85A17 (exact 1:1 match with Figure 5!)
       - Structural residual: #1F3A52 (exact 1:1 match with Figure 5!)
         Sub-origins:         #1F3A52, #5A7389, #A8B9C8 (exact 1:1 match!)
       - Agree (F4 focal):    #217870 (luminous Scheme A teal; F5 renders Agree as faint gray dots)
  2. Upgraded Scheme A Lock 5 (`F6 <-> FS3`, eliminating murky brick-red #8E2420 & dusty pink #C98A86):
       - First arrival:             #1B4965 (unified Scheme A deep ocean blue)
       - Least cost (rivers+dams):  #C95B2B (crisp warm terracotta-amber)
       - Least cost (all nodes):    #7B8C9C (cool slate-gray; 100% consistent across all 8 FS3 rows)
  3. Upgraded Scheme A Burning-Scheme & Gate Matrix palette (`FS1`):
       - Graded 20/6 m / PASS:      #1E756B (clean emerald-teal; card bg #EAF5F3)
       - Uniform deep (20/20 m):    #1B4965 (deep ocean blue)
       - Uniform shallow (6/6 m):   #D97228 (warm amber)
       - No burning (0/0 m) / FAIL: #A62639 (crisp berry-crimson; card bg #FCEEEF)
  4. Upgraded Scheme A Sensitivity palette (`FS2`, eliminating orphan purple #7B3F8C):
       - Outlet-chain coefficient:  #1B4965 (deep ocean blue, circle)
       - Area-increment tolerance:  #D97228 (warm amber, square)
       - Cross-type merging dist.:  #2A8C82 (luminous aqua-teal, triangle)
       - Over-merge alert / Manual: #A62639 (crisp berry-crimson)
       - Shared default anchor:     #1F2429 (deep ink diamond at x = 1, 98.3%)

All upstream computational directories are strictly READ-ONLY.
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

# ---------------------------------------------------------------------------
# Read-only upstream computational roots (configured via WAN_RESULTS_ROOT / WAN_VALIDATION_ROOT)
# ---------------------------------------------------------------------------
P = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results"))
RES_YANGTZE = P / "yangtze_benchmark"
RES_AUTO = P / "automation_sensitivity"
RES_MAPPING = P / "yangtze_mapping_comparison"
RES_BURNING_YZ = P / "yangtze_burning_arms" / "results"
VAL_ROOT = pathlib.Path(os.environ.get("WAN_VALIDATION_ROOT", str(P / "validation")))
VAL_RULES = VAL_ROOT / "holdout_and_rules"
VAL_BURNING = VAL_ROOT / "global_burning_schemes"


def rd(path: pathlib.Path | str) -> pd.DataFrame:
    """Read UTF-8-SIG CSV from read-only upstream data directories."""
    return pd.read_csv(path, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Unified L1-L3 Neutral Foundation & Tier-B Scheme A Semantic Locks
# ---------------------------------------------------------------------------
STYLE_MODE = "scheme_a_tierb_eval"

NEUTRAL: dict[str, str | float] = {
    "axes_lw": 0.65,
    "grid_lw": 0.45,
    "ink": "#1F2429",
    "frame": "#2E353B",
    "muted_txt": "#56606A",
    "ref": "#7A8590",
    "grid": "#E8ECEF",
    "band": "#F2F4F6",
    "rail": "#ECEFF2",
    "connector": "#C4CCD4",
}

ENTITY_LOCKS_TIERB: dict[str, dict] = {
    # Lock 2: STRICT 1:1 preservation with Figure 5 (`F5_yangtze_map.png`)
    "yangtze_decomp": {
        "figures": ("F4", "F5"),
        "agree": "#217870",          # Luminous Scheme A teal
        "agree_mid": "#58A8A0",      # Progressive step (+River order)
        "agree_light": "#9BC7C2",    # Progressive step (+GDW area)
        "baseline": "#8B9BA8",       # Baseline nearest pixel
        "snap": "#C85A17",           # LOCKED 1:1 with F5 Snapping error
        "snap_soft": "#E5A97E",      # National area (±50%) / connector
        "struct": "#1F3A52",         # LOCKED 1:1 with F5 Structural residual
        "struct_sub": ("#1F3A52", "#5A7389", "#A8B9C8"),
    },
    # Upgraded Lock 5: Unified Scheme A (`F6 <-> FS3`)
    "mapping_mechanisms": {
        "figures": ("F6", "FS3"),
        "first": "#1B4965",          # Deep ocean blue (Scheme A primary)
        "lc": "#C95B2B",             # Crisp warm terracotta-amber (Rivers + dams)
        "lc_soft": "#E3A98F",        # Soft warm terracotta (non-main Rivers + dams)
        "lc_row_bg": "#FDF3EE",      # Subtle warm blush focus wash
        "lcn": "#7B8C9C",            # Cool slate-gray (All retained nodes)
        "lcn_emph": "#4D5C6A",       # Dark cool slate (All nodes default row)
        "lcn_soft": "#BCC7D1",       # Light cool slate (non-default All nodes)
        "stem_navy": "#ACC2D6",      # Airy blue dumbbell stem
    },
    # Upgraded Scheme A Burning-Scheme & Gate Matrix (`FS1`)
    "burning_schemes": {
        "figures": ("FS1",),
        "graded": "#1E756B",         # Clean emerald-teal (adopted baseline)
        "deep": "#1B4965",           # Deep ocean blue
        "shallow": "#D97228",        # Warm amber
        "none": "#A62639",           # Crisp berry-crimson
        "pass_fg": "#1E756B",
        "pass_bg": "#EAF5F3",
        "pass_edge": "#A6D4CD",
        "fail_fg": "#A62639",
        "fail_bg": "#FCEEEF",
        "fail_edge": "#E2B6BD",
        "nonfocal": "#8B9BA8",
    },
    # Upgraded Scheme A Manual-Step & Sensitivity (`FS2`, zero orphan purple)
    "manual_sensitivity": {
        "figures": ("FS2",),
        "param": "#1B4965",          # Deep ocean blue (Rewritten as params / Outlet-chain)
        "rules": "#4A7FA4",          # Crisp steel-blue (Replaced by new rules)
        "manual": "#A62639",         # Berry-crimson (Remain manual / Over-merge alert)
        "tol": "#D97228",            # Warm amber (Area-increment tolerance)
        "cross": "#2A8C82",          # Luminous aqua-teal (Cross-type merging distance)
        "default_anchor": "#1F2429", # Shared baseline anchor at x = 1 (98.3%)
    },
}

# WCAG 2.1 >= 4.5:1 verified text tokens on white (#FFFFFF)
TXT_TOKENS: dict[str, str] = {
    "ink": "#1F2429",         # 15.64:1
    "muted": "#56606A",       # 6.41:1
    "agree": "#1A645D",       # 6.89:1
    "snap": "#B04D12",        # 5.36:1
    "struct": "#1F3A52",      # 11.79:1
    "first": "#1B4965",       # 9.60:1
    "lc": "#A3441B",          # 6.08:1
    "lcn": "#4D5C6A",         # 6.84:1
    "graded": "#186259",      # 7.18:1
    "shallow": "#A84E10",     # 5.58:1
    "crimson": "#961E30",     # 8.32:1
    "cross": "#1D6B64",       # 6.29:1
}

# Flat exports
C_TXT = str(NEUTRAL["ink"])
C_FRAME = str(NEUTRAL["frame"])
C_MUTED_TXT = str(NEUTRAL["muted_txt"])
C_REF = str(NEUTRAL["ref"])
C_GRID = str(NEUTRAL["grid"])
C_BAND = str(NEUTRAL["band"])
C_RAIL = str(NEUTRAL["rail"])
C_CONNECTOR = str(NEUTRAL["connector"])

LOCK2 = ENTITY_LOCKS_TIERB["yangtze_decomp"]
LOCK5 = ENTITY_LOCKS_TIERB["mapping_mechanisms"]
FS1_PAL = ENTITY_LOCKS_TIERB["burning_schemes"]
FS2_PAL = ENTITY_LOCKS_TIERB["manual_sensitivity"]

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
# Basin display-name registry (slug/canonical -> display label)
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
