# -*- coding: utf-8 -*-
"""Standalone v5 evaluation visual style foundation for WRR F3 / F7 / F9 redraw.

Strictly isolated inside:
  配置网络自动构建_WRR/5_画图/20261220_独立重绘_F3_F7_F9/

Upgrades over v4/v6 style (aligned with user-praised Scheme A Figure 2 & Figures S7-S34):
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
# Isolated output roots (NEVER write outside 20261220_独立重绘_F3_F7_F9)
# ---------------------------------------------------------------------------
ROOT = HERE.parent
VAL_DIR = ROOT / "4_验证"
PREV = VAL_DIR / "图预览"
ZOOM_DIR = VAL_DIR / "放大核查"
OUT = ROOT / "5_结果" / "图"
PDF_OUT = ROOT / "5_结果" / "投稿图件"

# Read-only reference to v6 figures (ONLY for side-by-side comparison sheets)
V6_ROOT = ROOT.parent / "20261217_v6六轮去AI重构与版面精修"
V6_PNG_DIR = V6_ROOT / "5_结果" / "图"
V6_PDF_DIR = V6_ROOT / "5_结果" / "投稿图件"
PAPER_ROOT = ROOT.parent.parent

# Read-only standard GS(2025)0904 world map layers
STD_MAP_ROOT = (
    ROOT.parent / "20261215_v4审读图1图3与间距重构" / "2_过程" / "std_world_map" / "commondata"
)

# ---------------------------------------------------------------------------
# Read-only upstream computational roots (NEVER modify files here)
# ---------------------------------------------------------------------------
P = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results"))
R3 = P / "计算-核心12流域批量建网与面积验证"
R6A = P / "计算-留出站同口径对照_MERIT与HydroSHEDS"
R6B = P / "计算-扩展15流域同参数建网与验证"
D2 = P / "数据-全球底图数据可用性登记"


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
# Basin name mapping (Chinese -> English) and group key mapping
# ---------------------------------------------------------------------------
EN = {
    "高韦里河": "Kaveri",
    "大盐湖流域": "Great Salt Lake",
    "罗讷河": "Rhône",
    "阿瓦什河": "Awash",
    "萨克拉门托-圣华金河": "Sacramento–San Joaquin",
    "戈达瓦里河": "Godavari",
    "锡尔河": "Syr Darya",
    "阿姆河": "Amu Darya",
    "多瑙河": "Danube",
    "格兰德河": "Rio Grande",
    "奥兰治河": "Orange",
    "赞比西河": "Zambezi",
    "叶尼塞河": "Yenisei",
    "巴拉那河": "Paraná",
    "鄂毕河": "Ob",
    "波河": "Po",
    "湄南河": "Chao Phraya",
    "莱茵河": "Rhine",
    "克里希纳河": "Krishna",
    "林波波河": "Limpopo",
    "圣弗朗西斯科河": "São Francisco",
    "科罗拉多河": "Colorado",
    "哥伦比亚河": "Columbia",
    "湄公河": "Mekong",
    "印度河": "Indus",
    "墨累-达令河": "Murray–Darling",
    "长江": "Yangtze",
    "密西西比河": "Mississippi",
}
GKEY = {"核心": "core", "扩展": "ext", "长江": "yz"}


def fmt_deg(val: float, pos: str, neg: str) -> str:
    """Format geographic degrees with strict '0°' at equator and prime meridian (never 0°N/E)."""
    if abs(val) < 1e-9:
        return "0°"
    return f"{abs(val):g}°{pos if val > 0 else neg}"
