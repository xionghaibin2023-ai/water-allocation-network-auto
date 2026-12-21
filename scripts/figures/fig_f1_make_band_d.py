# -*- coding: utf-8 -*-
"""Stage-1 EasyPlot locked transparent 3-panel Matplotlib attribution band for WRR Figure 1(d).

Features:
  1. Dynamic upstream CSV reading & pre-plot fidelity assertions from WAN_RESULTS_ROOT.
  2. Uses 'MERIT Hydro' on D2 y-axis (unambiguous against MERIT-IHU in Tables 1 and 3).
  3. Calibrated '0 / 50 / 100%' x-axis tick labels on BOTH D1b (297 units) and D2 (1,173 core: Shapley),
     with adjusted vertical geometry ensuring whitespace above the Snapping / Grid legend.
  4. Uses vendored local helper `f1_helpers/easyplot_composite_py.py` (100% self-contained).
"""
from __future__ import annotations

import os

import csv
import pathlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
HELPERS = HERE / "f1_helpers"
FIG_OUT = pathlib.Path(os.environ.get("WAN_FIG_OUTPUT_DIR", str(REPO_ROOT / "outputs" / "figures")))
OUT_DIR = FIG_OUT / "stage1_data_slices"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HELPERS))

from easyplot_composite_py import export_svg_data_panel, normalize_chem_label

# ---------------------------------------------------------------------------
# 1. Dynamic Upstream CSV Reading & Pre-Plot Fidelity Assertions
# ---------------------------------------------------------------------------
RESULTS_ROOT = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results"))
YZ_ERR_CSV = RESULTS_ROOT / "yangtze_benchmark" / "yangtze_error_decomposition.csv"
MAP_SUM_CSV = RESULTS_ROOT / "yangtze_mapping_comparison" / "mapping_summary.csv"
HOLD_PROD_CSV = RESULTS_ROOT / "holdout_hydrography_benchmarks" / "holdout_four_products.csv"
BASIN_TYP_CSV = RESULTS_ROOT / "extension_15_basins" / "basin_landscape_summary.csv"

with YZ_ERR_CSV.open("r", encoding="utf-8-sig") as f:
    _yz_err = {r["scope"].strip(): r for r in csv.DictReader(f)}["Whole basin"]
N_TOTAL_EDGES = int(_yz_err["regular_edges"])
N_AGREE = int(_yz_err["global_agree"])
N_SNAP = int(_yz_err["snapping_eliminable"])
N_STRUCT = int(_yz_err["structural_residual"])
P_ADOPT = N_AGREE / N_TOTAL_EDGES * 100.0
assert (N_TOTAL_EDGES, N_AGREE, N_SNAP, N_STRUCT) == (414, 339, 51, 24)
assert abs(P_ADOPT - 81.884) < 0.05

with MAP_SUM_CSV.open("r", encoding="utf-8-sig") as f:
    _map_sum = {r["scheme_label"].strip(): r for r in csv.DictReader(f) if r["scope"].strip() == "Whole basin"}
P_FIRST = float(_map_sum["first_r1000"]["dominant_share_agreement"]) * 100.0
P_BEST16 = float(_map_sum["orig_t1000_k10000_r1000"]["dominant_share_agreement"]) * 100.0
P_LEAST = float(_map_sum["orig_t10000_k10000_r1000"]["dominant_share_agreement"]) * 100.0
assert abs(P_FIRST - 73.7) < 0.1 and abs(P_BEST16 - 57.2) < 0.1 and abs(P_LEAST - 39.7) < 0.1

UNIT_ROWS = [
    {"label": "First-arrival", "val": round(P_FIRST, 1)},
    {"label": "Best-16", "val": round(P_BEST16, 1)},
    {"label": "Least-cost", "val": round(P_LEAST, 1)},
]

with HOLD_PROD_CSV.open("r", encoding="utf-8-sig") as f:
    _hold_rows = list(csv.DictReader(f))
_pct10 = {
    r["scheme"].strip(): float(r["share_le10"]) * 100.0
    for r in _hold_rows
    if r["scope_level"].strip() == "overall" and r["scope"].strip() == "all" and r["gauge_count"].strip() == "1173"
}
_f00, _f01_hs, _f01_me = _pct10["THIS_NEAREST"], _pct10["HS_NEAREST"], _pct10["MERIT_NEAREST"]
_f10, _f11_hs, _f11_me = _pct10["THIS_GUIDED"], _pct10["HS_GUIDED"], _pct10["MERIT_GUIDED"]
SH_ME_SNAP = 100.0 * 0.5 * ((_f10 - _f00) + (_f11_me - _f01_me)) / (_f11_me - _f00)
SH_HS_SNAP = 100.0 * 0.5 * ((_f10 - _f00) + (_f11_hs - _f01_hs)) / (_f11_hs - _f00)
SHAPLEY_MERIT = (round(SH_ME_SNAP, 1), round(100.0 - SH_ME_SNAP, 1))
SHAPLEY_HS = (round(SH_HS_SNAP, 1), round(100.0 - SH_HS_SNAP, 1))
assert abs(SHAPLEY_MERIT[0] - 73.1) < 0.15 and abs(SHAPLEY_HS[0] - 82.9) < 0.15

_scale = {
    r["scope"].strip(): float(r["share_le10"]) * 100.0
    for r in _hold_rows
    if r["scheme"].strip() == "THIS_NEAREST" and r["scope_level"].strip() != "stratum"
}
SCALE_TIERS = [
    ("<100", round(_scale["<100"], 1)),
    ("100–1k", round(_scale["100–1000"], 1)),
    ("1k–5k", round(_scale["1000–5000"], 1)),
    ("≥5k", round(_scale["≥5000"], 1)),
]
assert abs(SCALE_TIERS[0][1] - 29.8) < 0.1 and abs(SCALE_TIERS[3][1] - 84.0) < 0.1

with BASIN_TYP_CSV.open("r", encoding="utf-8-sig") as f:
    _ty28 = {r["landscape_type"].strip(): r for r in csv.DictReader(f) if r["scope"].strip() == "28_basins"}
ALL_BASELINE = round(float(_ty28["All"]["holdout_share_le10"]) * 100.0, 1)
DELTA_PCT = round(float(_ty28["Irrigated delta"]["holdout_share_le10"]) * 100.0, 1)
assert abs(ALL_BASELINE - 70.1) < 0.1 and abs(DELTA_PCT - 65.5) < 0.1

# ---------------------------------------------------------------------------
# 2. WRR Scheme A Palette Lock & Editorial Matplotlib rcParams
# ---------------------------------------------------------------------------
NAVY = "#1B4965"
NAVY_VIVID = "#246A92"
SLATE_MID = "#487B9B"
ORANGE = "#D96B27"
ORANGE_TEXT = "#B85316"
TEAL = "#1F8278"
TEAL_DARK = "#18665E"
CRIMSON = "#A62639"
INK = "#1E293B"
MUTED = "#475569"
SLATE_LINE = "#64748B"
GRID_DOT = "#CBD5E1"
WARM_BAND = "#FDF2E9"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.72,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Exact 1:1 physical mm sizing for 1542 x 264 SVG units in 1600 x 1188 @ 180 mm
W_SVG, H_SVG = 1542.0, 264.0
W_MM = W_SVG / 1600.0 * 180.0   # 173.475 mm
H_MM = H_SVG / 1600.0 * 180.0   # 29.700 mm

fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
fig.patch.set_alpha(0.0)


def add_aspect_circle(ax, cx: float, cy: float, r_pt: float, **kwargs) -> None:
    fig_ = ax.figure
    bbox = ax.get_window_extent().transformed(fig_.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = r_pt * (x1 - x0) / w_pt
    ry = r_pt * (y1 - y0) / h_pt
    ax.add_patch(Ellipse((cx, cy), width=2.0 * rx, height=2.0 * ry, **kwargs))


def add_aspect_diamond(ax, cx: float, cy: float, r_pt: float, **kwargs) -> None:
    fig_ = ax.figure
    bbox = ax.get_window_extent().transformed(fig_.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = r_pt * (x1 - x0) / w_pt
    ry = r_pt * (y1 - y0) / h_pt
    pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
    ax.add_patch(Polygon(pts, closed=True, **kwargs))


def add_aspect_square(ax, cx: float, cy: float, r_pt: float, **kwargs) -> None:
    fig_ = ax.figure
    bbox = ax.get_window_extent().transformed(fig_.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = r_pt * (x1 - x0) / w_pt
    ry = r_pt * (y1 - y0) / h_pt
    pts = [(cx - rx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry)]
    ax.add_patch(Polygon(pts, closed=True, **kwargs))


# ---------------------------------------------------------------------------
# 3. Sub-panel D1a: Yangtze 414 Spill-Edge Stacked Bar (top-left)
# ---------------------------------------------------------------------------
ax_d1a = fig.add_axes([0.004, 0.725, 0.314, 0.145])
ax_d1a.set_facecolor("none")
for sp in ax_d1a.spines.values():
    sp.set_visible(False)

ax_d1a.barh([0], [N_AGREE], height=0.88, color=TEAL, edgecolor="#FFFFFF", linewidth=1.0)
ax_d1a.barh([0], [N_SNAP], left=[N_AGREE], height=0.88, color=ORANGE, edgecolor="#FFFFFF", linewidth=1.0)
ax_d1a.barh([0], [N_STRUCT], left=[N_AGREE + N_SNAP], height=0.88, color=NAVY, edgecolor="#FFFFFF", linewidth=1.0)

ax_d1a.text(N_AGREE / 2.0, 0.0, f"{N_AGREE}", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF")
ax_d1a.text(N_AGREE + N_SNAP / 2.0, 0.0, f"{N_SNAP}", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#FFFFFF")
ax_d1a.text(N_AGREE + N_SNAP + N_STRUCT / 2.0, 0.0, f"{N_STRUCT}", ha="center", va="center", fontsize=6.55, fontweight="bold", color="#FFFFFF")

ax_d1a.text(0.0, 0.68, f"Yangtze {N_TOTAL_EDGES} edges", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)
ax_d1a.text(float(N_TOTAL_EDGES), 0.68, f"{P_ADOPT:.1f}%", ha="right", va="bottom", fontsize=6.9, fontweight="bold", color=TEAL_DARK)

ax_d1a.set_xlim(0, N_TOTAL_EDGES)
ax_d1a.set_ylim(-0.62, 0.62)
ax_d1a.set_xticks([])
ax_d1a.set_yticks([])

# ---------------------------------------------------------------------------
# 4. Sub-panel D1b: 297 Computing Units Lollipop (with calibrated 0/50/100% ticks!)
# ---------------------------------------------------------------------------
ax_d1b = fig.add_axes([0.095, 0.165, 0.168, 0.425])
ax_d1b.set_facecolor("none")

ys = np.array([2.0, 1.0, 0.0])
ax_d1b.set_xlim(0, 100)
ax_d1b.set_ylim(-0.55, 2.55)
ax_d1b.axvline(50.0, color=GRID_DOT, linestyle=":", linewidth=0.70, zorder=1)
ax_d1b.axvline(100.0, color=GRID_DOT, linestyle=":", linewidth=0.70, zorder=1)

# Row 0: First-arrival
ax_d1b.plot([0, UNIT_ROWS[0]["val"]], [ys[0], ys[0]], color=NAVY_VIVID, linewidth=1.7, solid_capstyle="butt", zorder=2)
add_aspect_circle(ax_d1b, UNIT_ROWS[0]["val"], ys[0], 2.75, facecolor=NAVY_VIVID, edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
ax_d1b.text(106.0, ys[0], f"{UNIT_ROWS[0]['val']:.1f}%", ha="left", va="center", fontsize=6.7, fontweight="bold", color=NAVY)

# Row 1: Best-16
ax_d1b.plot([0, UNIT_ROWS[1]["val"]], [ys[1], ys[1]], color=ORANGE, linewidth=1.55, linestyle=(0, (3.2, 2.0)), zorder=2)
add_aspect_diamond(ax_d1b, UNIT_ROWS[1]["val"], ys[1], 3.15, facecolor=ORANGE, edgecolor="#FFFFFF", linewidth=0.6, zorder=4)
ax_d1b.text(106.0, ys[1], f"{UNIT_ROWS[1]['val']:.1f}%", ha="left", va="center", fontsize=6.65, color=ORANGE_TEXT)

# Row 2: Least-cost
ax_d1b.plot([0, UNIT_ROWS[2]["val"]], [ys[2], ys[2]], color=SLATE_LINE, linewidth=1.45, solid_capstyle="butt", zorder=2)
add_aspect_square(ax_d1b, UNIT_ROWS[2]["val"], ys[2], 2.45, facecolor="#FFFFFF", edgecolor=ORANGE, linewidth=1.15, zorder=4)
ax_d1b.text(106.0, ys[2], f"{UNIT_ROWS[2]['val']:.1f}%", ha="left", va="center", fontsize=6.65, color=MUTED)

ax_d1b.set_yticks(ys)
ax_d1b.set_yticklabels([r["label"] for r in UNIT_ROWS], fontsize=6.7)
for idx_lbl, lbl in enumerate(ax_d1b.get_yticklabels()):
    lbl.set_color(INK if idx_lbl == 0 else MUTED)
    lbl.set_fontweight("bold" if idx_lbl == 0 else "normal")
ax_d1b.tick_params(axis="y", length=0, pad=4)

ax_d1b.set_xticks([0, 50, 100])
ax_d1b.set_xticklabels(["0", "50", "100%"], fontsize=6.55, color=MUTED)
ax_d1b.tick_params(axis="x", length=2.6, pad=2.2)
ax_d1b.text(-54.0, 2.74, "297 units", ha="left", va="bottom", fontsize=6.85, fontweight="bold", color=NAVY)

# ---------------------------------------------------------------------------
# 5. Sub-panel D2: 1,173 Core Shapley Attribution (MERIT Hydro + 0/50/100% ticks!)
# ---------------------------------------------------------------------------
ax_d2 = fig.add_axes([0.450, 0.305, 0.172, 0.515])
ax_d2.set_facecolor("none")

y2 = np.array([1.0, 0.0])
ax_d2.set_xlim(0, 100)
ax_d2.set_ylim(-0.55, 1.52)
ax_d2.axvline(50.0, color=GRID_DOT, linestyle=":", linewidth=0.70, zorder=1)
ax_d2.axvline(100.0, color=GRID_DOT, linestyle=":", linewidth=0.70, zorder=1)

ax_d2.barh(y2, [SHAPLEY_MERIT[0], SHAPLEY_HS[0]], height=0.58, color=ORANGE, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
ax_d2.barh(y2, [SHAPLEY_MERIT[1], SHAPLEY_HS[1]], left=[SHAPLEY_MERIT[0], SHAPLEY_HS[0]], height=0.58,
           color=[NAVY_VIVID, SLATE_MID], edgecolor="#FFFFFF", linewidth=1.0, zorder=3)

ax_d2.text(SHAPLEY_MERIT[0] / 2.0, y2[0], f"{round(SHAPLEY_MERIT[0])}%", ha="center", va="center", fontsize=6.75, fontweight="bold", color="#FFFFFF", zorder=4)
ax_d2.text(SHAPLEY_MERIT[0] + SHAPLEY_MERIT[1] / 2.0, y2[0], f"{round(SHAPLEY_MERIT[1])}%", ha="center", va="center", fontsize=6.65, fontweight="bold", color="#FFFFFF", zorder=4)
ax_d2.text(SHAPLEY_HS[0] / 2.0, y2[1], f"{round(SHAPLEY_HS[0])}%", ha="center", va="center", fontsize=6.75, fontweight="bold", color="#FFFFFF", zorder=4)
ax_d2.text(SHAPLEY_HS[0] + SHAPLEY_HS[1] / 2.0, y2[1], f"{round(SHAPLEY_HS[1])}%", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#FFFFFF", zorder=4)

ax_d2.set_yticks(y2)
ax_d2.set_yticklabels(["MERIT Hydro", "HydroSHEDS"], fontsize=6.65, fontweight="bold", color=INK)
ax_d2.tick_params(axis="y", length=0, pad=4.5)
ax_d2.set_xticks([0, 50, 100])
ax_d2.set_xticklabels(["0", "50", "100%"], fontsize=6.55, color=MUTED)
ax_d2.tick_params(axis="x", length=2.6, pad=2.0)
ax_d2.text(-52.0, 1.70, "1,173 core: Shapley", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color=NAVY)

# Clean inline legend swatches safely BELOW the 0/50/100% tick labels (zero overlap!)
ax_d2.add_patch(Rectangle((-2.0, -1.52), 8.5, 0.25, facecolor=ORANGE, edgecolor="none", clip_on=False))
ax_d2.text(9.5, -1.395, "Snapping", ha="left", va="center", fontsize=6.65, fontweight="bold", color=INK, clip_on=False)
ax_d2.add_patch(Rectangle((58.0, -1.52), 8.5, 0.25, facecolor=NAVY_VIVID, edgecolor="none", clip_on=False))
ax_d2.text(69.5, -1.395, "Grid", ha="left", va="center", fontsize=6.65, color=INK, clip_on=False)

# ---------------------------------------------------------------------------
# 6. Sub-panel D3: Catchment-Scale Curve (1,173 core) + 1,891 All & Irrigated Delta
# ---------------------------------------------------------------------------
ax_d3 = fig.add_axes([0.698, 0.165, 0.162, 0.650])
ax_d3.set_facecolor("none")

xs3 = np.arange(4, dtype=float)
vals3 = [v for _, v in SCALE_TIERS]
labels3 = [k for k, _ in SCALE_TIERS]

ax_d3.set_xlim(-0.42, 3.35)
ax_d3.set_ylim(0, 100)

ax_d3.axvspan(-0.42, 0.44, color=WARM_BAND, zorder=0)
ax_d3.axhline(50.0, color=GRID_DOT, linestyle=":", linewidth=0.70, zorder=1)
ax_d3.axhline(ALL_BASELINE, color=SLATE_LINE, linestyle="--", linewidth=1.0, zorder=2)

ax_d3.plot(xs3, vals3, color=NAVY_VIVID, linewidth=1.85, zorder=3)
for cx, cy in zip(xs3, vals3):
    add_aspect_circle(ax_d3, cx, cy, 2.85, facecolor=NAVY_VIVID, edgecolor="#FFFFFF", linewidth=0.75, zorder=4)

ax_d3.text(0.20, 21.5, f"{vals3[0]:.1f}%", ha="left", va="top", fontsize=6.65, fontweight="bold", color=NAVY)
ax_d3.text(3.05, vals3[3] + 6.5, f"{vals3[3]:.1f}% (core)", ha="right", va="bottom", fontsize=6.65, fontweight="bold", color=NAVY)

ax_d3.set_xticks(xs3)
ax_d3.set_xticklabels(labels3, fontsize=6.55, color=MUTED)
ax_d3.tick_params(axis="x", length=2.4, pad=2.5)
ax_d3.set_yticks([0, 50, 100])
ax_d3.set_yticklabels(["0", "", "100%"], fontsize=6.55, color=MUTED)
ax_d3.tick_params(axis="y", length=2.6, pad=2.5)

ax_d3.text(-0.98, 109.0, normalize_chem_label("Hold-out ≤10% (km²)"), ha="left", va="bottom",
           fontsize=6.9, fontweight="bold", color=CRIMSON, clip_on=False)

ax_d3.plot([3.35, 3.52], [ALL_BASELINE, ALL_BASELINE], color=SLATE_LINE, linestyle="--", linewidth=1.0, clip_on=False)
ax_d3.text(3.60, ALL_BASELINE, f"1,891 all: {ALL_BASELINE:.1f}%", ha="left", va="center",
           fontsize=6.65, fontweight="bold", color=INK, clip_on=False)

ax_d3.add_patch(Rectangle((3.60, 8.0), 0.11, 36.0, facecolor=CRIMSON, edgecolor="none", clip_on=False))
ax_d3.text(3.81, 35.5, "Irrigated delta", ha="left", va="center",
           fontsize=6.65, fontweight="bold", color=CRIMSON, clip_on=False)
ax_d3.text(3.81, 15.5, f"{DELTA_PCT:.1f}% (p=0.046)", ha="left", va="center",
           fontsize=6.6, color=CRIMSON, clip_on=False)

# ---------------------------------------------------------------------------
# 7. Export Gate-E SHA-256 Tamper-Evident Transparent SVG + Preview PNG
# ---------------------------------------------------------------------------
svg_out = OUT_DIR / "band_d_attribution.svg"
man_out = OUT_DIR / "band_d_attribution.manifest.json"
png_preview = OUT_DIR / "band_d_preview.png"

fig.savefig(png_preview, dpi=300, facecolor="#FFFFFF")
manifest = export_svg_data_panel(
    fig,
    svg_path=svg_out,
    panel_ids={
        "d1_edges": ax_d1a,
        "d1_units": ax_d1b,
        "d2_shapley": ax_d2,
        "d3_scale": ax_d3,
    },
    manifest_path=man_out,
    transparent=True,
)
plt.close(fig)

print(f"[OK] Exported v8 locked Band (d) -> {svg_out}")
print("Panels locked:", list((manifest.get("panels") or {}).keys()))
