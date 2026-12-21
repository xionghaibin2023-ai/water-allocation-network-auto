# -*- coding: utf-8 -*-
"""Unified v4 visual style foundation (Scheme A cartography + nature_hierarchy) for all 43 WRR figures.

Upgrades over fig_style_v3.py (Round-5):
  1. Scheme A Hydrology & Basin Map aesthetic (`THEME_PALETTES["H_hydrology"]` & Lock 6):
     - Multi-directional warm-ivory topographic hillshade (#ECEAE4 -> #FAF9F6 -> #FFFFFF)
       computed from 240 m DEM via memory-safe WarpedVRT downsampling (~900–1200 px wide,
       <10 MB RAM per basin, del + gc.collect()), interior extrapolation eliminating the
       50 m conditioning boundary wall, Gaussian sigma=1.0 micro-burn smoothing, [1%, 99%]
       slope percentile clipping, and 315°/270°/225° multi-azimuth shading masked strictly
       to the basin vector polygon (pure white outside, zero black boundary artifacts).
     - Receding ultra-fine computing-unit borders (#CBD3DA, alpha=0.55) with crisp medium-dark
       slate basin outer silhouette (#5E6B78).
     - Strahler-graded translucent cobalt/lake-blue rivers (#5C9BC6 -> #216194).
     - Smooth quadratic Bezier spill arcs (#3A4B5C) replacing spiky straight black rays
       (curved FancyArrowPatch arrows for F2b & <=600-edge basins; airy curved LineCollection
       for >600-edge basins preventing dark blobs).
     - High-contrast colorblind-safe two-tone nodes:
         * Reservoir node: deep-sea blue solid circle (#1B4965, crisp white outline)
         * Zone-outlet node: warm amber/terracotta solid diamond (#C86D2D, crisp white outline)
  2. Refined Lock 2 Yangtze disagreement palette (`F1 <-> F4 <-> F5`):
     - Snapping error: warm terracotta-orange (#C85A17)
     - Structural residual: deep indigo (#1F3A52), sub-origins (#1F3A52, #5A7389, #A8B9C8)
     - IWHR national route (F5 dashed opposite-arc): muted slate (#6E7A85)
  3. 100% preserved WRR compliance base:
     - Arial / DejaVu Sans TrueType embedding (pdf.fonttype = 42), FS_MIN = 6.5 pt,
       W2 = 7.48 in (190.0 mm <= 190.5 mm), strict "0°" at equator/prime meridian,
       +90° CCW latitude ticks, and read-only upstream data pointers.
"""
from __future__ import annotations

import os

import gc
import math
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
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch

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
RES_CORE12 = P / "core_12_basins"
RES_HOLDOUT = P / "holdout_hydrography_benchmarks"
RES_EXT15 = P / "extension_15_basins"
RES_MAPPING = P / "yangtze_mapping_comparison"
RES_ESTUARY = P / "estuary_and_28basins"
RES_PUBLIC = pathlib.Path(os.environ.get("WAN_DATA_ROOT", str(P / "public_inputs")))
RES_BURNING_YZ = P / "yangtze_burning_arms" / "results"
VAL_ROOT = pathlib.Path(os.environ.get("WAN_VALIDATION_ROOT", str(P / "validation")))
VAL_RULES = VAL_ROOT / "holdout_and_rules"
VAL_BURNING = VAL_ROOT / "global_burning_schemes"

# Full-coverage public Yangtze DEM (covers Taihu-Shanghai with zero clipping)
F5_FULL_DEM = RES_AUTO / "work" / "yangtze_gedtm_c20o3_full" / "dem_filled.tif"


def rd(path: pathlib.Path | str) -> pd.DataFrame:
    """Read UTF-8 CSV from read-only upstream data directories."""
    return pd.read_csv(path, encoding="utf-8-sig")


def basin_dem_path(basin_slug: str, grp: str) -> pathlib.Path:
    """Return read-only 240 m conditioned DEM path for any of the 28 study basins."""
    base = RES_CORE12 if grp in ("Core", "Yangtze") else RES_EXT15
    dem = base / "work" / basin_slug / "HR_main" / "_base" / "dem_filled.tif"
    assert dem.exists(), f"Missing basin DEM for {basin_slug} ({grp}): {dem}"
    return dem


# ---------------------------------------------------------------------------
# Unified L1-L3 neutral structural foundation (43 figures zero drift)
# ---------------------------------------------------------------------------
STYLE_MODE = "scheme_a_v4"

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
    "land": "#F3F5F6",
    "unit": "#FAF9F6",
    "unit_edge": "#CBD3DA",
    "basin_outline": "#5E6B78",
}

# ---------------------------------------------------------------------------
# 6 Cross-Figure 1:1 Semantic Entity Locks (`ENTITY_LOCKS`)
# ---------------------------------------------------------------------------
ENTITY_LOCKS: dict[str, dict] = {
    # Lock 1: F1 <-> F7 <-> F8 (5 area relative error bins)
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
    # Lock 2: F1 <-> F4 <-> F5 (Yangtze snapping error vs structural residual)
    "yangtze_decomp": {
        "figures": ("F1", "F4", "F5"),
        "snap": "#C85A17",
        "snap_soft": "#E5B48D",
        "struct": "#1F3A52",
        "struct_sub": ["#1F3A52", "#5A7389", "#A8B9C8"],
        "nat_route": "#6E7A85",
    },
    # Lock 3: F1 <-> F3c <-> F9a/b (Irrigated delta focal landform vs other 6)
    "landform_delta": {
        "figures": ("F1", "F3c", "F9a", "F9b"),
        "delta_focus": "#9E2A2B",
        "landform_other": "#62798C",
        "neither": "#3E464E",
    },
    # Lock 4: F1 <-> F3a <-> F7 (28 basin groups with redundant marker encoding)
    "basin_groups": {
        "figures": ("F1", "F3a", "F7"),
        "core": "#1B4965",
        "ext": "#2E6F7E",
        "yz": "#9E2A2B",
        "markers": {"core": "o", "ext": "^", "yz": "D"},
    },
    # Lock 5: F1 <-> F6 <-> FS3 (Unit-node mapping mechanisms)
    "mapping_mechanisms": {
        "figures": ("F1", "F6", "FS3"),
        "first": "#26466D",
        "lc": "#9E2A2B",
        "lcn": "#C87670",
        "other": "#8A96A3",
    },
    # Lock 6: F1 <-> F2a/b <-> FS7-FS34 <-> F5 (Scheme A cartographic hydrology network)
    "hydrology_map": {
        "figures": ("F1", "F2a/b", "F5", "FS7–FS34"),
        "reservoir": "#1B4965",          # Deep-sea blue solid circle (white rim)
        "zone_outlet": "#C86D2D",        # Warm amber/terracotta solid diamond (white rim)
        "river_lo": "#5C9BC6",           # Lower-order translucent cobalt blue
        "river_hi": "#216194",           # Mainstem deep lake-cobalt blue
        "river": "#3E7EAD",              # Representative mid-order legend river blue
        "spill_edge": "#3A4B5C",         # Soft slate-charcoal Bezier spill arcs
        "hillshade_lo": "#ECEAE4",       # Warm stone relief shadow
        "hillshade_mid": "#FAF9F6",      # Warm ivory relief flatland
        "hillshade_hi": "#FFFFFF",       # Pure white sunlit ridge
        "unit_fill": "#FAF9F6",          # Legend swatch matching flat ivory hillshade
        "unit_edge": "#CBD3DA",          # Receding fine gray unit outline (alpha=0.55)
        "basin_outline": "#5E6B78",      # Crisp medium-dark slate basin boundary
    },
}

# ---------------------------------------------------------------------------
# 5 Physical Theme Palettes (`THEME_PALETTES`)
# ---------------------------------------------------------------------------
THEME_PALETTES: dict[str, dict] = {
    "H_hydrology": {
        "label": "Theme H (Scheme A): Hydrology & Basin Maps (F2, F3a, F5 base, FS7–FS34)",
        "reservoir": ENTITY_LOCKS["hydrology_map"]["reservoir"],
        "zone_outlet": ENTITY_LOCKS["hydrology_map"]["zone_outlet"],
        "river_lo": ENTITY_LOCKS["hydrology_map"]["river_lo"],
        "river_hi": ENTITY_LOCKS["hydrology_map"]["river_hi"],
        "river": ENTITY_LOCKS["hydrology_map"]["river"],
        "spill_edge": ENTITY_LOCKS["hydrology_map"]["spill_edge"],
        "hillshade_stops": [
            (0.00, ENTITY_LOCKS["hydrology_map"]["hillshade_lo"]),
            (0.55, ENTITY_LOCKS["hydrology_map"]["hillshade_mid"]),
            (1.00, ENTITY_LOCKS["hydrology_map"]["hillshade_hi"]),
        ],
        "unit_fill": ENTITY_LOCKS["hydrology_map"]["unit_fill"],
        "unit_edge": ENTITY_LOCKS["hydrology_map"]["unit_edge"],
        "basin_outline": ENTITY_LOCKS["hydrology_map"]["basin_outline"],
        "matrix_stops": [
            (0.00, "#EEF4F8"),
            (0.25, "#9BC0D9"),
            (0.55, "#3A7CA5"),
            (0.82, "#1B4965"),
            (1.00, "#0D2638"),
        ],
    },
    "Y_yangtze": {
        "label": "Theme Y: Yangtze Control & Topology Experiments (F4, F5, FS6)",
        "agree": "#1F6F66",
        "agree_light": "#A3CBC5",
        "agree_mid": "#5D9F97",
        "snap": ENTITY_LOCKS["yangtze_decomp"]["snap"],
        "diag": ENTITY_LOCKS["yangtze_decomp"]["snap"],
        "diag_soft": ENTITY_LOCKS["yangtze_decomp"]["snap_soft"],
        "struct": ENTITY_LOCKS["yangtze_decomp"]["struct"],
        "struct_sub": list(ENTITY_LOCKS["yangtze_decomp"]["struct_sub"]),
        "nat_route": ENTITY_LOCKS["yangtze_decomp"]["nat_route"],
        "disagree": "#858E96",
        "lost": "#9E2A2B",
        "gained": "#1F6F66",
    },
    "M_mapping": {
        "label": "Theme M: Unit-Node Mapping Mechanisms (F6, FS3)",
        "first": ENTITY_LOCKS["mapping_mechanisms"]["first"],
        "lc": ENTITY_LOCKS["mapping_mechanisms"]["lc"],
        "lcn": ENTITY_LOCKS["mapping_mechanisms"]["lcn"],
        "other": ENTITY_LOCKS["mapping_mechanisms"]["other"],
    },
    "E_evaluation": {
        "label": "Theme E: Multi-Basin & Global Hydrography Evaluation (F7, F8, F9)",
        "this": "#1B4965",
        "hs": "#5B82A6",
        "ihu": "#894D86",
        "merit": "#8C6A2E",
        "bins": list(ENTITY_LOCKS["area_error_bins"]["bins"]),
        "shapley_snap": "#A85A17",
        "shapley_base": "#1B4965",
        "shapley_base2": "#5B82A6",
        "delta_focus": ENTITY_LOCKS["landform_delta"]["delta_focus"],
        "landform_other": ENTITY_LOCKS["landform_delta"]["landform_other"],
        "neither": ENTITY_LOCKS["landform_delta"]["neither"],
        "core": ENTITY_LOCKS["basin_groups"]["core"],
        "ext": ENTITY_LOCKS["basin_groups"]["ext"],
        "yz": ENTITY_LOCKS["basin_groups"]["yz"],
    },
    "W_workflow": {
        "label": "Theme W: 4-Row Workflow Architecture & Rule Sensitivity (F1, FS1, FS2, FS4, FS5)",
        # 4-row F1 band accents (Row 1 Blue, Row 2 Teal-Green, Row 3 Amber, Row 4 Indigo/Vermilion)
        "row1_blue": "#1B4965",
        "row2_teal": "#1F6F66",
        "row3_amber": "#B85D19",
        "row4_indigo": "#4B3F72",
        "row4_vermilion": "#9E2A2B",
        # Legacy aliases & sensitivity figures
        "input": "#1B4965",
        "preproc": "#1F6F66",
        "nodes": "#384048",
        "val28": "#4B3F72",
        "yangtze": "#B85D19",
        "primary": "#1B4965",
        "plum": "#894D86",
        "amber": "#A85A17",
        "crimson": "#9E2A2B",
        "neutral": "#858E96",
        "burn_graded": "#1F6F66",
        "burn_deep": "#1B4965",
        "burn_shallow": "#A85A17",
        "burn_none": "#9E2A2B",
        "pass_bg": "#E5F2F0",
        "pass_fg": "#1F6F66",
        "fail_bg": "#F8E7E7",
        "fail_fg": "#9E2A2B",
    },
}

# ---------------------------------------------------------------------------
# WCAG 2.1 >= 4.5:1 verified text / callout tokens on white (#FFFFFF)
# ---------------------------------------------------------------------------
TXT_TOKENS: dict[str, str] = {
    "ink": "#1F2429",
    "muted": "#56606A",
    "sea": "#1B4965",
    "this": "#1B4965",
    "hs": "#406587",
    "ihu": "#894D86",
    "merit": "#8C6A2E",
    "agree": "#1F6F66",
    "teal": "#1F6F66",
    "diag": "#A84A10",       # Darkened warm terracotta-amber (>=5.1:1 on white)
    "amber": "#A84A10",
    "struct": "#1F3A52",
    "first": "#26466D",
    "lc": "#9E2A2B",
    "crimson": "#9E2A2B",
    "delta": "#9E2A2B",
    "landform": "#62798C",
    "neither": "#3E464E",
    "core": "#1B4965",
    "ext": "#2E6F7E",
    "yz": "#9E2A2B",
    "preproc": "#165540",
    "nodes": "#384048",
    "plum": "#4B3F72",
}

# Explicit combined COLOR_SEMANTICS ledger for automated auditing
COLOR_SEMANTICS: dict[str, dict] = {
    "entity_locks": ENTITY_LOCKS,
    "theme_palettes": THEME_PALETTES,
    "neutral": NEUTRAL,
    "txt_tokens": TXT_TOKENS,
}

# ---------------------------------------------------------------------------
# Flat convenience exports across all 5 themes & 6 entity locks
# ---------------------------------------------------------------------------
C_TXT = str(NEUTRAL["ink"])
C_FRAME = str(NEUTRAL["frame"])
C_MUTED_TXT = str(NEUTRAL["muted_txt"])
C_REF = str(NEUTRAL["ref"])
C_GRID = str(NEUTRAL["grid"])
C_BAND = str(NEUTRAL["band"])
C_CONNECTOR = str(NEUTRAL["connector"])
C_LAND = str(NEUTRAL["land"])
C_UNIT = str(NEUTRAL["unit"])
C_UNIT_EDGE = str(NEUTRAL["unit_edge"])
C_BASIN_EDGE = str(NEUTRAL["basin_outline"])

# Theme H (Scheme A hydrology map)
C_RESERVOIR = THEME_PALETTES["H_hydrology"]["reservoir"]
C_OUTLET = THEME_PALETTES["H_hydrology"]["zone_outlet"]
C_RIV_LO = THEME_PALETTES["H_hydrology"]["river_lo"]
C_RIV_HI = THEME_PALETTES["H_hydrology"]["river_hi"]
C_RIV = THEME_PALETTES["H_hydrology"]["river"]
C_SPILL = THEME_PALETTES["H_hydrology"]["spill_edge"]
C_NODE = C_OUTLET
HILLSHADE_STOPS = list(THEME_PALETTES["H_hydrology"]["hillshade_stops"])
HYDRO_MATRIX_STOPS = list(THEME_PALETTES["H_hydrology"]["matrix_stops"])

# Theme E (global products, error bins, Shapley, landforms)
C_THIS = THEME_PALETTES["E_evaluation"]["this"]
C_HS = THEME_PALETTES["E_evaluation"]["hs"]
C_IHU = THEME_PALETTES["E_evaluation"]["ihu"]
C_MERIT = THEME_PALETTES["E_evaluation"]["merit"]
PRODUCTS = [
    ("this", "This study", C_THIS),
    ("hs", "HydroSHEDS", C_HS),
    ("ihu", "MERIT-IHU", C_IHU),
    ("merit", "MERIT Hydro", C_MERIT),
]
BINS = list(ENTITY_LOCKS["area_error_bins"]["bins"])
C_SHAPLEY_SNAP = THEME_PALETTES["E_evaluation"]["shapley_snap"]
C_SHAPLEY_BASE = THEME_PALETTES["E_evaluation"]["shapley_base"]
C_SHAPLEY_BASE2 = THEME_PALETTES["E_evaluation"]["shapley_base2"]

C_DELTA_FOCUS = ENTITY_LOCKS["landform_delta"]["delta_focus"]
C_LANDFORM_OTHER = ENTITY_LOCKS["landform_delta"]["landform_other"]
C_NEITHER = ENTITY_LOCKS["landform_delta"]["neither"]
LANDFORMS = [
    ("Mountain", C_LANDFORM_OTHER),
    ("Arid", C_LANDFORM_OTHER),
    ("Cold", C_LANDFORM_OTHER),
    ("Endorheic", C_LANDFORM_OTHER),
    ("Delta", C_LANDFORM_OTHER),
    ("Plain canal", C_LANDFORM_OTHER),
    ("Irrigated delta", C_DELTA_FOCUS),
]
LCOL = dict(LANDFORMS)

GROUPS = [
    ("core", "Core basins", ENTITY_LOCKS["basin_groups"]["core"]),
    ("ext", "Extension basins", ENTITY_LOCKS["basin_groups"]["ext"]),
    ("yz", "Yangtze", ENTITY_LOCKS["basin_groups"]["yz"]),
]
GCOL = {k: c for k, _, c in GROUPS}
GMARKER = dict(ENTITY_LOCKS["basin_groups"]["markers"])

# Theme Y (Yangtze control experiments)
C_AGREE = THEME_PALETTES["Y_yangtze"]["agree"]
C_AGREE_LIGHT = THEME_PALETTES["Y_yangtze"]["agree_light"]
C_AGREE_MID = THEME_PALETTES["Y_yangtze"]["agree_mid"]
C_DISAGREE = THEME_PALETTES["Y_yangtze"]["disagree"]
C_SNAP = THEME_PALETTES["Y_yangtze"]["snap"]
C_DIAG = THEME_PALETTES["Y_yangtze"]["diag"]
C_DIAG_SOFT = THEME_PALETTES["Y_yangtze"]["diag_soft"]
C_STRUCT = THEME_PALETTES["Y_yangtze"]["struct"]
STRUCT_COLS = list(THEME_PALETTES["Y_yangtze"]["struct_sub"])
C_NAT_ROUTE = THEME_PALETTES["Y_yangtze"]["nat_route"]
C_LOST = THEME_PALETTES["Y_yangtze"]["lost"]
C_GAINED = THEME_PALETTES["Y_yangtze"]["gained"]

# Theme M (mapping mechanisms)
C_FIRST = THEME_PALETTES["M_mapping"]["first"]
C_LC = THEME_PALETTES["M_mapping"]["lc"]
C_LCN = THEME_PALETTES["M_mapping"]["lcn"]
C_MAP_OTHER = THEME_PALETTES["M_mapping"]["other"]

# Theme W (workflow & rule sensitivity)
C_W_INPUT = THEME_PALETTES["W_workflow"]["input"]
C_W_PREPROC = THEME_PALETTES["W_workflow"]["preproc"]
C_W_NODES = THEME_PALETTES["W_workflow"]["nodes"]
C_W_VAL28 = THEME_PALETTES["W_workflow"]["val28"]
C_W_YANGTZE = THEME_PALETTES["W_workflow"]["yangtze"]
C_W_PRIMARY = THEME_PALETTES["W_workflow"]["primary"]
C_W_PLUM = THEME_PALETTES["W_workflow"]["plum"]
C_W_AMBER = THEME_PALETTES["W_workflow"]["amber"]
C_W_CRIMSON = THEME_PALETTES["W_workflow"]["crimson"]
C_W_NEUTRAL = THEME_PALETTES["W_workflow"]["neutral"]

# Flat WCAG text-callout aliases
C_THIS_TXT = TXT_TOKENS["this"]
C_HS_TXT = TXT_TOKENS["hs"]
C_IHU_TXT = TXT_TOKENS["ihu"]
C_MERIT_TXT = TXT_TOKENS["merit"]
C_AGREE_TXT = TXT_TOKENS["agree"]
C_DIAG_TXT = TXT_TOKENS["diag"]
C_STRUCT_TXT = TXT_TOKENS["struct"]
C_FIRST_TXT = TXT_TOKENS["first"]
C_LC_TXT = TXT_TOKENS["lc"]
C_DELTA_TXT = TXT_TOKENS["delta"]
C_NEITHER_TXT = TXT_TOKENS["neither"]
C_CORE_TXT = TXT_TOKENS["core"]
C_EXT_TXT = TXT_TOKENS["ext"]
C_YZ_TXT = TXT_TOKENS["yz"]

# ---------------------------------------------------------------------------
# Typography, physical sizing, and publication rcParams (body floor >= 6.5 pt)
# ---------------------------------------------------------------------------
W2 = 7.48           # Full WRR two-column width (190.0 mm)
W_MID = 5.59        # Medium width (142.0 mm)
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


def make_hydro_matrix_cmap() -> LinearSegmentedColormap:
    """High-contrast monochromatic deep-sea blue perceptual ramp (white=0 -> #1B4965 -> #0D2638)."""
    cmap = LinearSegmentedColormap.from_list("wrr_hydro_blue", HYDRO_MATRIX_STOPS, N=256)
    cmap.set_bad("#FFFFFF")
    return cmap


def make_hillshade_cmap() -> LinearSegmentedColormap:
    """Soft Scheme A warm-ivory topographic hillshade ramp (#ECEAE4 -> #FAF9F6 -> #FFFFFF)."""
    return LinearSegmentedColormap.from_list("scheme_a_warm_ivory", HILLSHADE_STOPS, N=256)


# ---------------------------------------------------------------------------
# Scheme A Cartographic Helpers: Multi-directional Hillshade, Rivers & Bezier Arcs
# ---------------------------------------------------------------------------
def build_scheme_a_hillshade(
    dem_path: pathlib.Path | str,
    mask_geom,
    target_crs,
    target_px_w: int = 1050,
    clip_bounds: tuple[float, float, float, float] | None = None,
    erode_px: int = 2,
    sigma: float = 1.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Compute a soft warm-ivory multi-directional hillshade RGBA strictly masked to mask_geom.

    Memory safety (Global Rule 0.3):
      - Reads only the clipped window downsampled to ~900-1200 px wide via rasterio WarpedVRT
        (<10 MB peak RAM per basin) and immediately frees all intermediate arrays via del + gc.collect().
    Boundary-wall hygiene:
      - Erodes the interior valid mask by `erode_px` pixels and extrapolates nearest interior elevation
        outward via EDT before Gaussian smoothing (sigma=1.0) and gradient calculation, completely
        eliminating the 50 m conditioning boundary wall and exterior nodata cliff artifacts.
    Illumination & palette:
      - [1%, 99%] gradient percentile clipping, 315°/270°/225° multi-azimuth weighted shading
        (weights 0.50 / 0.30 / 0.20, altitude 45°), mapped to #ECEAE4 -> #FAF9F6 -> #FFFFFF,
        with pure transparent alpha outside `mask_geom` (pure white background).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT
    from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter

    b0, b1, b2, b3 = clip_bounds if clip_bounds is not None else mask_geom.bounds
    span_x = float(b2 - b0)
    span_y = float(b3 - b1)
    assert span_x > 0 and span_y > 0, f"Invalid bounds for hillshade: {(b0, b1, b2, b3)}"

    out_w = int(np.clip(target_px_w, 600, 1200))
    out_h = int(np.clip(round(out_w * span_y / span_x), 300, 1200))
    if out_h == 1200 and span_y > span_x:
        out_w = int(np.clip(round(out_h * span_x / span_y), 300, 1200))

    # Slight 2-pixel padding around bounds so clipped edges align seamlessly
    dx_m = span_x / float(out_w)
    dy_m = span_y / float(out_h)
    eb0, eb1, eb2, eb3 = b0 - 2 * dx_m, b1 - 2 * dy_m, b2 + 2 * dx_m, b3 + 2 * dy_m
    w_tot, h_tot = out_w + 4, out_h + 4
    tr = from_bounds(eb0, eb1, eb2, eb3, w_tot, h_tot)

    with rasterio.open(dem_path) as src:
        src_nd = src.nodata
        with WarpedVRT(
            src,
            crs=target_crs,
            transform=tr,
            width=w_tot,
            height=h_tot,
            resampling=Resampling.bilinear,
            src_nodata=src_nd,
            nodata=np.nan,
            dtype="float32",
        ) as vrt:
            z = vrt.read(1).astype(np.float32)

    inside = ~geometry_mask(
        [mask_geom],
        out_shape=(h_tot, w_tot),
        transform=tr,
        invert=False,
        all_touched=False,
    )
    valid = np.isfinite(z) & (z > -450.0) & (z < 9000.0)

    # Erode 2 px inward from basin perimeter (border_value=True preserves clipped interior borders)
    if erode_px > 0:
        inner = binary_erosion(inside, iterations=erode_px, border_value=True)
        valid_core = inner & valid
        if int(valid_core.sum()) < max(100, int(0.15 * inside.sum())):
            valid_core = inside & valid
    else:
        valid_core = inside & valid

    if int(valid_core.sum()) < 16:
        # Fallback if DEM is completely missing valid interior (should never happen)
        valid_core = valid
    assert int(valid_core.sum()) > 0, f"No valid DEM pixels inside mask for {dem_path}"

    # Nearest-interior extrapolation erases boundary wall & outside nodata steps completely
    _, indices = distance_transform_edt(~valid_core, return_indices=True)
    z_clean = z[indices[0], indices[1]]
    del z, indices, valid, valid_core

    # Mild Gaussian smoothing (sigma=1.0) suppresses single-pixel stream-burning micro-grooves
    z_sm = gaussian_filter(z_clean, sigma=sigma)
    del z_clean

    # Metric gradients (north is row 0, so dz/dy_north = -d/drow)
    dz_drow, dz_dcol = np.gradient(z_sm, dy_m, dx_m)
    dz_dy = -dz_drow
    dz_dx = dz_dcol
    del z_sm, dz_drow, dz_dcol

    # [1%, 99%] slope percentile clipping strictly computed inside basin polygon
    gx_in = dz_dx[inside]
    gy_in = dz_dy[inside]
    gx_lo, gx_hi = np.percentile(gx_in, [1.0, 99.0])
    gy_lo, gy_hi = np.percentile(gy_in, [1.0, 99.0])
    gx = np.clip(dz_dx, gx_lo, gx_hi)
    gy = np.clip(dz_dy, gy_lo, gy_hi)
    del dz_dx, dz_dy, gx_in, gy_in

    # Adaptive gentle vertical exaggeration so both flat plains and alpine basins look sculpted yet airy
    grad_mag_in = np.hypot(gx[inside], gy[inside])
    p95_grad = float(np.percentile(grad_mag_in, 95.0))
    del grad_mag_in
    # Target ~0.65 tangent at 95th percentile slope, capped cleanly to avoid noisy flat-plain speckling
    z_exag = float(np.clip(0.65 / max(p95_grad, 0.0035), 2.5, 42.0))

    gx_e = gx * z_exag
    gy_e = gy * z_exag
    slope = np.arctan(np.hypot(gx_e, gy_e))
    # Aspect clockwise from north (matching standard cartographic azimuth)
    aspect = np.arctan2(gx_e, gy_e)
    del gx, gy, gx_e, gy_e

    # Multi-directional soft hillshade: 315° (0.50), 270° (0.30), 225° (0.20), altitude 45°
    alt_rad = math.radians(45.0)
    sin_alt, cos_alt = math.sin(alt_rad), math.cos(alt_rad)
    sin_sl, cos_sl = np.sin(slope), np.cos(slope)
    hs = np.zeros_like(slope, dtype=np.float32)
    for az_deg, wt in ((315.0, 0.50), (270.0, 0.30), (225.0, 0.20)):
        az_rad = math.radians(az_deg)
        ill = sin_alt * cos_sl + cos_alt * sin_sl * np.cos(az_rad - aspect)
        hs += wt * np.clip(ill, 0.0, 1.0)
    del slope, aspect, sin_sl, cos_sl

    # Soft contrast stretch around flatland value (~0.707) -> centered gently in warm ivory ramp
    hs_in = hs[inside]
    h_lo, h_hi = np.percentile(hs_in, [2.0, 98.0])
    del hs_in
    if (h_hi - h_lo) < 0.06:
        # Ultra-flat basin: keep gently near warm ivory midpoint (0.55)
        hs_norm = np.clip(0.55 + (hs - float(np.median(hs[inside]))) * 3.0, 0.20, 0.85)
    else:
        # Map [h_lo, h_hi] -> [0.02, 0.98]
        hs_norm = np.clip((hs - h_lo) / (h_hi - h_lo) * 0.96 + 0.02, 0.0, 1.0)
    del hs

    cmap = make_hillshade_cmap()
    rgba = (cmap(hs_norm) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    del hs_norm, inside
    gc.collect()

    extent = (eb0, eb2, eb1, eb3)
    return rgba, extent


def strahler_river_colors(orders: np.ndarray, min_ord: int) -> list[tuple[float, float, float]]:
    """Return Strahler-graded translucent cobalt/lake-blue colors (#5C9BC6 -> #216194)."""
    c_lo = np.array(to_rgb(C_RIV_LO), dtype=float)
    c_hi = np.array(to_rgb(C_RIV_HI), dtype=float)
    span = max(3.0, float(np.max(orders) - min_ord)) if len(orders) else 3.0
    t = np.clip((orders.astype(float) - float(min_ord)) / span, 0.0, 1.0)
    return [tuple(c_lo * (1.0 - tv) + c_hi * tv) for tv in t]


def bezier_arc_points(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rad: float = 0.14,
    n_pts: int = 14,
) -> np.ndarray:
    """Evaluate a smooth quadratic Bezier arc between p0 and p1 with signed curvature rad."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    # Control point offset perpendicular to chord (matches matplotlib arc3 convention)
    cx = mx - rad * dy
    cy = my + rad * dx
    t = np.linspace(0.0, 1.0, n_pts)[:, None]
    omt = 1.0 - t
    pts = (
        (omt * omt) * np.array([[x0, y0]])
        + (2.0 * omt * t) * np.array([[cx, cy]])
        + (t * t) * np.array([[x1, y1]])
    )
    return pts


def draw_curved_spill_edges(
    ax: plt.Axes,
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
    with_arrows: bool = True,
    rad: float = 0.14,
    color: str = C_SPILL,
    lw: float = 0.50,
    alpha: float = 0.72,
    mutation_scale: float = 4.6,
    shrink_a: float = 1.8,
    shrink_b: float = 2.2,
    zorder: float = 3.0,
) -> None:
    """Draw smooth Scheme A quadratic Bezier spill arcs (arrows when sparse, LineCollection when dense)."""
    if not segs:
        return
    if with_arrows:
        for p0, p1 in segs:
            patch = FancyArrowPatch(
                posA=p0,
                posB=p1,
                connectionstyle=f"arc3,rad={rad:.3f}",
                arrowstyle="-|>",
                color=color,
                linewidth=lw,
                alpha=alpha,
                mutation_scale=mutation_scale,
                shrinkA=shrink_a,
                shrinkB=shrink_b,
                zorder=zorder,
            )
            ax.add_patch(patch)
    else:
        curves = [bezier_arc_points(p0, p1, rad=rad, n_pts=14) for p0, p1 in segs]
        ax.add_collection(
            LineCollection(
                curves,
                colors=color,
                linewidths=lw,
                alpha=alpha,
                capstyle="round",
                zorder=zorder,
            )
        )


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
    alpha: float = 0.88,
    pad: float = 0.8,
    facecolor: str = "white",
    edgecolor: str = "none",
) -> dict:
    """Subtle white translucent bbox halo preventing reference/grid lines from crossing text."""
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
    """Export 600 dpi PNG + TrueType PDF + optional preview PNG, asserting width <= 190.5 mm."""
    w_in, h_in = fig.get_size_inches()
    w_mm, h_mm = w_in * 25.4, h_in * 25.4
    assert w_mm <= MAX_WIDTH_MM, f"Figure width {w_mm:.2f} mm exceeds {MAX_WIDTH_MM} mm limit"

    out_p = pathlib.Path(out_dir) if out_dir is not None else OUT
    pdf_p = pathlib.Path(pdf_dir) if pdf_dir is not None else PDF_OUT
    out_p.mkdir(parents=True, exist_ok=True)
    pdf_p.mkdir(parents=True, exist_ok=True)

    png_path = out_p / f"{stem}.png"
    pdf_path = pdf_p / f"{pdf_name or stem}.pdf"

    save_kw = {"pad_inches": 0.04}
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


def lonlat_ticks(
    ax: plt.Axes,
    crs,
    step_lon: float | None = None,
    step_lat: float | None = None,
    fs: float = 6.5,
    grid: bool = True,
    global_map: bool = False,
) -> None:
    """Add geographic lon/lat edge ticks (latitude +90 deg CCW, strict 0°) and subtle graticule."""
    assert fs >= FS_MIN, f"lonlat_ticks fontsize {fs} < {FS_MIN}"
    from pyproj import Transformer

    tf = Transformer.from_crs(crs, 4326, always_xy=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs = np.linspace(x0, x1, 600)
    ys = np.linspace(y0, y1, 600)
    lonb, latb = tf.transform(xs, np.full_like(xs, y0))
    lonl, latl = tf.transform(np.full_like(ys, x0), ys)
    lont, latt = tf.transform(xs, np.full_like(xs, y1))
    lonr, latr = tf.transform(np.full_like(ys, x1), ys)
    fin = lambda a, b: np.isfinite(a) & np.isfinite(b)
    mb, ml = fin(lonb, latb), fin(lonl, latl)
    allon = np.concatenate([lonb[mb], lonl[ml], lont[fin(lont, latt)], lonr[fin(lonr, latr)]])
    allat = np.concatenate([latb[mb], latl[ml], latt[fin(lont, latt)], latr[fin(lonr, latr)]])

    def nice(span: float, n: int = 4) -> float:
        for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 60):
            if span / v <= n + 1:
                return v
        return 60

    step_lon = step_lon or nice(float(np.ptp(allon)))
    step_lat = step_lat or nice(float(np.ptp(allat)))

    def edge_ticks(coord: np.ndarray, val: np.ndarray, step: float) -> list[tuple[float, float]]:
        o = np.argsort(val)
        v = val[o]
        ticks = []
        for L in np.arange(np.ceil(v.min() / step) * step, v.max() + 1e-9, step):
            L_clean = 0.0 if abs(L) < 1e-9 else float(L)
            hits = np.where(np.diff(np.sign(val - L_clean)) != 0)[0]
            if len(hits):
                i = hits[0]
                t = (L_clean - val[i]) / (val[i + 1] - val[i])
                ticks.append((float(coord[i] + t * (coord[i + 1] - coord[i])), L_clean))
        return ticks

    xt = edge_ticks(xs[mb], lonb[mb], step_lon)
    yt = edge_ticks(ys[ml], latl[ml], step_lat)
    if global_map:
        inv0 = Transformer.from_crs(crs, 4326, always_xy=True)
        fw = Transformer.from_crs(4326, crs, always_xy=True)
        _, lat_ref = inv0.transform(0.0, y0 + 0.02 * (y1 - y0))
        xt = [
            (float(fw.transform(L, lat_ref)[0]), 0.0 if abs(L) < 1e-9 else float(L))
            for L in np.arange(-180, 181, step_lon)
            if x0 <= fw.transform(L, lat_ref)[0] <= x1
        ]
        xt = [t for t in xt if abs(t[1]) < 180]

    xlabels = [fmt_deg(t[1], "E", "W") for t in xt]
    ylabels = [fmt_deg(t[1], "N", "S") for t in yt]
    for lbl in xlabels + ylabels:
        assert lbl not in ("0°N", "0°S", "0°E", "0°W"), f"Illegal zero-degree label: {lbl}"

    ax.set_xticks([t[0] for t in xt])
    ax.set_xticklabels(xlabels, fontsize=fs)
    ax.set_yticks([t[0] for t in yt])
    ax.set_yticklabels(ylabels, fontsize=fs, rotation=90, va="center")
    ax.tick_params(axis="x", length=2.2, width=0.55, pad=1.5)
    ax.tick_params(axis="y", length=2.2, width=0.55, pad=1.5, labelrotation=90)
    if grid:
        inv = Transformer.from_crs(4326, crs, always_xy=True)
        la = np.linspace(allat.min() - 1, allat.max() + 1, 200)
        lo = np.linspace(allon.min() - 1, allon.max() + 1, 200)
        for _, L in xt:
            X, Y = inv.transform(np.full_like(la, L), la)
            ok = np.isfinite(X) & np.isfinite(Y)
            ax.plot(X[ok], Y[ok], color=C_GRID, lw=0.45, zorder=0.5)
        for _, L in yt:
            X, Y = inv.transform(lo, np.full_like(lo, L))
            ok = np.isfinite(X) & np.isfinite(Y)
            ax.plot(X[ok], Y[ok], color=C_GRID, lw=0.45, zorder=0.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
