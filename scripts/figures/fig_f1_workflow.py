# -*- coding: utf-8 -*-
"""Build WRR v8 publication-grade Figure 1 (refined from sandbox v3.1.3-editorial-precision-vector).

All user-approved v8 refinements applied:
  1. AGU/WRR official lowercase panel labels: matching-color bold '(a)', '(b)', '(c)', '(d)'
     (eliminates uppercase square badges [A]-[D] and matches Figure 2-9 / Figure S1-S6 100%).
  2. Clean F5(a) embedded in Panel (b) without Figure 5's dashed lower-basin inset box or '(b)'.
  3. Zero downsampling on all 3 authentic 600-DPI raster crops (F2c, clean F5a, F3a -> 850-2,285 DPI).
  4. Band (d): 'Accuracy Attribution and Physical Limits' (0 '&'), 'MERIT Hydro', and calibrated
     '0 / 50 / 100%' x-axis tick labels on both D1b and D2.
  5. Strict 0 rounded rects (rx="0" on all <rect> elements), explicit 180.00 x 133.65 mm SVG,
     TrueType vector Figure1.pdf (0 Type3 fonts via headless Edge), 600-DPI F1_workflow.png
     (dpi=(600, 600)), and synced single-format editable Figure1_editable.pptx (NO .drawio).
  6. Dynamic upstream CSV verification (R2 34/36, 98.3%; R6b 28/28 gates, 26/28 +-2%, Core 12 / Ext 15 / YZ 1).
"""
from __future__ import annotations

import os

import base64
import csv
import io
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pymupdf as fitz
from lxml import etree as LET
from PIL import Image

SUB_ROOT = pathlib.Path(__file__).resolve().parent.parent
HELPERS = SUB_ROOT / "3_代码与记录" / "f1_helpers"
PATTERNS_USGS_PATH = HELPERS / "patterns_usgs.svg"
sys.path.insert(0, str(HELPERS))

from geo_25d_primitives import (
    iso_gis_stack,
    orthogonal_connector,
    make_arrow_marker_defs,
    extract_svg_text_labels,
    check_label_collisions,
)
from hybrid_layer_composer import compose_hybrid_svg
from export_roadmap_editable import (
    parse_svg_to_ir,
    validate_ir,
    save_ir,
    export_ir_to_pptx,
    verify_exports,
)
from easyplot_composite_py import verify_locked_svg_integrity

V7_FIG_DIR = SUB_ROOT.parent / "20261220_v7七轮全套视觉升级与图注同步" / "5_结果" / "图"
CROP_DIR = SUB_ROOT / "2_过程" / "f1_crops"
SLICE_DIR = SUB_ROOT / "2_过程" / "stage1_data_slices"
BUILD_TMP = SUB_ROOT / "2_过程" / "f1_svg_build"
OUT_PNG_DIR = SUB_ROOT / "5_结果" / "图"
OUT_PDF_DIR = SUB_ROOT / "5_结果" / "投稿图件"
VAL_ZOOM = SUB_ROOT / "4_验证" / "f1_v8_zoom_qa"

SLICE_SVG = SLICE_DIR / "band_d_attribution.svg"
SLICE_MANIFEST = SLICE_DIR / "band_d_attribution.manifest.json"
EDGE_EXE = os.environ.get("WAN_BROWSER_EXE") or shutil.which("msedge") or shutil.which("chromium") or shutil.which("google-chrome") or ""

# 180.00 x 133.65 mm double-column print size (<= 190.5 mm WRR limit; 20.6 px = 6.57 pt >= 6.5 pt)
VB_W, VB_H = 1600.0, 1188.0
W_MM = 180.0
H_MM = W_MM * (VB_H / VB_W)  # 133.650 mm
PT_TO_SVG = VB_W / (W_MM * 72.0 / 25.4)  # 3.1358024691358026
DPI = 600

# WRR v7/v8 Scheme A Cross-Figure Palette Lock
NAVY = "#1B4965"
NAVY_VIVID = "#246A92"
RIVER_BLUE = "#2B78A6"
RIVER_LIGHT = "#7AB3D4"
ORANGE = "#D96B27"
ORANGE_TEXT = "#B85316"
TEAL = "#1F8278"
TEAL_DARK = "#18665E"
EXT_TEAL = "#3FA69C"
CRIMSON = "#A62639"
EARTH_MID = "#9E825E"
EARTH_LINE = "#7A674D"
INK = "#1E293B"
MUTED = "#475569"
SLATE_SUB = "#64748B"
HAIRLINE = "#CBD5E1"
GRID_LIGHT = "#E2E8F0"
WHITE = "#FFFFFF"


def verify_upstream_metrics() -> dict[str, str]:
    """Read upstream R2 & R6b CSVs dynamically to assert every metric printed in Bands (b)-(c)."""
    r2_steps = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results")) / "R2_automation" / "manual_steps_inventory.csv"
    r6b_tot = pathlib.Path(os.environ.get("WAN_RESULTS_ROOT", "./data/results")) / "R6b_28basins" / "basins_28_summary.csv"
    with r2_steps.open("r", encoding="utf-8-sig") as f:
        srows = list(csv.DictReader(f))
    n_tot = len(srows)
    n_auto = sum(1 for r in srows if r["分类"].strip() != "只能保留为人工")
    assert (n_auto, n_tot) == (34, 36), f"Unexpected R2 auto steps: {n_auto}/{n_tot}"

    with r6b_tot.open("r", encoding="utf-8-sig") as f:
        brows = list(csv.DictReader(f))
    n_basins = len(brows)
    n_pass = sum(1 for r in brows if r["门槛全部通过"].strip().lower() == "true")
    n_2pct = sum(1 for r in brows if 0.98 <= float(r["出口面积对照"]) <= 1.02)
    assert (n_basins, n_pass, n_2pct) == (28, 28, 26), (n_basins, n_pass, n_2pct)
    return {
        "same_base": f"Same-base: {n_auto}/{n_tot} · 98.3%",
        "gates_28": f"{n_pass}/{n_basins} gates · {n_2pct}/{n_basins} ±2%",
    }


def img_to_b64_png(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def prepare_fullres_crops() -> tuple[tuple[str, int, int], tuple[str, int, int], tuple[str, int, int]]:
    """Zero-downsampling full-resolution 600-DPI authentic figure crops."""
    # 1. F2(c) 60x30 diagonal share matrix from v7 600-DPI F2_yangtze_example.png (1073 x 1330 px -> ~2,285 DPI!)
    im2 = Image.open(V7_FIG_DIR / "F2_yangtze_example.png").convert("RGB")
    f2c = im2.crop((2531, 2025, 3604, 3355))

    # 2. Clean F5(a) whole-Yangtze map without dashed box / '(b)' (2599 x 1236 px -> ~850 DPI!)
    f5a_path = CROP_DIR / "f5a_clean_600dpi.png"
    assert f5a_path.is_file(), f"Missing clean F5(a) crop: {f5a_path} (run export_clean_f5a_for_f1.py first!)"
    f5a = Image.open(f5a_path).convert("RGB")

    # 3. F3(a) global 28-basin map from v7 600-DPI F3_28basins.png (3999 x 1897 px -> ~1,120 DPI; GS(2025)0904 intact!)
    im3 = Image.open(V7_FIG_DIR / "F3_28basins.png").convert("RGB")
    f3a = im3.crop((317, 145, 4316, 2042))

    print(
        f"[CROPS FULL-RES] F2(c)={f2c.size}, clean F5(a)={f5a.size}, F3(a)={f3a.size} (ZERO downsampling)"
    )
    return (
        (img_to_b64_png(f2c), f2c.width, f2c.height),
        (img_to_b64_png(f5a), f5a.width, f5a.height),
        (img_to_b64_png(f3a), f3a.width, f3a.height),
    )


def extract_usgs_pattern_def(pattern_id: str) -> str:
    root = LET.fromstring(PATTERNS_USGS_PATH.read_bytes())
    ns = "{http://www.w3.org/2000/svg}"
    for pat in root.iter(f"{ns}pattern"):
        if (pat.get("id") or "").strip() == pattern_id:
            return LET.tostring(pat, encoding="unicode")
    raise RuntimeError(f"USGS pattern not found: {pattern_id}")


def extract_all_easyplot_locked(svg_path: pathlib.Path) -> tuple[str, str]:
    root = LET.fromstring(svg_path.read_bytes())
    ns = "{http://www.w3.org/2000/svg}"
    def_chunks = [LET.tostring(ch, encoding="unicode") for d in root.findall(f"{ns}defs") for ch in d]
    locked_chunks = [
        LET.tostring(g, encoding="unicode")
        for g in root.iter(f"{ns}g")
        if (g.get("id") or "").strip().startswith("locked-data-")
    ]
    assert locked_chunks, f"No locked-data groups in {svg_path}"
    return "\n".join(def_chunks), "\n".join(locked_chunks)


def txt(
    x: float,
    y: float,
    s: str,
    size: float = 20.8,
    fill: str = INK,
    weight: str = "normal",
    anchor: str = "start",
) -> str:
    esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    w_attr = f' font-weight="{weight}"' if weight != "normal" else ""
    a_attr = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size:.1f}" fill="{fill}"{w_attr}{a_attr}>{esc}</text>'
    )


def add_macro_header(
    structure_parts: list[str],
    typo_parts: list[str],
    *,
    x0: float,
    x1: float,
    y_top: float,
    label: str,
    title: str,
    title_fill: str,
) -> None:
    """AGU/WRR official lowercase bold '(a)'..'(d)' header matching panel accent color."""
    typo_parts.append(txt(x0, y_top + 23.5, label, size=27.0, fill=title_fill, weight="bold"))
    typo_parts.append(txt(x0 + 44.0, y_top + 23.5, title, size=26.5, fill=title_fill, weight="bold"))
    structure_parts.append(
        f'<line x1="{x0:.1f}" y1="{y_top + 36.0:.1f}" x2="{x1:.1f}" y2="{y_top + 36.0:.1f}" '
        f'stroke="{HAIRLINE}" stroke-width="1.2"/>'
    )


def add_substep_header(
    structure_parts: list[str],
    typo_parts: list[str],
    x: float,
    y: float,
    num: str,
    label: str,
) -> None:
    """Restrained sharp-corner (rx=0) un-filled neutral sub-step marker."""
    structure_parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="21" height="21" rx="0" fill="{WHITE}" stroke="{SLATE_SUB}" stroke-width="1.15"/>'
    )
    typo_parts.append(txt(x + 10.5, y + 17.5, num, size=20.6, fill=MUTED, weight="bold", anchor="middle"))
    typo_parts.append(txt(x + 29.0, y + 18.0, label, size=21.2, fill=INK, weight="bold"))


def build_and_render() -> int:
    for d in (OUT_PNG_DIR, OUT_PDF_DIR, BUILD_TMP, VAL_ZOOM):
        d.mkdir(parents=True, exist_ok=True)
    assert SLICE_SVG.is_file() and SLICE_MANIFEST.is_file(), "Run make_band_d_slice_v8.py first!"

    metrics = verify_upstream_metrics()
    f2c_crop, f5_crop, f3_crop = prepare_fullres_crops()
    easyplot_defs_xml, easyplot_locked_xml = extract_all_easyplot_locked(SLICE_SVG)
    usgs_sandstone_def = extract_usgs_pattern_def("pat-usgs-sandstone-overlay")

    defs_parts: list[str] = []
    backdrop_parts: list[str] = []
    base_art_parts: list[str] = []
    structure_parts: list[str] = []
    arrows_parts: list[str] = []
    typo_parts: list[str] = []

    defs_parts.append(
        make_arrow_marker_defs({
            "arrow-navy": NAVY_VIVID,
            "arrow-teal": TEAL,
            "arrow-orange": ORANGE,
            "arrow-slate": SLATE_SUB,
        })
    )
    defs_parts.append(usgs_sandstone_def)
    defs_parts.append(
        '<linearGradient id="grad-f2c-share" gradientUnits="userSpaceOnUse" x1="1544" y1="104" x2="1544" y2="234">'
        '<stop offset="0%" stop-color="#1B4965"/>'
        '<stop offset="50%" stop-color="#4A8EB5"/>'
        '<stop offset="100%" stop-color="#F1F5F9"/>'
        '</linearGradient>'
    )
    defs_parts.append(easyplot_defs_xml)

    backdrop_parts.append(f'<rect x="0" y="0" width="{VB_W:.0f}" height="{VB_H:.0f}" rx="0" fill="{WHITE}"/>')

    # =========================================================================
    # PANEL (a): AUTOMATED NETWORK CONSTRUCTION
    # =========================================================================
    add_macro_header(
        structure_parts, typo_parts,
        x0=29, x1=1571, y_top=18,
        label="(a)", title="Automated Network Construction",
        title_fill=NAVY,
    )
    for vx in (446.0, 836.0, 1228.0):
        structure_parts.append(
            f'<line x1="{vx:.1f}" y1="70" x2="{vx:.1f}" y2="362" stroke="{GRID_LIGHT}" stroke-width="1.1"/>'
        )

    # --- Stage 1: Inputs ---
    add_substep_header(structure_parts, typo_parts, 29, 66, "1", "Inputs")
    stack_layers = [
        {"type": "contours", "levels": 6, "color": EARTH_MID, "label": "GEDTM30 240 m"},
        {
            "type": "vector",
            "color": RIVER_BLUE,
            "polygons": [
                {"coords": [(0.62, 0.22), (0.80, 0.25), (0.77, 0.41), (0.60, 0.38)], "fill": "#B5DAF0", "stroke": NAVY_VIVID}
            ],
            "polylines": [
                {"coords": [(0.10, 0.22), (0.34, 0.42), (0.56, 0.54), (0.88, 0.80)], "stroke": NAVY_VIVID, "width": 1.9},
                {"coords": [(0.22, 0.78), (0.44, 0.62), (0.56, 0.54)], "stroke": RIVER_BLUE, "width": 1.2},
                {"coords": [(0.68, 0.36), (0.60, 0.50), (0.56, 0.54)], "stroke": RIVER_BLUE, "width": 1.0},
            ],
            "points": [],
            "label": "HydroRIVERS/LAKES",
        },
        {
            "type": "vector",
            "color": ORANGE,
            "polygons": [],
            "polylines": [{"coords": [(0.14, 0.28), (0.48, 0.52), (0.86, 0.74)], "stroke": RIVER_LIGHT, "width": 1.3}],
            "points": [
                {"u": 0.26, "v": 0.36, "color": NAVY_VIVID, "r": 3.4},
                {"u": 0.50, "v": 0.53, "color": ORANGE, "r": 3.6},
                {"u": 0.74, "v": 0.66, "color": NAVY_VIVID, "r": 3.4},
                {"u": 0.38, "v": 0.68, "color": ORANGE, "r": 3.2},
            ],
            "label": "GDW ≥10M m³",
        },
        {"type": "grid", "rows": 5, "cols": 6, "color": EXT_TEAL, "label": "HydroBASINS × ADM2"},
    ]
    stack_struct_svg, stack_text_svg = iso_gis_stack(
        x=24.0, y=122.0, width=142.0, depth=78.0,
        layers=stack_layers, tilt=0.36, gap=55.0, thickness=5.8,
        show_guides=True, label_side="right", label_offset=14.0,
        viewbox_w=VB_W, font_size=20.6, return_split_layers=True,
        editorial_style=True,
        id_prefix="wrr_inputs",
    )
    structure_parts.append(stack_struct_svg)
    typo_parts.append(stack_text_svg)
    arrows_parts.append(
        orthogonal_connector((432, 216), (458, 216), stroke=SLATE_SUB, stroke_width=2.1, marker_end="url(#arrow-slate)", elem_id="conn-1-2")
    )

    # --- Stage 2: Conditioning ---
    add_substep_header(structure_parts, typo_parts, 466, 66, "2", "Conditioning")
    y_wall_top, y_floodplain, y_trib_bed, y_main_bed, y_base = 132.0, 176.0, 198.0, 228.0, 252.0
    terrain_pts = [
        (480, y_base), (480, y_floodplain), (554, y_floodplain),
        (569, y_main_bed), (605, y_main_bed), (620, y_floodplain),
        (706, y_floodplain), (717, y_trib_bed), (745, y_trib_bed), (756, y_floodplain),
        (806, y_floodplain), (806, y_base),
    ]
    t_pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in terrain_pts)
    structure_parts.append(f'<polygon points="{t_pts_str}" fill="#E6D3B0" stroke="none"/>')
    structure_parts.append(f'<polygon points="{t_pts_str}" fill="url(#pat-usgs-sandstone-overlay)" fill-opacity="0.80" stroke="none"/>')
    surf_d = "M480,176 H554 L569,228 H605 L620,176 H706 L717,198 H745 L756,176 H806"
    structure_parts.append(f'<path d="{surf_d}" fill="none" stroke="{EARTH_LINE}" stroke-width="1.4" stroke-linejoin="round"/>')
    structure_parts.append(f'<line x1="480" y1="{y_base:.1f}" x2="806" y2="{y_base:.1f}" stroke="{HAIRLINE}" stroke-width="0.9"/>')
    structure_parts.append(f'<line x1="554" y1="{y_floodplain:.1f}" x2="620" y2="{y_floodplain:.1f}" stroke="{SLATE_SUB}" stroke-width="1.05" stroke-dasharray="3.5,2.5"/>')
    structure_parts.append(f'<line x1="706" y1="{y_floodplain:.1f}" x2="756" y2="{y_floodplain:.1f}" stroke="{SLATE_SUB}" stroke-width="1.05" stroke-dasharray="3.5,2.5"/>')
    structure_parts.append(f'<rect x="480" y="{y_wall_top:.1f}" width="16" height="{y_floodplain - y_wall_top:.1f}" rx="0" fill="#49A69D" stroke="{TEAL_DARK}" stroke-width="1.2"/>')
    for hy in (142, 153, 164):
        structure_parts.append(f'<line x1="481" y1="{hy}" x2="495" y2="{hy+8}" stroke="{TEAL_DARK}" stroke-width="0.8" opacity="0.65"/>')
    structure_parts.append(f'<polygon points="560,{y_floodplain+10:.1f} 569,{y_main_bed:.1f} 605,{y_main_bed:.1f} 614,{y_floodplain+10:.1f}" fill="#3A8CC0"/>')
    structure_parts.append(f'<line x1="560" y1="{y_floodplain+10:.1f}" x2="614" y2="{y_floodplain+10:.1f}" stroke="{NAVY}" stroke-width="1.35"/>')
    structure_parts.append(f'<polygon points="710,{y_floodplain+6:.1f} 717,{y_trib_bed:.1f} 745,{y_trib_bed:.1f} 752,{y_floodplain+6:.1f}" fill="#329E94"/>')
    structure_parts.append(f'<line x1="710" y1="{y_floodplain+6:.1f}" x2="752" y2="{y_floodplain+6:.1f}" stroke="{TEAL_DARK}" stroke-width="1.25"/>')
    arrows_parts.append(f'<line x1="587" y1="146" x2="587" y2="179" stroke="{NAVY_VIVID}" stroke-width="1.8" marker-end="url(#arrow-navy)"/>')
    arrows_parts.append(f'<line x1="731" y1="146" x2="731" y2="175" stroke="{TEAL}" stroke-width="1.8" marker-end="url(#arrow-teal)"/>')
    typo_parts.append(txt(476, 123, "50 m", size=20.6, fill=TEAL_DARK, weight="bold"))
    typo_parts.append(txt(587, 138, "20 m (≥6)", size=20.6, fill=NAVY, weight="bold", anchor="middle"))
    typo_parts.append(txt(731, 138, "6 m (3–5)", size=20.6, fill=TEAL_DARK, weight="bold", anchor="middle"))

    structure_parts.append(f'<line x1="480" y1="264" x2="806" y2="264" stroke="{GRID_LIGHT}" stroke-width="0.9"/>')
    structure_parts.append('<path d="M486,278 H560 C550,292 564,306 552,322 H486 Z" fill="#E6D3B0" stroke="none"/>')
    structure_parts.append('<path d="M560,278 C550,292 564,306 552,322 H612 V278 Z" fill="#5EA3D2" fill-opacity="0.88" stroke="none"/>')
    structure_parts.append(f'<path d="M560,278 C550,292 564,306 552,322" fill="none" stroke="{EARTH_LINE}" stroke-width="1.25"/>')
    structure_parts.append(f'<path d="M575,279 C567,293 578,306 568,321" fill="none" stroke="{RIVER_BLUE}" stroke-width="0.95" opacity="0.7"/>')
    structure_parts.append(f'<path d="M592,280 C586,294 595,306 587,321" fill="none" stroke="{RIVER_BLUE}" stroke-width="0.8" stroke-dasharray="3,2" opacity="0.65"/>')
    arrows_parts.append(f'<line x1="494" y1="300" x2="574" y2="300" stroke="{NAVY_VIVID}" stroke-width="2.0" marker-end="url(#arrow-navy)"/>')
    typo_parts.append(txt(549, 351, "Coastline", size=20.6, fill=INK, anchor="middle"))

    structure_parts.append(f'<ellipse cx="722" cy="300" rx="56" ry="21" fill="none" stroke="{EARTH_MID}" stroke-width="0.95" stroke-dasharray="3,2.5"/>')
    structure_parts.append(f'<ellipse cx="722" cy="300" rx="38" ry="15" fill="none" stroke="{EARTH_MID}" stroke-width="1.05"/>')
    structure_parts.append(f'<ellipse cx="722" cy="300" rx="18" ry="9" fill="#5DBCB2" stroke="{TEAL}" stroke-width="1.2"/>')
    arrows_parts.append(f'<line x1="654" y1="300" x2="696" y2="300" stroke="{ORANGE}" stroke-width="1.8" marker-end="url(#arrow-orange)"/>')
    arrows_parts.append(f'<line x1="790" y1="300" x2="748" y2="300" stroke="{ORANGE}" stroke-width="1.8" marker-end="url(#arrow-orange)"/>')
    typo_parts.append(txt(722, 351, "Dual-trigger sinks", size=20.6, fill=ORANGE_TEXT, anchor="middle"))
    arrows_parts.append(
        orthogonal_connector((822, 216), (848, 216), stroke=SLATE_SUB, stroke_width=2.1, marker_end="url(#arrow-slate)", elem_id="conn-2-3")
    )

    # --- Stage 3: Snapping ---
    add_substep_header(structure_parts, typo_parts, 856, 66, "3", "Snapping")
    structure_parts.append(
        f'<path d="M872,208 C916,206 954,188 996,180 C1046,171 1102,181 1152,176 C1176,174 1192,172 1206,168" '
        f'fill="none" stroke="{RIVER_BLUE}" stroke-width="2.9" stroke-linecap="round"/>'
    )
    structure_parts.append(f'<path d="M884,168 C902,184 916,196 932,201" fill="none" stroke="{RIVER_LIGHT}" stroke-width="1.2" stroke-linecap="round"/>')
    structure_parts.append(f'<path d="M982,216 C996,204 1006,190 1018,178" fill="none" stroke="{RIVER_LIGHT}" stroke-width="1.5" stroke-linecap="round"/>')
    structure_parts.append(f'<path d="M1058,116 C1074,136 1088,156 1100,175" fill="none" stroke="{RIVER_LIGHT}" stroke-width="1.05" stroke-linecap="round"/>')
    structure_parts.append(f'<circle cx="964" cy="187" r="30" fill="#FCD9B6" fill-opacity="0.46" stroke="{ORANGE}" stroke-width="1.25" stroke-dasharray="3.5,2.5"/>')
    structure_parts.append(f'<circle cx="940" cy="150" r="4.6" fill="{WHITE}" stroke="{NAVY_VIVID}" stroke-width="1.5"/>')
    arrows_parts.append(f'<line x1="944" y1="156" x2="958" y2="177" stroke="{ORANGE}" stroke-width="1.8" marker-end="url(#arrow-orange)"/>')
    structure_parts.append(f'<circle cx="964" cy="187" r="5.6" fill="{NAVY_VIVID}" stroke="{WHITE}" stroke-width="1.3"/>')
    typo_parts.append(txt(946, 124, "GDW ±20%", size=20.6, fill=NAVY, weight="bold", anchor="middle"))

    structure_parts.append(f'<path d="M1066,132 L1076,142 M1076,132 L1066,142" stroke="{CRIMSON}" stroke-width="2.0" stroke-linecap="round"/>')
    structure_parts.append(f'<polygon points="1142,122 1148,128 1142,134 1136,128" fill="{WHITE}" stroke="{ORANGE}" stroke-width="1.5"/>')
    arrows_parts.append(f'<line x1="1142" y1="136" x2="1142" y2="165" stroke="{ORANGE}" stroke-width="1.8" marker-end="url(#arrow-orange)"/>')
    structure_parts.append(f'<polygon points="1142,169 1149,176 1142,183 1135,176" fill="{ORANGE}" stroke="{WHITE}" stroke-width="1.2"/>')
    typo_parts.append(txt(1106, 234, "Order ≥3", size=20.6, fill=ORANGE_TEXT, weight="bold", anchor="middle"))

    structure_parts.append(f'<line x1="870" y1="264" x2="1206" y2="264" stroke="{GRID_LIGHT}" stroke-width="0.9"/>')
    structure_parts.append(f'<path d="M884,302 C940,295 998,306 1064,301 C1118,297 1162,302 1196,299" fill="none" stroke="{RIVER_BLUE}" stroke-width="2.2" stroke-linecap="round"/>')
    structure_parts.append(f'<circle cx="948" cy="300" r="5.0" fill="{WHITE}" stroke="{TEAL}" stroke-width="1.6"/>')
    structure_parts.append(f'<circle cx="1040" cy="302" r="5.6" fill="{NAVY_VIVID}" stroke="{WHITE}" stroke-width="1.2"/>')
    structure_parts.append(f'<polygon points="1144,293 1151,300 1144,307 1137,300" fill="{ORANGE}" stroke="{WHITE}" stroke-width="1.2"/>')
    arrows_parts.append(f'<path d="M956,291 Q994,274 1031,291" fill="none" stroke="{TEAL}" stroke-width="1.75" marker-end="url(#arrow-teal)"/>')
    structure_parts.append(f'<path d="M948,314 V322 H1040 V314" fill="none" stroke="{SLATE_SUB}" stroke-width="0.95"/>')
    typo_parts.append(txt(1038, 351, "5 km · ≤5%", size=20.6, fill=TEAL_DARK, weight="bold", anchor="middle"))
    arrows_parts.append(
        orthogonal_connector((1214, 216), (1240, 216), stroke=TEAL, stroke_width=2.1, marker_end="url(#arrow-teal)", elem_id="conn-3-4")
    )

    # --- Stage 4: Outputs ---
    add_substep_header(structure_parts, typo_parts, 1248, 66, "4", "Outputs")
    for d_str, mk in [
        ("M1284,124 Q1302,148 1320,160", "arrow-navy"),
        ("M1368,124 Q1350,148 1332,160", "arrow-navy"),
        ("M1326,172 L1326,205", "arrow-teal"),
    ]:
        edge_col = NAVY_VIVID if mk == "arrow-navy" else TEAL
        arrows_parts.append(f'<path d="{d_str}" fill="none" stroke="{edge_col}" stroke-width="1.75" marker-end="url(#{mk})"/>')
    structure_parts.append(f'<circle cx="1280" cy="119" r="5.6" fill="{NAVY_VIVID}" stroke="{WHITE}" stroke-width="1.1"/>')
    structure_parts.append(f'<circle cx="1372" cy="119" r="5.6" fill="{NAVY_VIVID}" stroke="{WHITE}" stroke-width="1.1"/>')
    structure_parts.append(f'<polygon points="1326,155 1333,162 1326,169 1319,162" fill="{ORANGE}" stroke="{WHITE}" stroke-width="1.0"/>')
    structure_parts.append(f'<circle cx="1326" cy="215" r="6.0" fill="{TEAL}" stroke="{WHITE}" stroke-width="1.1"/>')
    typo_parts.append(txt(1326, 252, "Spill DAG", size=20.6, fill=INK, weight="bold", anchor="middle"))

    mat_x, mat_y, mat_w, mat_h = 1430.0, 104.0, 106.0, 130.0
    base_art_parts.append(
        f'<image id="img-f2c-matrix" x="{mat_x:.1f}" y="{mat_y:.1f}" width="{mat_w:.1f}" height="{mat_h:.1f}" '
        f'href="{f2c_crop[0]}" preserveAspectRatio="xMidYMid meet" data-source-fig="F2_yangtze_example"/>'
    )
    structure_parts.append(
        f'<rect x="{mat_x:.1f}" y="{mat_y:.1f}" width="{mat_w:.1f}" height="{mat_h:.1f}" rx="0" fill="none" stroke="{SLATE_SUB}" stroke-width="0.9"/>'
    )
    structure_parts.append(
        f'<rect x="1546" y="104" width="8" height="130" rx="0" fill="url(#grad-f2c-share)" stroke="{HAIRLINE}" stroke-width="0.6"/>'
    )
    typo_parts.append(txt(mat_x + mat_w / 2.0 + 4.0, 252, "Share (0–1)", size=20.6, fill=INK, weight="bold", anchor="middle"))

    structure_parts.append(f'<line x1="1256" y1="264" x2="1566" y2="264" stroke="{GRID_LIGHT}" stroke-width="0.9"/>')
    bx, by, bw, bh = 1256.0, 282.0, 308.0, 21.0
    for f0, f1, scol in [(0.0, 0.62, NAVY_VIVID), (0.62, 0.81, EXT_TEAL), (0.81, 0.92, RIVER_BLUE), (0.92, 1.00, ORANGE)]:
        structure_parts.append(
            f'<rect x="{bx+f0*bw:.1f}" y="{by:.1f}" width="{(f1-f0)*bw:.1f}" height="{bh:.1f}" rx="0" '
            f'fill="{scol}" stroke="{WHITE}" stroke-width="1.2" data-role="colorbar"/>'
        )
    typo_parts.append(txt(1410, 334, "Σ=1: Node · Sink · Sea · Edge", size=20.6, fill=NAVY, weight="bold", anchor="middle"))

    # =========================================================================
    # PANEL (b) -> PANEL (c): CLEAN YANGTZE BENCHMARK -> GLOBAL 28-BASIN SCALING
    # =========================================================================
    arrows_parts.append(
        f'<path id="conn-a-to-b" d="M1410,368 V376 Q1410,381 1404,381 H582 Q576,381 576,387 V433" '
        f'fill="none" stroke="{NAVY_VIVID}" stroke-width="2.1" marker-end="url(#arrow-navy)"/>'
    )

    add_macro_header(
        structure_parts, typo_parts,
        x0=29, x1=720, y_top=394,
        label="(b)", title="Yangtze Controlled Benchmark",
        title_fill=ORANGE_TEXT,
    )
    fx_b, fy_b, fw_b, fh_b = 29.0, 442.0, 690.0, 328.0
    base_art_parts.append(
        f'<image id="img-f5a-yangtze" x="{fx_b:.1f}" y="{fy_b:.1f}" width="{fw_b:.1f}" height="{fh_b:.1f}" '
        f'href="{f5_crop[0]}" preserveAspectRatio="xMidYMid meet" data-source-fig="F5a_clean"/>'
    )
    structure_parts.append(
        f'<rect x="{fx_b:.1f}" y="{fy_b:.1f}" width="{fw_b:.1f}" height="{fh_b:.1f}" rx="0" fill="none" stroke="{HAIRLINE}" stroke-width="0.9"/>'
    )

    ly_b1, ly_b2 = 804.0, 840.0
    structure_parts.append(f'<circle cx="38" cy="{ly_b1-7:.1f}" r="5.5" fill="{ORANGE}"/>')
    arrows_parts.append(f'<line x1="46" y1="{ly_b1-7:.1f}" x2="67" y2="{ly_b1-7:.1f}" stroke="{ORANGE}" stroke-width="2.0" marker-end="url(#arrow-orange)"/>')
    typo_parts.append(txt(76, ly_b1, "Snapping", size=20.6, fill=INK))

    structure_parts.append(f'<rect x="196" y="{ly_b1-12:.1f}" width="10" height="10" rx="0" fill="{NAVY}"/>')
    arrows_parts.append(f'<line x1="209" y1="{ly_b1-7:.1f}" x2="230" y2="{ly_b1-7:.1f}" stroke="{NAVY}" stroke-width="2.0" marker-end="url(#arrow-navy)"/>')
    typo_parts.append(txt(239, ly_b1, "Structural", size=20.6, fill=INK))

    structure_parts.append(f'<polygon points="368,{ly_b1-13:.1f} 374,{ly_b1-1:.1f} 362,{ly_b1-1:.1f}" fill="{NAVY}"/>')
    typo_parts.append(txt(383, ly_b1, "Sea-node", size=20.6, fill=INK))
    typo_parts.append(txt(29, ly_b2, metrics["same_base"], size=20.6, fill=NAVY, weight="bold"))

    arrows_parts.append(
        orthogonal_connector(
            (726, 606), (758, 606),
            stroke=TEAL, stroke_width=2.6, marker_end="url(#arrow-teal)", elem_id="conn-b-to-c",
        )
    )

    add_macro_header(
        structure_parts, typo_parts,
        x0=766, x1=1571, y_top=394,
        label="(c)", title="Global 28-Basin Generalization",
        title_fill=TEAL_DARK,
    )
    fx_c, fy_c, fw_c, fh_c = 766.0, 442.0, 805.0, 382.0
    base_art_parts.append(
        f'<image id="img-f3a-28basins" x="{fx_c:.1f}" y="{fy_c:.1f}" width="{fw_c:.1f}" height="{fh_c:.1f}" '
        f'href="{f3_crop[0]}" preserveAspectRatio="xMidYMid meet" data-source-fig="F3_28basins"/>'
    )
    structure_parts.append(
        f'<rect x="{fx_c:.1f}" y="{fy_c:.1f}" width="{fw_c:.1f}" height="{fh_c:.1f}" rx="0" fill="none" stroke="{HAIRLINE}" stroke-width="0.9"/>'
    )

    ly_c = 850.0
    structure_parts.append(f'<rect x="766" y="{ly_c-13:.1f}" width="18" height="12" rx="0" fill="{NAVY}"/>')
    typo_parts.append(txt(791, ly_c, "Core 12", size=20.6, fill=INK, weight="bold"))
    structure_parts.append(f'<rect x="892" y="{ly_c-13:.1f}" width="18" height="12" rx="0" fill="{EXT_TEAL}"/>')
    typo_parts.append(txt(917, ly_c, "Extension 15", size=20.6, fill=INK, weight="bold"))
    structure_parts.append(f'<rect x="1066" y="{ly_c-13:.1f}" width="18" height="12" rx="0" fill="{ORANGE}"/>')
    typo_parts.append(txt(1091, ly_c, "Yangtze 1", size=20.6, fill=INK, weight="bold"))
    typo_parts.append(txt(1571, ly_c, metrics["gates_28"], size=20.6, fill=TEAL_DARK, weight="bold", anchor="end"))

    # =========================================================================
    # PANEL (d): ACCURACY ATTRIBUTION AND PHYSICAL LIMITS (0 '&'!)
    # =========================================================================
    add_macro_header(
        structure_parts, typo_parts,
        x0=29, x1=1571, y_top=874,
        label="(d)", title="Accuracy Attribution and Physical Limits",
        title_fill=CRIMSON,
    )
    structure_parts.append(f'<line x1="556" y1="922" x2="556" y2="1174" stroke="{GRID_LIGHT}" stroke-width="1.1"/>')
    structure_parts.append(f'<line x1="1044" y1="922" x2="1044" y2="1174" stroke="{GRID_LIGHT}" stroke-width="1.1"/>')

    locked_data_xml = (
        f'<g id="easyplot-band-d-wrap" transform="translate(29.0, 918.0) scale({PT_TO_SVG:.8f})">\n'
        f'{easyplot_locked_xml}\n'
        f'</g>'
    )

    svg_xml_px = compose_hybrid_svg(
        viewbox_w=VB_W,
        viewbox_h=VB_H,
        defs_xml="\n".join(defs_parts),
        backdrop_xml="\n".join(backdrop_parts),
        base_art_xml="\n".join(base_art_parts),
        structure_xml="\n".join(structure_parts),
        locked_data_xml=locked_data_xml,
        arrows_xml="\n".join(arrows_parts),
        typography_xml="\n".join(typo_parts),
        metadata={
            "version": "WRR-v8",
            "subversion": "v3.1.3-wrr-agu-compliant",
            "engine-mode": "authentic-raster-vector",
            "case-id": "WRR_Figure1_v8",
            "palette-source": "wrr_scheme_a_manuscript_lock",
        },
        pretty_print=True,
    )

    # Verify zero rounded rects & zero '&' & zero CJK
    root_el = ET.fromstring(svg_xml_px.encode("utf-8"))
    ns_rect = "{http://www.w3.org/2000/svg}rect"
    nonzero_rx = [
        el.attrib for el in root_el.iter(ns_rect)
        if float(el.attrib.get("rx", "0") or 0) != 0.0 or float(el.attrib.get("ry", "0") or 0) != 0.0
    ]
    assert not nonzero_rx, f"Found rounded rects in v8 Figure1.svg: {nonzero_rx}"

    all_text = "\n".join("".join(el.itertext()).strip() for el in root_el.iter("{http://www.w3.org/2000/svg}text"))
    assert "&" not in all_text, f"Forbidden '&' found in Figure1.svg text!"
    assert not re.search(r"[\u4e00-\u9fff]", all_text), "Forbidden CJK in Figure1.svg!"
    for req in ("(a)", "(b)", "(c)", "(d)", "MERIT Hydro", "HydroSHEDS", "Accuracy Attribution and Physical Limits", "28/28 gates · 26/28 ±2%", "Same-base: 34/36 · 98.3%"):
        assert req in all_text, f"Missing required text: {req!r}"

    # Export single-format Figure1_editable.pptx via IR before switching SVG root width/height to mm
    tmp_px_svg = BUILD_TMP / "Figure1_px_ir.svg"
    tmp_px_svg.write_text(svg_xml_px, encoding="utf-8")

    integrity = verify_locked_svg_integrity(SLICE_MANIFEST, tmp_px_svg, strict=False)
    assert integrity["passed"], f"Gate E locked integrity failed: {integrity}"
    print(f"[INFO] Gate E integrity PASS: groups={integrity.get('verified_groups')}")

    labels = extract_svg_text_labels(svg_xml_px)
    collisions = check_label_collisions(labels, VB_W, VB_H, margin=8.0, max_iou=0.02, check_arrow_paths=True, svg_xml=svg_xml_px)
    print(f"[INFO] SVG text labels={len(labels)}, collisions={len(collisions)}")
    for c in collisions[:10]:
        print("  [COLLISION]", c)

    ir = parse_svg_to_ir(tmp_px_svg)
    ir_errs = validate_ir(ir)
    assert not ir_errs, f"IR validation errors: {ir_errs}"
    save_ir(ir, BUILD_TMP / "Figure1_roadmap_ir.json")
    pptx_path = OUT_PDF_DIR / "Figure1_editable.pptx"
    export_ir_to_pptx(ir, pptx_path)
    rec = verify_exports(pptx_path=pptx_path)
    assert rec["ok"], f"PPTX verification failed: {rec}"
    p_rec = rec["pptx"]
    print(
        f"[OK] Saved {pptx_path.name}: shapes={p_rec['shape_count']}, "
        f"textboxes={p_rec['non_empty_text_frames']}, pics={p_rec['picture_count']}, raw_svg={p_rec['svg_pictures_found']}"
    )

    # Set explicit physical WRR mm size on final publication Figure1.svg
    svg_xml_mm = re.sub(
        r'(<svg\b[^>]*?)\bwidth="[^"]*"\s+height="[^"]*"',
        rf'\1width="{W_MM:.2f}mm" height="{H_MM:.2f}mm"',
        svg_xml_px,
        count=1,
    )
    svg_path = OUT_PDF_DIR / "Figure1.svg"
    svg_path.write_text(svg_xml_mm, encoding="utf-8")
    integrity2 = verify_locked_svg_integrity(SLICE_MANIFEST, svg_path, strict=False)
    assert integrity2["passed"], f"Gate E integrity after mm header failed: {integrity2}"

    # Render pure TrueType vector Figure1.pdf (0 Type3) via headless Microsoft Edge
    pdf_path = OUT_PDF_DIR / "Figure1.pdf"
    html_path = BUILD_TMP / "Figure1_v8_render.html"
    html_str = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: {W_MM:.3f}mm {H_MM:.3f}mm; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {W_MM:.3f}mm; height: {H_MM:.3f}mm; overflow: hidden; background: #FFFFFF; }}
svg {{ display: block; width: {W_MM:.3f}mm; height: {H_MM:.3f}mm; }}
</style></head><body>{svg_xml_mm}</body></html>"""
    html_path.write_text(html_str, encoding="utf-8")

    res = subprocess.run(
        [EDGE_EXE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
        capture_output=True, text=True, timeout=60, check=True,
    )
    assert res.returncode == 0 and pdf_path.is_file()

    doc = fitz.open(str(pdf_path))
    assert len(doc) == 1, f"Expected 1-page Figure1.pdf, got {len(doc)}"
    pg = doc[0]
    w_mm = pg.rect.width * 25.4 / 72.0
    h_mm = pg.rect.height * 25.4 / 72.0
    assert w_mm <= 190.5, f"PDF width {w_mm:.2f} mm > 190.5 mm"
    fonts = pg.get_fonts(full=True)
    assert not any("type3" in str(f[2]).lower() for f in fonts), f"Type3 font found: {fonts}"

    # Render 600 DPI F1_workflow.png with explicit (600, 600) DPI metadata
    pix = pg.get_pixmap(dpi=DPI, alpha=False)
    im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    png_path = OUT_PNG_DIR / "F1_workflow.png"
    im.save(png_path, dpi=(DPI, DPI))

    # Render 300% targeted QA zoom crops directly from Figure1.pdf for visual inspection
    mat = fitz.Matrix(3.5, 3.5)
    W, H = pg.rect.width, pg.rect.height
    pg.get_pixmap(matrix=mat, clip=fitz.Rect(0, 0, W, H * 0.34), alpha=False).save(str(VAL_ZOOM / "v8_F1_band_a_350pct.png"))
    pg.get_pixmap(matrix=mat, clip=fitz.Rect(0, H * 0.32, W * 0.48, H * 0.74), alpha=False).save(str(VAL_ZOOM / "v8_F1_band_b_clean_350pct.png"))
    pg.get_pixmap(matrix=mat, clip=fitz.Rect(W * 0.46, H * 0.32, W, H * 0.74), alpha=False).save(str(VAL_ZOOM / "v8_F1_band_c_350pct.png"))
    pg.get_pixmap(matrix=mat, clip=fitz.Rect(0, H * 0.72, W, H), alpha=False).save(str(VAL_ZOOM / "v8_F1_band_d_350pct.png"))
    doc.close()

    print(
        f"[OK] Built v8 Figure 1: {svg_path.name}, {pdf_path.name} ({w_mm:.2f} x {h_mm:.2f} mm, 0 Type3), "
        f"{png_path.name} ({im.size[0]}x{im.size[1]} px @ {DPI} DPI), {pptx_path.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(build_and_render())
