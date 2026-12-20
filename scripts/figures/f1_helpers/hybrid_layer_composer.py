#!/usr/bin/env python3
"""Hybrid Base-Art & Sprite Compositor (v3.0-hybrid-geo) for scansci-svg.

Clean, importable Python module and CLI for composing publication-grade hybrid
scientific figures that pair AI/raster base art (Mode H1 full scene / Mode H2
matted sprites) or authentic paper figures with crisp vector structures,
locked EasyPlot data panels, arrows, and Arial typography.

Public Python API:
  - extract_clean_sprite(input_png, output_png, bg_tol=24, feather_px=1.2, pad_px=4,
                         remove_neutral_white_holes=True, hole_min_v=238, hole_max_chroma=14,
                         hole_min_area=16, hole_max_area_frac=0.08, inward_feather_px=0.8)
  - snap_exterior_white(input_png, output_png, threshold=244, max_chroma=12)
  - audit_textfree_base(input_png, pool="B", art_mode="h1-scene")
  - render_coord_grid_overlay(input_png, output_png, viewbox_w=1600, viewbox_h=1000, step=100)
  - encode_image_data_uri(img_path)
  - make_image_element(img_path, x, y, w, h, art_mode="h1-scene", source_fig=None,
                       preserve_aspect="xMidYMid slice", clip_id=None, ...)
  - compose_hybrid_svg(viewbox_w, viewbox_h, defs_xml="", backdrop_xml="",
                       base_art_xml="", structure_xml="", locked_data_xml="",
                       arrows_xml="", typography_xml="", metadata=None,
                       foreground_sprites_svg="", pretty_print=True)
  - validate_hybrid_svg(svg_source)

CLI subcommands / flags:
  - python hybrid_layer_composer.py --selftest
  - python hybrid_layer_composer.py matte <in.png> <out.png> [--bg-tol 24] [--feather-px 1.2] [--pad-px 4]
  - python hybrid_layer_composer.py audit <in.png> [--pool B] [--json-out report.json]
  - python hybrid_layer_composer.py grid <in.png> <out.png> [--viewbox-w 1600] [--viewbox-h 1000] [--step 100]
  - python hybrid_layer_composer.py compose --output <out.svg> [--spec-json spec.json] [--viewbox-w 1600 --viewbox-h 1000 ...]
"""
from __future__ import annotations

import os

import argparse
import base64
import hashlib
import io
import json
import math
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lxml import etree
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Constants & Policy Thresholds (Curated105 v2.2 Light-Vivid / v3.0-hybrid-geo)
# ---------------------------------------------------------------------------
HYBRID_VERSION = "v3.0-hybrid-geo"
COMPOSER_NAME = "hybrid_layer_composer.py"

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
HYBRID_META_NS = "urn:scansci:hybrid-v3"

SEMANTIC_LAYERS: tuple[str, ...] = (
    "layer-backdrop",
    "layer-base-art",
    "layer-structure",
    "layer-locked-data",
    "layer-arrows",
    "layer-typography",
)

VALID_ART_MODES: frozenset[str] = frozenset({"h1-scene", "h2-sprite"})

# Light-vivid golden zone dark_frac (HSV V < 0.35) ceilings for base illustrations
POOL_DARK_CEILINGS: dict[str, float] = {
    "A": 0.08,
    "B": 0.20,
    "C": 0.16,
}
POOL_DARK_WARNINGS: dict[str, float] = {
    "A": 0.06,
    "B": 0.15,
    "C": 0.12,
}
POOL_VDARK_WARNINGS: dict[str, float] = {
    "A": 0.04,
    "B": 0.08,
    "C": 0.05,
}

DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg);base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE
)
URL_REF_RE = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.IGNORECASE)
EXTERNAL_SCHEME_RE = re.compile(r"^\s*(?:https?|ftp|file)://", re.IGNORECASE)
FORBIDDEN_SVG_TAGS = frozenset({"script", "foreignObject"})


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _workspace_root() -> Path:
    """Resolve workspace root from <ws>/.agents/skills-sandbox/scansci-svg/scripts/this.py."""
    here = Path(__file__).resolve()
    # parents[0]=scripts, [1]=scansci-svg, [2]=skills-sandbox, [3]=.agents, [4]=workspace
    if len(here.parents) >= 5 and here.parents[3].name == ".agents":
        return here.parents[4]
    return Path.cwd()


def _normalize_pool(pool: str | None) -> str:
    raw = str(pool or "B").strip().upper()
    if raw in {"A", "B", "C"}:
        return raw
    for prefix in ("POOL_", "POOL-", "POOL "):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    if raw and raw[0] in {"A", "B", "C"}:
        return raw[0]
    raise ValueError(f"Unsupported pool {pool!r}; expected 'A', 'B', or 'C'.")


def _finite_number(value: Any, name: str, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and num <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return num


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _flatten_rgba_to_white(im: Image.Image) -> np.ndarray:
    """Convert any PIL Image to uint8 RGB array, compositing transparency on pure white."""
    rgba = im.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    rgb = arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _load_arial_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arialbd.ttf"),
            os.path.join(os.environ.get("WINDIR", ""), "Fonts", "ARIALBD.TTF"),
            os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arial.ttf"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arial.ttf"),
            os.path.join(os.environ.get("WINDIR", ""), "Fonts", "ARIAL.TTF"),
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    size_i = max(8, int(round(size_px)))
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size_i)
            except OSError:
                continue
    return ImageFont.load_default()


def _local_tag(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _local_attr(attr: str) -> str:
    return attr.rsplit("}", 1)[-1] if "}" in attr else attr


# ---------------------------------------------------------------------------
# 1. Mode H2 White-Background Matting: extract_clean_sprite
# ---------------------------------------------------------------------------
def extract_clean_sprite(
    input_png: str | Path,
    output_png: str | Path,
    bg_tol: int = 24,
    feather_px: float = 1.2,
    pad_px: int = 4,
    remove_neutral_white_holes: bool = True,
    hole_min_v: int = 238,
    hole_max_chroma: int = 14,
    hole_min_area: int = 16,
    hole_max_area_frac: float = 0.08,
    inward_feather_px: float = 0.8,
) -> dict[str, Any]:
    """Extract a clean transparent RGBA sprite from a white-background raster.

    Uses border-seeded 4-connected exterior segmentation on near-white pixels so
    large intentional white highlights (e.g., fish belly, clouds, snow, white
    buildings) remain 100% opaque, while optionally punching enclosed interior
    neutral-white background loops (e.g., crossed insect legs or tree branch
    crotches) whose area lies in ``[hole_min_area, fg_area * hole_max_area_frac]``.
    Applies smooth inward alpha feathering (``inward_feather_px`` + ``feather_px``)
    with white-halo decontamination and tight-crops with uniform ``pad_px`` margin.

    Returns:
        dict containing ``orig_size``, ``cropped_size``, ``opaque_frac``,
        ``holes_punched_count``, ``holes_punched_px``, and diagnostic matting metadata.
    """
    in_path = Path(input_png)
    out_path = Path(output_png)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input sprite image not found: {in_path}")

    bg_tol_i = max(0, min(120, int(bg_tol)))
    feather_f = max(0.0, float(feather_px))
    inward_f = max(0.0, float(inward_feather_px))
    pad_i = max(0, int(pad_px))
    hole_min_v_i = max(180, min(255, int(hole_min_v)))
    hole_max_chroma_i = max(0, min(80, int(hole_max_chroma)))
    hole_min_area_i = max(1, int(hole_min_area))
    hole_max_frac_f = max(0.0, min(0.5, float(hole_max_area_frac)))

    with Image.open(in_path) as im:
        rgba_in = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    orig_h, orig_w = int(rgba_in.shape[0]), int(rgba_in.shape[1])
    orig_alpha = rgba_in[:, :, 3]

    # Alpha-composite onto white to evaluate near-white connectivity uniformly
    alpha_f = orig_alpha.astype(np.float32) / 255.0
    rgb_on_white = np.clip(
        np.round(
            rgba_in[:, :, :3].astype(np.float32) * alpha_f[:, :, None]
            + 255.0 * (1.0 - alpha_f[:, :, None])
        ),
        0,
        255,
    ).astype(np.uint8)

    cmin = rgb_on_white.min(axis=2)
    cmax = rgb_on_white.max(axis=2)
    chroma = cmax.astype(np.int16) - cmin.astype(np.int16)
    chroma_tol = bg_tol_i if bg_tol_i <= 24 else max(24, int(round(bg_tol_i * 0.75)))

    near_white = (cmin >= (255 - bg_tol_i)) & (chroma <= chroma_tol)
    bg_candidate = near_white | (orig_alpha <= 8)

    # Border-seeded exterior flood-fill via 1px padded 4-connected components.
    # All 4 borders connect to (0, 0), so only exterior background reachable from
    # the canvas boundary is removed; enclosed interior whites stay intact initially.
    padded = np.ones((orig_h + 2, orig_w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = bg_candidate.astype(np.uint8)
    _, labels = cv2.connectedComponents(padded, connectivity=4)
    exterior_bg = labels[1:-1, 1:-1] == labels[0, 0]

    fg_area_initial = int((~exterior_bg).sum())
    punched_holes_mask = np.zeros((orig_h, orig_w), dtype=bool)
    holes_punched_count = 0
    holes_punched_px = 0

    if remove_neutral_white_holes and fg_area_initial > 0 and hole_max_frac_f > 0.0:
        max_hole_area = int(round(fg_area_initial * hole_max_frac_f))
        if max_hole_area >= hole_min_area_i:
            # Candidate enclosed neutral-white background pockets (e.g., crossed legs/branches)
            hole_cand = (
                (cmax >= hole_min_v_i)
                & (cmin >= max(0, hole_min_v_i - hole_max_chroma_i))
                & (chroma <= hole_max_chroma_i)
                & (~exterior_bg)
                & (orig_alpha > 8)
            )
            if np.any(hole_cand):
                n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(
                    hole_cand.astype(np.uint8), connectivity=4
                )
                for idx in range(1, n_cc):
                    area_i = int(stats[idx, cv2.CC_STAT_AREA])
                    if hole_min_area_i <= area_i <= max_hole_area:
                        punched_holes_mask |= (cc_lab == idx)
                        holes_punched_count += 1
                        holes_punched_px += area_i

    transparent_bg = exterior_bg | punched_holes_mask
    interior_white_preserved_px = int((near_white & (~transparent_bg)).sum())
    fg_bin = (~transparent_bg).astype(np.uint8)

    # Compute feathered alpha strictly inside foreground (eliminating jagged 1px white halos)
    out_rgb = rgba_in[:, :, :3].astype(np.float32)
    eff_feather = max(feather_f, inward_f)
    if eff_feather > 0.0 and int(fg_bin.sum()) > 0:
        dist_in = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5)
        # Subtle inward inset pulls 1px white edge halo gently transparent without eroding thin limbs
        inset = max(0.30, inward_f * 0.65) if inward_f > 0.0 else 0.30
        ramp = np.clip((dist_in - inset) / max(eff_feather, 1e-3), 0.0, 1.0).astype(np.float32)
        sigma = max(0.35, eff_feather * 0.45)
        soft_alpha = cv2.GaussianBlur(ramp, (0, 0), sigmaX=sigma, sigmaY=sigma)
        # Keep interior solidly opaque once safely past the feather band
        solid_interior = dist_in >= (eff_feather + inset + 1.2)
        soft_alpha[solid_interior] = 1.0
        soft_alpha[transparent_bg] = 0.0
        final_alpha = soft_alpha * alpha_f

        # Gentle white-matte color decontamination on semi-transparent boundary fringe
        fringe = (final_alpha > 0.03) & (final_alpha < 0.96) & (~solid_interior)
        if np.any(fringe):
            a_eff = np.maximum(final_alpha, 0.35)[:, :, None]
            unpremul = np.clip(
                (out_rgb - (1.0 - final_alpha[:, :, None]) * 255.0) / a_eff,
                0.0,
                255.0,
            )
            blend = np.clip((0.96 - final_alpha) / 0.93, 0.0, 1.0)[:, :, None] * 0.78
            out_rgb = np.where(fringe[:, :, None], out_rgb * (1.0 - blend) + unpremul * blend, out_rgb)
    else:
        final_alpha = fg_bin.astype(np.float32) * alpha_f

    alpha_u8 = np.clip(np.round(final_alpha * 255.0), 0, 255).astype(np.uint8)
    rgb_u8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    # Zero RGB on fully transparent pixels for clean PNG compression and zero ghosting
    rgb_u8[alpha_u8 == 0] = 0

    full_rgba = np.dstack([rgb_u8, alpha_u8])

    ys, xs = np.where(alpha_u8 > 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params_out = {
        "bg_tol": bg_tol_i,
        "feather_px": feather_f,
        "pad_px": pad_i,
        "remove_neutral_white_holes": bool(remove_neutral_white_holes),
        "hole_min_v": hole_min_v_i,
        "hole_max_chroma": hole_max_chroma_i,
        "hole_min_area": hole_min_area_i,
        "hole_max_area_frac": hole_max_frac_f,
        "inward_feather_px": inward_f,
    }
    if ys.size == 0 or xs.size == 0:
        empty_rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
        Image.fromarray(empty_rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)
        return {
            "input_path": str(in_path),
            "output_path": str(out_path),
            "orig_size": [orig_w, orig_h],
            "cropped_size": [orig_w, orig_h],
            "opaque_frac": 0.0,
            "orig_opaque_frac": 0.0,
            "crop_bbox": None,
            "interior_white_preserved_px": 0,
            "holes_punched_count": holes_punched_count,
            "holes_punched_px": holes_punched_px,
            "empty_foreground": True,
            "params": params_out,
        }

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    crop_w, crop_h = bw + 2 * pad_i, bh + 2 * pad_i

    cropped_rgba = np.zeros((crop_h, crop_w, 4), dtype=np.uint8)
    cropped_rgba[pad_i : pad_i + bh, pad_i : pad_i + bw] = full_rgba[y0:y1, x0:x1]

    Image.fromarray(cropped_rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)

    opaque_frac = round(float((cropped_rgba[:, :, 3] >= 128).mean()), 6)
    orig_opaque_frac = round(float((alpha_u8 >= 128).mean()), 6)

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "orig_size": [orig_w, orig_h],
        "cropped_size": [crop_w, crop_h],
        "opaque_frac": opaque_frac,
        "orig_opaque_frac": orig_opaque_frac,
        "crop_bbox": [x0, y0, bw, bh],
        "interior_white_preserved_px": interior_white_preserved_px,
        "holes_punched_count": holes_punched_count,
        "holes_punched_px": holes_punched_px,
        "empty_foreground": False,
        "params": params_out,
    }


def snap_exterior_white(
    input_png: str | Path,
    output_png: str | Path,
    threshold: int = 244,
    max_chroma: int = 12,
) -> dict[str, Any]:
    """Snap ONLY 4-connected border-reachable near-white exterior pixels to exact #FFFFFF.

    Eliminates subtle off-white raster margins (e.g., Nano Banana #FDFDFD borders) so
    H1/H2 panels blend invisibly onto pure #FFFFFF canvases without altering any interior
    white features (snow, ice wedges, clouds, specular highlights).
    """
    in_path = Path(input_png)
    out_path = Path(output_png)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input image not found: {in_path}")

    thr_i = max(180, min(255, int(threshold)))
    mc_i = max(0, min(80, int(max_chroma)))

    with Image.open(in_path) as im:
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
            rgb = arr[:, :, :3]
        else:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
            rgb = arr

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    cmin = rgb.min(axis=2)
    cmax = rgb.max(axis=2)
    chroma = cmax.astype(np.int16) - cmin.astype(np.int16)

    near_white = (cmin >= thr_i) & (chroma <= mc_i)
    padded = np.ones((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = near_white.astype(np.uint8)
    _, labels = cv2.connectedComponents(padded, connectivity=4)
    exterior_mask = labels[1:-1, 1:-1] == labels[0, 0]

    already_pure_white = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 255) & (rgb[:, :, 2] == 255)
    to_snap = exterior_mask & (~already_pure_white)
    if has_alpha:
        to_snap &= arr[:, :, 3] > 0

    snapped_px = int(to_snap.sum())
    if snapped_px > 0:
        arr[to_snap, 0] = 255
        arr[to_snap, 1] = 255
        arr[to_snap, 2] = 255

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA" if has_alpha else "RGB").save(out_path, format="PNG", optimize=True)

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "image_size": [w, h],
        "snapped_px": snapped_px,
        "snapped_frac": round(snapped_px / float(max(w * h, 1)), 6),
        "exterior_white_px": int(exterior_mask.sum()),
        "interior_near_white_preserved_px": int((near_white & (~exterior_mask)).sum()),
        "params": {"threshold": thr_i, "max_chroma": mc_i},
    }


# ---------------------------------------------------------------------------
# 2. Nano Banana Text-Free Base Artwork Gate: audit_textfree_base
# ---------------------------------------------------------------------------
def _compute_hsv_luminance_stats(rgb: np.ndarray) -> dict[str, float]:
    """Compute HSV luminance & saturation shares aligned with verify_figure_gate.py."""
    arr = rgb.astype(np.float32) / 255.0
    if arr.size == 0:
        return {
            "white_frac": 0.0,
            "dark_frac": 0.0,
            "vdark_frac": 0.0,
            "bright_bg_frac": 0.0,
            "vivid_light_frac": 0.0,
            "mean_v": 0.0,
        }
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    chroma = cmax - cmin
    val = cmax
    sat = np.where(cmax > 0.0, chroma / np.where(cmax > 0.0, cmax, 1.0), 0.0)

    white_mask = (val >= 0.95) & (sat <= 0.05)
    dark_mask = val < 0.35
    vdark_mask = val < 0.25
    bright_bg_mask = val >= 0.78
    vivid_light_mask = (sat >= 0.30) & (val >= 0.35) & (~white_mask)

    return {
        "white_frac": round(float(white_mask.mean()), 6),
        "dark_frac": round(float(dark_mask.mean()), 6),
        "vdark_frac": round(float(vdark_mask.mean()), 6),
        "bright_bg_frac": round(float(bright_bg_mask.mean()), 6),
        "vivid_light_frac": round(float(vivid_light_mask.mean()), 6),
        "mean_v": round(float(val.mean()), 6),
    }


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(max(union, 1))


def _evaluate_glyph_candidate(
    gray: np.ndarray,
    mask_local: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    work_w: int,
    work_h: int,
    source: str,
    forced_polarity: str | None = None,
) -> dict[str, Any] | None:
    """Validate a single candidate glyph component using geometry, contrast & solidity."""
    min_dim = min(work_w, work_h)
    min_h = max(8, int(round(0.008 * min_dim)))
    max_h = min(120, max(36, int(round(0.12 * work_h))))
    max_w = min(105, max(32, int(round(0.10 * work_w))))

    if h < min_h or h > max_h or w < 2 or w > max_w:
        return None
    aspect = w / float(h)
    if aspect < 0.08 or aspect > 2.4:
        return None

    area = int(mask_local.sum())
    bbox_area = w * h
    if area < 10:
        return None
    fill = area / float(bbox_area)
    if fill < 0.12:
        return None
    # Narrow bars ('I', 'l', '1') can have high fill; wider characters cannot be solid rectangles
    if aspect >= 0.35 and fill > 0.86:
        return None
    if aspect < 0.35 and fill > 0.97:
        return None

    # Compute solidity via convex hull to reject solid circles/pebbles/tree canopies/windows
    ys, xs = np.nonzero(mask_local)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    solidity = (area / hull_area) if hull_area > 1.0 else 1.0

    # Reject uniform solid convex blobs (circles, pebbles, bubbles, tree tops, square windows)
    if aspect > 0.42 and fill > 0.74 and solidity > 0.93:
        return None

    # Local foreground-vs-ring contrast check on original grayscale
    pad = 2
    rx0 = max(0, x - pad)
    ry0 = max(0, y - pad)
    rx1 = min(work_w, x + w + pad)
    ry1 = min(work_h, y + h + pad)
    patch = gray[ry0:ry1, rx0:rx1]

    pad_mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    ox, oy = x - rx0, y - ry0
    pad_mask[oy : oy + h, ox : ox + w] = mask_local

    kernel = np.ones((5, 5), dtype=np.uint8)
    ring = cv2.dilate(pad_mask, kernel, iterations=1) - pad_mask
    in_vals = patch[pad_mask > 0]
    ring_vals = patch[ring > 0]
    if in_vals.size == 0 or ring_vals.size == 0:
        return None

    m_in = float(in_vals.mean())
    m_ring = float(ring_vals.mean())
    contrast = abs(m_in - m_ring)
    if contrast < 32.0:
        return None

    polarity = forced_polarity or ("dark_on_light" if m_in < m_ring else "light_on_dark")
    if polarity == "dark_on_light" and m_in >= m_ring:
        return None
    if polarity == "light_on_dark" and m_in <= m_ring:
        return None

    # Require crispness (internal stroke consistency): low std inside glyph relative to contrast
    in_std = float(in_vals.std())
    if in_std > max(48.0, contrast * 0.95):
        return None

    # Stroke-width estimate via Euclidean distance transform (reject hairline veins/bristles)
    dist_dt = cv2.distanceTransform(mask_local, cv2.DIST_L2, 3)
    fg_d = dist_dt[mask_local > 0]
    sw_max = float(fg_d.max()) * 2.0 if fg_d.size > 0 else 0.0
    sw_ratio = sw_max / float(max(h, 1))
    if sw_ratio < 0.11:
        return None

    # Flag ultra-hollow circular cell rings (e.g., stomata/spores) for run-level filtering
    is_hollow_ring = (0.72 <= aspect <= 1.38) and (fill < 0.28) and (solidity < 0.45)

    return {
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "cx": x + w * 0.5,
        "cy": y + h * 0.5,
        "fill": round(fill, 4),
        "solidity": round(solidity, 4),
        "contrast": round(contrast, 2),
        "in_mean": round(m_in, 2),
        "ring_std": round(float(ring_vals.std()), 2),
        "sw_max": round(sw_max, 3),
        "sw_ratio": round(sw_ratio, 4),
        "is_hollow_ring": is_hollow_ring,
        "polarity": polarity,
        "source": source,
    }


def _detect_stray_text_regions(rgb: np.ndarray, art_mode: str = "h1-scene") -> list[dict[str, Any]]:
    """Detect accidental leaked text / garbled AI glyph clusters via sprite-aware MSER + adaptive CC."""
    orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
    if orig_h < 32 or orig_w < 32:
        return []

    mode_clean = str(art_mode or "h1-scene").strip().lower()
    if mode_clean not in VALID_ART_MODES:
        raise ValueError(f"Unsupported art_mode {art_mode!r}; expected one of {sorted(VALID_ART_MODES)}.")
    is_sprite = mode_clean == "h2-sprite"

    max_side = 1400
    scale = 1.0
    if max(orig_h, orig_w) > max_side:
        scale = max_side / float(max(orig_h, orig_w))
        work_w = max(32, int(round(orig_w * scale)))
        work_h = max(32, int(round(orig_h * scale)))
        rgb_work = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = orig_w, orig_h
        rgb_work = rgb

    gray = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2GRAY)
    # Slight blur restores multi-level stability for MSER on crisp vector/rendered fonts
    gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0.7)

    candidates: list[dict[str, Any]] = []

    # Cue 1: OpenCV MSER (both dark-on-light and light-on-dark extremal regions)
    work_area = work_w * work_h
    mser = cv2.MSER_create(
        delta=4,
        min_area=max(12, int(round(work_area * 1.0e-5))),
        max_area=max(600, int(round(work_area * 0.008))),
        max_variation=0.40,
    )
    mser.setPass2Only(False)
    regions, bboxes = mser.detectRegions(gray_smooth)
    for pts, box in zip(regions, bboxes):
        x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        if w <= 1 or h <= 7 or w > 110 or h > 125:
            continue
        local_mask = np.zeros((h, w), dtype=np.uint8)
        lx = np.clip(pts[:, 0] - x, 0, w - 1)
        ly = np.clip(pts[:, 1] - y, 0, h - 1)
        local_mask[ly, lx] = 1
        cand = _evaluate_glyph_candidate(gray, local_mask, x, y, w, h, work_w, work_h, source="mser")
        if cand is not None:
            candidates.append(cand)

    # Cue 2: Adaptive-threshold connected components (high recall on thin/small crisp labels)
    block_sz = 21 if min(work_w, work_h) >= 120 else 11
    bw_dark = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 16
    )
    bw_light = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_sz, -16
    )
    for bw, pol in ((bw_dark, "dark_on_light"), (bw_light, "light_on_dark")):
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        for idx in range(1, n_cc):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 10 or w <= 1 or h <= 7 or w > 110 or h > 125:
                continue
            local_mask = (cc_labels[y : y + h, x : x + w] == idx).astype(np.uint8)
            cand = _evaluate_glyph_candidate(
                gray, local_mask, x, y, w, h, work_w, work_h, source="adaptive_cc", forced_polarity=pol
            )
            if cand is not None:
                candidates.append(cand)

    if not candidates:
        return []

    # Deduplicate overlapping candidates within each polarity (prefer highest contrast)
    deduped: list[dict[str, Any]] = []
    for pol in ("dark_on_light", "light_on_dark"):
        pol_cands = [c for c in candidates if c["polarity"] == pol]
        pol_cands.sort(key=lambda c: (c["contrast"], c["h"]), reverse=True)
        kept: list[dict[str, Any]] = []
        for c in pol_cands:
            box_c = (c["x"], c["y"], c["w"], c["h"])
            dup = False
            for k in kept:
                box_k = (k["x"], k["y"], k["w"], k["h"])
                if _bbox_iou(box_c, box_k) >= 0.45:
                    dup = True
                    break
                # Also suppress nested inner holes or nearly concentric sub-strokes
                if (
                    c["x"] >= k["x"] - 1
                    and c["y"] >= k["y"] - 1
                    and c["x"] + c["w"] <= k["x"] + k["w"] + 1
                    and c["y"] + c["h"] <= k["y"] + k["h"] + 1
                ):
                    dup = True
                    break
            if not dup:
                kept.append(c)
        deduped.extend(kept)

    # Sprite-aware geometric text-line discriminators (100% recall on real typography,
    # high rejection of mottled barnacles/algae/bristles/organic textures)
    min_med_contrast = 50.0 if is_sprite else 42.0
    max_cy_std_ratio = 0.22 if is_sprite else 0.28
    max_bot_std_ratio = 0.18 if is_sprite else 0.24
    min_on_baseline_frac = 0.72 if is_sprite else 0.65
    max_ring_noise_ratio = 0.33 if is_sprite else 0.48
    max_ink_var_ratio = 0.24 if is_sprite else 0.36
    min_line_aspect = 1.65 if is_sprite else 1.30

    # Group same-polarity glyph candidates into horizontal-aligned runs
    detected_runs: list[dict[str, Any]] = []
    for pol in ("dark_on_light", "light_on_dark"):
        items = [c for c in deduped if c["polarity"] == pol]
        n = len(items)
        if n < 3:
            continue
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(n):
            a = items[i]
            for j in range(i + 1, n):
                b = items[j]
                h_max = max(a["h"], b["h"])
                h_min = min(a["h"], b["h"])
                if h_min / float(h_max) < 0.48:
                    continue
                cy_diff = abs(a["cy"] - b["cy"])
                bot_diff = abs((a["y"] + a["h"]) - (b["y"] + b["h"]))
                if cy_diff > 0.36 * h_max and bot_diff > 0.24 * h_max:
                    continue
                # Horizontal spacing between boxes
                left_end = min(a["x"] + a["w"], b["x"] + b["w"])
                right_start = max(a["x"], b["x"])
                dx_gap = right_start - left_end
                if dx_gap > 1.45 * h_max:
                    continue
                if dx_gap < -0.55 * min(a["w"], b["w"]):
                    continue
                union(i, j)

        clusters: dict[int, list[dict[str, Any]]] = {}
        for i in range(n):
            clusters.setdefault(find(i), []).append(items[i])

        for cl in clusters.values():
            cl.sort(key=lambda c: c["x"])
            # Collapse vertically stacked diacritics / overlapping sub-pieces into x-slots
            slots: list[dict[str, Any]] = []
            for g in cl:
                if not slots:
                    slots.append(g)
                    continue
                prev = slots[-1]
                overlap_x = min(prev["x"] + prev["w"], g["x"] + g["w"]) - max(prev["x"], g["x"])
                if overlap_x > 0.55 * min(prev["w"], g["w"]):
                    if g["h"] > prev["h"]:
                        slots[-1] = g
                else:
                    slots.append(g)

            if len(slots) < 3:
                continue

            hs = np.array([g["h"] for g in slots], dtype=np.float32)
            cys = np.array([g["cy"] for g in slots], dtype=np.float32)
            bots = np.array([g["y"] + g["h"] for g in slots], dtype=np.float32)
            contrasts = np.array([g["contrast"] for g in slots], dtype=np.float32)
            rstds = np.array([g["ring_std"] for g in slots], dtype=np.float32)
            imeans = np.array([g["in_mean"] for g in slots], dtype=np.float32)
            sws = np.array([g["sw_max"] for g in slots], dtype=np.float32)

            med_h = float(np.median(hs))
            med_contrast = float(np.median(contrasts))
            if med_contrast < min_med_contrast:
                continue
            if float(np.std(cys)) > max_cy_std_ratio * max(med_h, 1.0):
                continue
            if float(np.std(bots)) > max_bot_std_ratio * max(med_h, 1.0):
                continue

            # Require strong horizontal baseline alignment across glyphs
            med_bot = float(np.median(bots))
            on_base = sum(
                1 for b_val in bots if abs(float(b_val) - med_bot) <= max(2.0, 0.16 * med_h)
            ) / float(len(slots))
            if on_base < min_on_baseline_frac:
                continue

            # Local background ring cleanliness & consistent ink luminance across glyphs
            ring_noise = float(np.median(rstds / np.maximum(contrasts, 1.0)))
            if ring_noise > max_ring_noise_ratio:
                continue
            ink_var = float(np.std(imeans)) / max(med_contrast, 1.0)
            if ink_var > max_ink_var_ratio:
                continue

            # Stroke-width consistency (reject irregular blotchy rock/barnacle speckles)
            sw_mean = float(np.mean(sws))
            sw_cv = float(np.std(sws)) / max(sw_mean, 1.0)
            max_sw_ratio = float(np.max(sws)) / max(med_h, 1.0)
            if is_sprite and max_sw_ratio > 0.50 and sw_cv > 0.30:
                continue

            # Reject runs dominated by hollow circular cell rings (stomata/spores)
            if sum(1 for g in slots if g["is_hollow_ring"]) >= len(slots) - 1:
                continue

            # Reject uniform fence-post / tick-mark / hatch bar sequences
            all_uniform_bars = all(
                (g["w"] / float(g["h"]) < 0.28) and (g["fill"] > 0.85) and (g["solidity"] > 0.94)
                for g in slots
            )
            if all_uniform_bars:
                continue

            # Require genuine glyph-like concavity/complexity in at least 2 members
            letterlike = sum(
                1 for g in slots if (g["solidity"] < 0.90) or (g["fill"] < 0.68)
            )
            if letterlike < 2:
                continue

            rx0 = min(g["x"] for g in slots)
            ry0 = min(g["y"] for g in slots)
            rx1 = max(g["x"] + g["w"] for g in slots)
            ry1 = max(g["y"] + g["h"] for g in slots)
            rw, rh = rx1 - rx0, ry1 - ry0
            if rw / float(max(rh, 1)) < min_line_aspect:
                continue

            # Check gaps aren't wildly scattered
            gaps = [
                max(0, slots[k + 1]["x"] - (slots[k]["x"] + slots[k]["w"]))
                for k in range(len(slots) - 1)
            ]
            if gaps:
                med_gap = float(np.median(gaps))
                if med_gap > 1.25 * max(med_h, 1.0):
                    continue
                if is_sprite and med_gap > 0.60 * max(med_h, 1.0) and ring_noise > 0.24:
                    continue

            confidence = min(
                0.99,
                round(
                    0.45
                    + 0.08 * min(len(slots), 6)
                    + 0.15 * min(med_contrast / 120.0, 1.0),
                    3,
                ),
            )
            detected_runs.append(
                {
                    "x0": rx0,
                    "y0": ry0,
                    "x1": rx1,
                    "y1": ry1,
                    "glyph_count": len(slots),
                    "polarity": pol,
                    "mean_contrast": round(float(contrasts.mean()), 2),
                    "confidence": confidence,
                }
            )

    if not detected_runs:
        return []

    # Merge closely adjacent same-line phrase boxes (e.g., two words separated by a space)
    detected_runs.sort(key=lambda r: (r["y0"], r["x0"]))
    merged: list[dict[str, Any]] = []
    for run in detected_runs:
        attached = False
        for m in merged:
            if m["polarity"] != run["polarity"]:
                continue
            mh = m["y1"] - m["y0"]
            rh = run["y1"] - run["y0"]
            y_overlap = min(m["y1"], run["y1"]) - max(m["y0"], run["y0"])
            x_gap = max(run["x0"] - m["x1"], m["x0"] - run["x1"])
            if y_overlap >= 0.45 * min(mh, rh) and x_gap <= 1.6 * max(mh, rh):
                m["x0"] = min(m["x0"], run["x0"])
                m["y0"] = min(m["y0"], run["y0"])
                m["x1"] = max(m["x1"], run["x1"])
                m["y1"] = max(m["y1"], run["y1"])
                m["glyph_count"] += run["glyph_count"]
                m["mean_contrast"] = round((m["mean_contrast"] + run["mean_contrast"]) * 0.5, 2)
                m["confidence"] = round(max(m["confidence"], run["confidence"]), 3)
                attached = True
                break
        if not attached:
            merged.append(dict(run))

    # Map bounding boxes back to original pixel coordinates
    inv_scale = 1.0 / scale
    results: list[dict[str, Any]] = []
    for m in merged:
        ox0 = max(0, int(math.floor(m["x0"] * inv_scale)))
        oy0 = max(0, int(math.floor(m["y0"] * inv_scale)))
        ox1 = min(orig_w, int(math.ceil(m["x1"] * inv_scale)))
        oy1 = min(orig_h, int(math.ceil(m["y1"] * inv_scale)))
        results.append(
            {
                "bbox": [ox0, oy0, max(1, ox1 - ox0), max(1, oy1 - oy0)],
                "glyph_count": int(m["glyph_count"]),
                "polarity": m["polarity"],
                "mean_contrast": m["mean_contrast"],
                "confidence": m["confidence"],
            }
        )
    return results


def audit_textfree_base(
    input_png: str | Path,
    pool: str = "B",
    art_mode: str = "h1-scene",
) -> dict[str, Any]:
    """Audit a text-free base illustration or sprite BEFORE vector overlay.

    Checks:
      1. Curated105 light-vivid luminance ceiling (dark_frac V < 0.35 must not
         exceed Pool A: 0.08, Pool B: 0.20, Pool C: 0.16).
      2. Sprite-aware OpenCV MSER + adaptive connected-component horizontal glyph
         run detection for accidentally leaked AI text or garbled pseudo-labels
         (``art_mode="h2-sprite"`` applies stronger organic-texture discrimination
         while preserving 100% recall on genuine rendered text strings).

    Returns:
        dict with top-level ``pass`` boolean, ``suspected_text_regions`` list of
        bounding-box dicts, ``luminance`` metrics, ``art_mode``, ``warnings``, and ``errors``.
    """
    in_path = Path(input_png)
    if not in_path.is_file():
        raise FileNotFoundError(f"Base artwork image not found: {in_path}")
    norm_pool = _normalize_pool(pool)
    norm_art_mode = str(art_mode or "h1-scene").strip().lower()
    if norm_art_mode not in VALID_ART_MODES:
        raise ValueError(f"Unsupported art_mode {art_mode!r}; expected one of {sorted(VALID_ART_MODES)}.")

    with Image.open(in_path) as im:
        rgb = _flatten_rgba_to_white(im)

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    lum = _compute_hsv_luminance_stats(rgb)
    dark_ceiling = POOL_DARK_CEILINGS[norm_pool]
    dark_warn = POOL_DARK_WARNINGS[norm_pool]
    vdark_warn = POOL_VDARK_WARNINGS[norm_pool]

    errors: list[str] = []
    warnings: list[str] = []

    luminance_pass = lum["dark_frac"] <= dark_ceiling
    if not luminance_pass:
        errors.append(
            f"Pool {norm_pool} dark_frac={lum['dark_frac']:.4f} (V<0.35) exceeds "
            f"light-vivid ceiling {dark_ceiling:.2f}."
        )
    elif lum["dark_frac"] > dark_warn:
        warnings.append(
            f"Pool {norm_pool} dark_frac={lum['dark_frac']:.4f} approaches ceiling {dark_ceiling:.2f} (warn>{dark_warn:.2f})."
        )

    if lum["vdark_frac"] > vdark_warn:
        warnings.append(
            f"Pool {norm_pool} vdark_frac={lum['vdark_frac']:.4f} (V<0.25) exceeds soft target {vdark_warn:.2f}."
        )
    if norm_pool == "A" and lum["white_frac"] < 0.35:
        warnings.append(
            f"Pool A white_frac={lum['white_frac']:.4f} is below 0.35; verify pure-white canvas framing."
        )
    if norm_pool == "C" and lum["bright_bg_frac"] < 0.35:
        warnings.append(
            f"Pool C bright_bg_frac={lum['bright_bg_frac']:.4f} (V>=0.78) is below 0.35."
        )
    if lum["vivid_light_frac"] < 0.03:
        warnings.append(
            f"Low vivid_light_frac={lum['vivid_light_frac']:.4f}; base art may appear washed-out."
        )

    suspected_regions = _detect_stray_text_regions(rgb, art_mode=norm_art_mode)
    textfree_pass = len(suspected_regions) == 0
    if not textfree_pass:
        errors.append(
            f"Detected {len(suspected_regions)} suspected stray text/glyph cluster(s); "
            f"inspect or regenerate text-free base before vector overlay."
        )

    overall_pass = bool(luminance_pass and textfree_pass)
    return {
        "input_path": str(in_path),
        "pool": norm_pool,
        "art_mode": norm_art_mode,
        "image_size": [w, h],
        "luminance": {
            **lum,
            "dark_ceiling": dark_ceiling,
            "luminance_pass": luminance_pass,
        },
        "text_detection": {
            "suspected_text_count": len(suspected_regions),
            "suspected_text_regions": suspected_regions,
            "textfree_pass": textfree_pass,
        },
        "suspected_text_regions": suspected_regions,
        "warnings": warnings,
        "errors": errors,
        "pass": overall_pass,
    }


# ---------------------------------------------------------------------------
# 3. Coordinate Grid Preview Overlay: render_coord_grid_overlay
# ---------------------------------------------------------------------------
def render_coord_grid_overlay(
    input_png: str | Path,
    output_png: str | Path,
    viewbox_w: float = 1600,
    viewbox_h: float = 1000,
    step: int = 100,
) -> dict[str, Any]:
    """Draw a semi-transparent SVG viewBox coordinate grid & ruler overlay onto a preview copy.

    Adds crisp outer ruler gutters so coordinate labels never obscure artwork edges,
    dual-contrast major/minor gridlines over the artwork, and subtle interior
    ``(x, y)`` intersection pills so vector authors can read exact anchor positions.
    """
    in_path = Path(input_png)
    out_path = Path(output_png)
    if not in_path.is_file():
        raise FileNotFoundError(f"Base artwork image not found: {in_path}")

    vb_w = _finite_number(viewbox_w, "viewbox_w", positive=True)
    vb_h = _finite_number(viewbox_h, "viewbox_h", positive=True)
    step_f = _finite_number(step, "step", positive=True)

    with Image.open(in_path) as im:
        base_rgba = im.convert("RGBA")

    img_w, img_h = base_rgba.size
    sx = img_w / vb_w
    sy = img_h / vb_h

    # Outer ruler margins scaled gently to image resolution
    scale_ui = max(0.75, min(1.6, min(img_w, img_h) / 1000.0))
    margin_top = int(round(52 * scale_ui))
    margin_left = int(round(62 * scale_ui))
    margin_right = int(round(26 * scale_ui))
    margin_bottom = int(round(32 * scale_ui))

    out_w = img_w + margin_left + margin_right
    out_h = img_h + margin_top + margin_bottom

    canvas = Image.new("RGBA", (out_w, out_h), (247, 249, 252, 255))
    canvas.paste(base_rgba, (margin_left, margin_top), base_rgba)

    overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    font_title = _load_arial_font(int(round(14 * scale_ui)), bold=True)
    font_tick = _load_arial_font(int(round(13 * scale_ui)), bold=True)
    font_pill = _load_arial_font(int(round(11 * scale_ui)), bold=False)

    # Banner & ruler background strips
    draw.rectangle([0, 0, out_w, margin_top], fill=(241, 245, 249, 255))
    draw.rectangle([0, margin_top, margin_left, out_h], fill=(241, 245, 249, 255))
    draw.rectangle([margin_left, margin_top + img_h, out_w, out_h], fill=(241, 245, 249, 255))
    draw.rectangle([margin_left + img_w, margin_top, out_w, margin_top + img_h], fill=(241, 245, 249, 255))

    banner = (
        f"SVG viewBox: 0 0 {_fmt_num(vb_w)} {_fmt_num(vb_h)}  |  "
        f"major={_fmt_num(step_f)}  minor={_fmt_num(step_f * 0.5)}  |  src={img_w}x{img_h}px"
    )
    draw.text((margin_left + 4, int(round(5 * scale_ui))), banner, fill=(30, 41, 59, 255), font=font_title)

    # Minor gridlines (step / 2)
    minor_step = step_f * 0.5
    if minor_step > 0:
        x_val = minor_step
        while x_val < vb_w - 1e-6:
            if abs((x_val / step_f) - round(x_val / step_f)) > 1e-3:
                px = margin_left + int(round(x_val * sx))
                draw.line([(px, margin_top), (px, margin_top + img_h)], fill=(255, 255, 255, 55), width=2)
                draw.line([(px, margin_top), (px, margin_top + img_h)], fill=(0, 119, 182, 52), width=1)
                draw.line([(px, margin_top - 5), (px, margin_top)], fill=(100, 116, 139, 220), width=1)
            x_val += minor_step

        y_val = minor_step
        while y_val < vb_h - 1e-6:
            if abs((y_val / step_f) - round(y_val / step_f)) > 1e-3:
                py = margin_top + int(round(y_val * sy))
                draw.line([(margin_left, py), (margin_left + img_w, py)], fill=(255, 255, 255, 55), width=2)
                draw.line([(margin_left, py), (margin_left + img_w, py)], fill=(0, 119, 182, 52), width=1)
                draw.line([(margin_left - 5, py), (margin_left, py)], fill=(100, 116, 139, 220), width=1)
            y_val += minor_step

    # Major gridlines + outer ticks & numeric labels
    x_ticks: list[float] = []
    xv = 0.0
    while xv <= vb_w + 1e-6:
        x_ticks.append(min(xv, vb_w))
        xv += step_f
    if abs(x_ticks[-1] - vb_w) > 1e-3:
        x_ticks.append(vb_w)

    y_ticks: list[float] = []
    yv = 0.0
    while yv <= vb_h + 1e-6:
        y_ticks.append(min(yv, vb_h))
        yv += step_f
    if abs(y_ticks[-1] - vb_h) > 1e-3:
        y_ticks.append(vb_h)

    for xv in x_ticks:
        px = margin_left + int(round(xv * sx))
        # Dual-contrast line (white halo + cobalt/crimson accent) readable on light & dark regions
        draw.line([(px, margin_top), (px, margin_top + img_h)], fill=(255, 255, 255, 115), width=3)
        draw.line([(px, margin_top), (px, margin_top + img_h)], fill=(0, 109, 178, 135), width=1)
        # Top & bottom ruler ticks
        draw.line([(px, margin_top - 8), (px, margin_top)], fill=(15, 23, 42, 255), width=2)
        draw.line([(px, margin_top + img_h), (px, margin_top + img_h + 7)], fill=(15, 23, 42, 255), width=2)
        lbl = _fmt_num(xv)
        tb = draw.textbbox((0, 0), lbl, font=font_tick)
        tw = tb[2] - tb[0]
        tx = max(margin_left - 4, min(out_w - tw - 4, px - (tb[0] + tb[2]) // 2))
        draw.text((tx, margin_top - 12 - tb[3]), lbl, fill=(15, 23, 42, 255), font=font_tick)
        draw.text((tx, margin_top + img_h + 9 - tb[1]), lbl, fill=(71, 85, 105, 255), font=font_tick)

    for yv in y_ticks:
        py = margin_top + int(round(yv * sy))
        draw.line([(margin_left, py), (margin_left + img_w, py)], fill=(255, 255, 255, 115), width=3)
        draw.line([(margin_left, py), (margin_left + img_w, py)], fill=(0, 109, 178, 135), width=1)
        # Left & right ruler ticks
        draw.line([(margin_left - 8, py), (margin_left, py)], fill=(15, 23, 42, 255), width=2)
        draw.line([(margin_left + img_w, py), (margin_left + img_w + 7, py)], fill=(15, 23, 42, 255), width=2)
        lbl = _fmt_num(yv)
        tb = draw.textbbox((0, 0), lbl, font=font_tick)
        ty = max(margin_top - 4, min(out_h - tb[3] - 2, py - (tb[1] + tb[3]) // 2))
        draw.text((margin_left - 12 - tb[2], ty), lbl, fill=(15, 23, 42, 255), font=font_tick)

    # Interior (x, y) intersection coordinate pills every 2*step for effortless mid-canvas reading
    for xi, xv in enumerate(x_ticks):
        if xi == 0 or xi == len(x_ticks) - 1 or (xi % 2 != 0):
            continue
        px = margin_left + int(round(xv * sx))
        for yi, yv in enumerate(y_ticks):
            if yi == 0 or yi == len(y_ticks) - 1 or (yi % 2 != 0):
                continue
            py = margin_top + int(round(yv * sy))
            # Small crosshair dot
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(217, 4, 41, 195), outline=(255, 255, 255, 220))
            tag = f"{_fmt_num(xv)},{_fmt_num(yv)}"
            tb = draw.textbbox((0, 0), tag, font=font_pill)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            bx0, by0 = px + 5, py + 4
            bx1, by1 = bx0 + tw + 8, by0 + th + 6
            if bx1 < margin_left + img_w - 4 and by1 < margin_top + img_h - 4:
                draw.rectangle([bx0, by0, bx1, by1], fill=(255, 255, 255, 196), outline=(0, 109, 178, 165), width=1)
                draw.text((bx0 + 4 - tb[0], by0 + 3 - tb[1]), tag, fill=(15, 23, 42, 235), font=font_pill)

    # Crisp frame around actual artwork viewport
    draw.rectangle(
        [margin_left, margin_top, margin_left + img_w - 1, margin_top + img_h - 1],
        outline=(15, 23, 42, 230),
        width=2,
    )

    composed = Image.alpha_composite(canvas, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_path, format="PNG", optimize=True)

    return {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "input_size": [img_w, img_h],
        "output_size": [out_w, out_h],
        "viewbox": [0, 0, vb_w, vb_h],
        "step": step_f,
        "scale_px_per_vb": [round(sx, 6), round(sy, 6)],
        "ruler_margins_px": {
            "top": margin_top,
            "left": margin_left,
            "right": margin_right,
            "bottom": margin_bottom,
        },
    }


# ---------------------------------------------------------------------------
# 4. Base64 Data-URI & Provenance-Tagged <image> Builder
# ---------------------------------------------------------------------------
def _encode_image_with_meta(img_path: str | Path) -> tuple[str, int, int, str, str]:
    raw_str = str(img_path)
    if EXTERNAL_SCHEME_RE.match(raw_str):
        raise ValueError(f"External URLs are strictly forbidden in hybrid SVG <image>: {raw_str!r}")

    p = Path(img_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")

    raw_bytes = p.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as im:
        fmt = (im.format or "").upper()
        nat_w, nat_h = im.size
        im.load()
        if fmt == "PNG":
            mime = "image/png"
            payload_bytes = raw_bytes
        elif fmt in {"JPEG", "JPG"}:
            mime = "image/jpeg"
            payload_bytes = raw_bytes
        else:
            # Convert WebP/BMP/TIFF/etc. to PNG so Gate A/B base64 whitelist always passes
            buf = io.BytesIO()
            im.convert("RGBA").save(buf, format="PNG", optimize=True)
            mime = "image/png"
            payload_bytes = buf.getvalue()

    b64 = base64.b64encode(payload_bytes).decode("ascii")
    sha = hashlib.sha256(payload_bytes).hexdigest()
    return f"data:{mime};base64,{b64}", int(nat_w), int(nat_h), mime, sha


def encode_image_data_uri(img_path: str | Path) -> str:
    """Read a local raster image and return a verified base64 PNG/JPEG data URI."""
    uri, _, _, _, _ = _encode_image_with_meta(img_path)
    return uri


def make_image_element(
    img_path: str | Path,
    x: float,
    y: float,
    w: float,
    h: float,
    art_mode: str = "h1-scene",
    source_fig: str | None = None,
    preserve_aspect: str = "xMidYMid slice",
    clip_id: str | None = None,
    elem_id: str | None = None,
    opacity: float | None = None,
) -> str:
    """Generate a base64-embedded SVG ``<image>`` element with mandatory provenance attributes.

    Enforces:
      - Local file only (external URLs raise ``ValueError``).
      - Inline ``data:image/(png|jpeg);base64,...`` payload.
      - Mandatory provenance: ``data-source-fig="<id>"`` when ``source_fig`` is given,
        otherwise ``data-art-mode="h1-scene|h2-sprite"``.
    """
    xf = _finite_number(x, "x")
    yf = _finite_number(y, "y")
    wf = _finite_number(w, "w", positive=True)
    hf = _finite_number(h, "h", positive=True)

    data_uri, nat_w, nat_h, _, _ = _encode_image_with_meta(img_path)

    attrs: dict[str, str] = {}
    if elem_id:
        clean_id = str(elem_id).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]*", clean_id):
            raise ValueError(f"Invalid SVG element id: {elem_id!r}")
        attrs["id"] = clean_id

    attrs["x"] = _fmt_num(xf)
    attrs["y"] = _fmt_num(yf)
    attrs["width"] = _fmt_num(wf)
    attrs["height"] = _fmt_num(hf)
    attrs["preserveAspectRatio"] = str(preserve_aspect or "xMidYMid slice").strip()
    attrs["href"] = data_uri

    src_clean = str(source_fig).strip() if source_fig is not None else ""
    if src_clean:
        attrs["data-source-fig"] = src_clean
    else:
        mode_clean = str(art_mode or "").strip().lower()
        if mode_clean not in VALID_ART_MODES:
            raise ValueError(
                f"art_mode must be one of {sorted(VALID_ART_MODES)} when source_fig is not set, got {art_mode!r}"
            )
        attrs["data-art-mode"] = mode_clean

    attrs["data-natural-size"] = f"{nat_w}x{nat_h}"

    if clip_id:
        cid = str(clip_id).strip().lstrip("#")
        if not cid:
            raise ValueError("clip_id cannot be empty.")
        attrs["clip-path"] = f"url(#{cid})"

    if opacity is not None:
        op = _finite_number(opacity, "opacity")
        if op < 0.0 or op > 1.0:
            raise ValueError(f"opacity must be in [0, 1], got {opacity!r}")
        attrs["opacity"] = _fmt_num(op)

    elem = etree.Element("image", attrs)
    return etree.tostring(elem, encoding="unicode")


# ---------------------------------------------------------------------------
# 5. Six-Layer Hybrid SVG Compositor & Validator: compose_hybrid_svg
# ---------------------------------------------------------------------------
_LOCKED_ID_ATTR_RE = re.compile(r'\bid\s*=\s*(["\'])(locked-data-[^"\']+)\1')


def _scan_xml_tag_end(xml_str: str, start: int) -> int:
    """Find the closing '>' index of an XML tag starting at `start`, respecting quotes."""
    n = len(xml_str)
    quote: str | None = None
    i = start + 1
    while i < n:
        ch = xml_str[i]
        if quote is not None:
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == ">":
                return i
        i += 1
    return -1


def _extract_locked_groups_verbatim(xml_fragment: str, store: dict[str, str]) -> str:
    """Extract every `<g id="locked-data-...">...</g>` subtree verbatim as raw XML.

    Replaces each matched subtree with a unique XML comment anchor in `store` so outer
    lxml parsing / indentation can NEVER mutate whitespace, `<tspan>` tails, or
    canonical SHA-256 fingerprints inside locked EasyPlot data panels.
    """
    if not xml_fragment or "locked-data-" not in xml_fragment:
        return xml_fragment

    out: list[str] = []
    n = len(xml_fragment)
    pos = 0

    while pos < n:
        lt = xml_fragment.find("<", pos)
        if lt == -1:
            out.append(xml_fragment[pos:])
            break
        out.append(xml_fragment[pos:lt])

        # Skip XML comments, CDATA, processing instructions
        if xml_fragment.startswith("<!--", lt):
            end = xml_fragment.find("-->", lt + 4)
            if end == -1:
                out.append(xml_fragment[lt:])
                break
            out.append(xml_fragment[lt : end + 3])
            pos = end + 3
            continue
        if xml_fragment.startswith("<![CDATA[", lt):
            end = xml_fragment.find("]]>", lt + 9)
            if end == -1:
                out.append(xml_fragment[lt:])
                break
            out.append(xml_fragment[lt : end + 3])
            pos = end + 3
            continue
        if xml_fragment.startswith("<?", lt):
            end = xml_fragment.find("?>", lt + 2)
            if end == -1:
                out.append(xml_fragment[lt:])
                break
            out.append(xml_fragment[lt : end + 2])
            pos = end + 2
            continue

        gt = _scan_xml_tag_end(xml_fragment, lt)
        if gt == -1:
            out.append(xml_fragment[lt:])
            break
        tag_str = xml_fragment[lt : gt + 1]

        # Check for opening <g ... id="locked-data-..." ...> (including namespace-prefixed svg:g)
        m_open = re.match(r"^<(?:[A-Za-z_][\w.-]*:)?g(?:\s|>|/>)", tag_str)
        if m_open and _LOCKED_ID_ATTR_RE.search(tag_str):
            if tag_str.endswith("/>"):
                raw_block = tag_str
                end_pos = gt + 1
            else:
                # Scan forward tracking balanced nested <g> ... </g>
                depth = 1
                cur = gt + 1
                end_pos = -1
                while cur < n and depth > 0:
                    nlt = xml_fragment.find("<", cur)
                    if nlt == -1:
                        break
                    if xml_fragment.startswith("<!--", nlt):
                        ce = xml_fragment.find("-->", nlt + 4)
                        if ce == -1:
                            break
                        cur = ce + 3
                        continue
                    if xml_fragment.startswith("<![CDATA[", nlt):
                        ce = xml_fragment.find("]]>", nlt + 9)
                        if ce == -1:
                            break
                        cur = ce + 3
                        continue
                    ngt = _scan_xml_tag_end(xml_fragment, nlt)
                    if ngt == -1:
                        break
                    sub_tag = xml_fragment[nlt : ngt + 1]
                    if re.match(r"^</(?:[A-Za-z_][\w.-]*:)?g\s*>$", sub_tag):
                        depth -= 1
                        if depth == 0:
                            end_pos = ngt + 1
                            break
                    elif re.match(r"^<(?:[A-Za-z_][\w.-]*:)?g(?:\s|>)", sub_tag) and not sub_tag.endswith("/>"):
                        depth += 1
                    cur = ngt + 1
                if end_pos == -1:
                    # Unclosed tag: fall back to leaving it for XML parser error reporting
                    out.append(tag_str)
                    pos = gt + 1
                    continue
                raw_block = xml_fragment[lt:end_pos]

            placeholder = f"<!--__LOCKED_DATA_VERBATIM_{len(store)}__-->"
            store[placeholder] = raw_block
            out.append(placeholder)
            pos = end_pos
            continue

        out.append(tag_str)
        pos = gt + 1

    return "".join(out)


def _indent_svg_preserving_text(elem: etree._Element, space: str = "  ", level: int = 0) -> None:
    """Pretty-indent structural SVG elements while keeping `<text>`/`<tspan>` subtrees 100% compact.

    Never injects newlines or spaces inside `<text>`, `<tspan>`, `<textPath>`, or `<style>`
    elements, preventing browser-rendered phantom spaces in inline chemical formulas such as
    ``<text>CO<tspan baseline-shift="sub">2</tspan></text>``.
    """
    tag = _local_tag(elem.tag)
    if tag in {"text", "tspan", "textPath", "style", "title", "desc"}:
        return
    children = list(elem)
    if not children:
        return

    indent_child = "\n" + space * (level + 1)
    indent_self = "\n" + space * level
    if not elem.text or not elem.text.strip():
        elem.text = indent_child
    for idx, child in enumerate(children):
        if isinstance(child.tag, str):
            _indent_svg_preserving_text(child, space=space, level=level + 1)
        is_last = idx == len(children) - 1
        if not child.tail or not child.tail.strip():
            child.tail = indent_self if is_last else indent_child


def _parse_svg_fragment(fragment_xml: str, layer_name: str) -> list[etree._Element]:
    text = (fragment_xml or "").strip()
    if not text:
        return []
    wrapper = (
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}">'
        f"{text}"
        f"</svg>"
    )
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        remove_blank_text=False,
        remove_comments=False,
    )
    try:
        parsed = etree.fromstring(wrapper.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError(f"Invalid XML fragment for {layer_name}: {exc}") from exc
    return list(parsed)


def _infer_engine_mode(root: etree._Element, metadata: dict[str, Any] | None) -> str:
    if metadata and isinstance(metadata.get("engine_mode"), str) and metadata["engine_mode"].strip():
        return metadata["engine_mode"].strip()
    modes: set[str] = set()
    has_source_fig = False
    for node in root.iter():
        if _local_tag(node.tag) == "image":
            m = (node.get("data-art-mode") or "").strip().lower()
            if m:
                modes.add(m)
            if (node.get("data-source-fig") or "").strip():
                has_source_fig = True
    if "h1-scene" in modes and "h2-sprite" in modes:
        return "hybrid-h1-h2"
    if "h1-scene" in modes:
        return "h1-scene"
    if "h2-sprite" in modes:
        return "h2-sprite"
    if has_source_fig:
        return "authentic-raster-vector"
    return "vector-only"


def validate_hybrid_svg(svg_source: str | Path) -> dict[str, Any]:
    """Validate an assembled hybrid SVG for XML integrity, 6 semantic layers, provenance & hygiene."""
    if isinstance(svg_source, Path) or (
        isinstance(svg_source, str) and not svg_source.lstrip().startswith("<") and Path(svg_source).is_file()
    ):
        raw_text = Path(svg_source).read_text(encoding="utf-8-sig")
    else:
        raw_text = str(svg_source)

    errors: list[str] = []
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    try:
        root = etree.fromstring(raw_text.encode("utf-8"), parser=parser)
    except etree.XMLSyntaxError as exc:
        return {"valid": False, "errors": [f"lxml XML parse error: {exc}"]}

    # Also verify stdlib xml.etree.ElementTree compatibility
    try:
        ET.fromstring(raw_text)
    except ET.ParseError as exc:
        errors.append(f"stdlib ElementTree parse error: {exc}")

    if root.tag != f"{{{SVG_NS}}}svg":
        errors.append(f"Root tag must be <svg> in namespace '{SVG_NS}', got '{root.tag}'.")

    # Verify mandatory 6 semantic layers in exact z-order as direct children of <svg>
    direct_layer_ids = [
        child.get("id")
        for child in root
        if _local_tag(child.tag) == "g" and child.get("id") in SEMANTIC_LAYERS
    ]
    if tuple(direct_layer_ids) != SEMANTIC_LAYERS:
        errors.append(
            f"Semantic layer order mismatch: expected {list(SEMANTIC_LAYERS)}, got {direct_layer_ids}."
        )

    # Check metadata version tag
    meta_nodes = [n for n in root if _local_tag(n.tag) == "metadata"]
    version_found = None
    engine_mode_found = None
    for mn in meta_nodes:
        for sub in mn.iter():
            if sub.get("version"):
                version_found = sub.get("version")
            if sub.get("engine-mode"):
                engine_mode_found = sub.get("engine-mode")
    if version_found != HYBRID_VERSION:
        errors.append(
            f"Missing or mismatched <metadata> version: expected {HYBRID_VERSION!r}, got {version_found!r}."
        )

    # Walk full DOM for duplicate IDs, unresolved local refs, forbidden elements, <image> provenance
    ids: set[str] = set()
    dup_ids: list[str] = []
    local_refs: set[str] = set()
    images_checked: list[dict[str, Any]] = []

    for node in root.iter():
        tag = _local_tag(node.tag)
        if tag in FORBIDDEN_SVG_TAGS:
            errors.append(f"Forbidden SVG element found: <{tag}>")

        ident = (node.get("id") or "").strip()
        if ident:
            if ident in ids:
                dup_ids.append(ident)
            ids.add(ident)

        for k, v in node.attrib.items():
            loc = _local_attr(k)
            if loc.lower().startswith("on"):
                errors.append(f"Forbidden event handler attribute: <{tag} {loc}>")
            if loc == "href":
                vs = v.strip()
                if tag == "image":
                    if not DATA_IMAGE_RE.match(vs):
                        errors.append(f"<image> href is not a valid base64 png/jpeg data URI.")
                elif not vs.startswith("#"):
                    errors.append(f"External href not allowed: <{tag} {loc}={vs[:60]!r}>")
                else:
                    local_refs.add(vs[1:])
            for m in URL_REF_RE.finditer(v):
                tgt = m.group(2).strip()
                if not tgt.startswith("#"):
                    errors.append(f"External url() reference not allowed: <{tag} {loc}=url({tgt[:60]})>")
                else:
                    local_refs.add(tgt[1:])

        if tag == "image":
            art_m = (node.get("data-art-mode") or "").strip()
            src_f = (node.get("data-source-fig") or "").strip()
            if not art_m and not src_f:
                errors.append(
                    f"<image id={ident or '<anon>'!r}> missing mandatory provenance "
                    f"(data-art-mode or data-source-fig)."
                )
            elif art_m and art_m not in VALID_ART_MODES:
                errors.append(f"<image> invalid data-art-mode={art_m!r}.")
            images_checked.append(
                {
                    "id": ident or None,
                    "data_art_mode": art_m or None,
                    "data_source_fig": src_f or None,
                }
            )

    if dup_ids:
        errors.append(f"Duplicate SVG IDs: {sorted(set(dup_ids))}")
    unresolved = sorted(r for r in local_refs if r and r not in ids)
    if unresolved:
        errors.append(f"Unresolved local #ref(s): {unresolved}")

    return {
        "valid": len(errors) == 0,
        "version": version_found,
        "engine_mode": engine_mode_found,
        "semantic_layers": direct_layer_ids,
        "unique_id_count": len(ids),
        "image_count": len(images_checked),
        "images": images_checked,
        "errors": errors,
    }


def compose_hybrid_svg(
    viewbox_w: float,
    viewbox_h: float,
    defs_xml: str = "",
    backdrop_xml: str = "",
    base_art_xml: str = "",
    structure_xml: str = "",
    locked_data_xml: str = "",
    arrows_xml: str = "",
    typography_xml: str = "",
    metadata: dict[str, Any] | None = None,
    foreground_sprites_svg: str = "",
    pretty_print: bool = True,
) -> str:
    """Assemble a standalone UTF-8 hybrid SVG with 6 mandatory semantic layers in z-order.

    Layer order (bottom -> top):
      1. ``layer-backdrop``
      2. ``layer-base-art``
      3. ``layer-structure``
      [optional] ``layer-foreground-sprites`` (emitted when ``foreground_sprites_svg`` is non-empty)
      4. ``layer-locked-data``
      5. ``layer-arrows``
      6. ``layer-typography``

    Safe XML serialization guarantees:
      - Any ``<g id="locked-data-...">`` subtree is extracted verbatim BEFORE outer XML
        formatting and re-spliced verbatim AFTER serialization so EasyPlot Gate E SHA-256
        fingerprints pass with zero manual post-splicing.
      - ``<text>`` and ``<tspan>`` elements are never indented internally (zero injected
        newlines/spaces between inline ``<tspan>`` elements).

    Records engine mode and version ``v3.0-hybrid-geo`` in ``<metadata>``, and
    validates XML integrity, layer order, unique IDs, and image provenance before returning.
    """
    vb_w = _finite_number(viewbox_w, "viewbox_w", positive=True)
    vb_h = _finite_number(viewbox_h, "viewbox_h", positive=True)

    # Extract any <g id="locked-data-..."> raw XML verbatim before lxml parsing/formatting
    locked_verbatim_store: dict[str, str] = {}
    safe_defs_xml = _extract_locked_groups_verbatim(defs_xml, locked_verbatim_store)
    safe_backdrop_xml = _extract_locked_groups_verbatim(backdrop_xml, locked_verbatim_store)
    safe_base_art_xml = _extract_locked_groups_verbatim(base_art_xml, locked_verbatim_store)
    safe_structure_xml = _extract_locked_groups_verbatim(structure_xml, locked_verbatim_store)
    safe_fg_sprites_xml = _extract_locked_groups_verbatim(foreground_sprites_svg, locked_verbatim_store)
    safe_locked_data_xml = _extract_locked_groups_verbatim(locked_data_xml, locked_verbatim_store)
    safe_arrows_xml = _extract_locked_groups_verbatim(arrows_xml, locked_verbatim_store)
    safe_typography_xml = _extract_locked_groups_verbatim(typography_xml, locked_verbatim_store)

    nsmap = {None: SVG_NS, "xlink": XLINK_NS}
    root = etree.Element(
        f"{{{SVG_NS}}}svg",
        attrib={
            "width": _fmt_num(vb_w),
            "height": _fmt_num(vb_h),
            "viewBox": f"0 0 {_fmt_num(vb_w)} {_fmt_num(vb_h)}",
            "version": "1.1",
        },
        nsmap=nsmap,
    )

    meta_dict = dict(metadata) if isinstance(metadata, dict) else {}
    title_str = str(meta_dict.get("title") or "").strip()
    if title_str:
        title_el = etree.SubElement(root, f"{{{SVG_NS}}}title")
        title_el.text = title_str

    # Reserve <metadata> slot (filled right after layers so engine_mode can be inferred)
    meta_el = etree.SubElement(
        root, f"{{{SVG_NS}}}metadata", {"id": "hybrid-composer-metadata"}
    )

    # <defs>
    defs_nodes = _parse_svg_fragment(safe_defs_xml, "defs_xml")
    if defs_nodes:
        defs_el = etree.SubElement(root, f"{{{SVG_NS}}}defs")
        for node in defs_nodes:
            if isinstance(node.tag, str) and _local_tag(node.tag) == "defs":
                for child in list(node):
                    defs_el.append(child)
            else:
                defs_el.append(node)

    # Mandatory 6 named semantic groups in exact z-order (+ optional foreground sprites layer)
    layer_payloads: list[tuple[str, str]] = [
        ("layer-backdrop", safe_backdrop_xml),
        ("layer-base-art", safe_base_art_xml),
        ("layer-structure", safe_structure_xml),
    ]
    has_fg_sprites = bool((safe_fg_sprites_xml or "").strip())
    if has_fg_sprites:
        layer_payloads.append(("layer-foreground-sprites", safe_fg_sprites_xml))
    layer_payloads.extend(
        [
            ("layer-locked-data", safe_locked_data_xml),
            ("layer-arrows", safe_arrows_xml),
            ("layer-typography", safe_typography_xml),
        ]
    )

    for layer_id, frag in layer_payloads:
        grp = etree.SubElement(root, f"{{{SVG_NS}}}g", {"id": layer_id})
        nodes = _parse_svg_fragment(frag, layer_id)
        for node in nodes:
            # If caller pre-wrapped content in <g id="layer-...">, unwrap to avoid duplicate IDs
            if isinstance(node.tag, str) and _local_tag(node.tag) == "g" and node.get("id") == layer_id:
                for k, v in node.attrib.items():
                    if k != "id" and k not in grp.attrib:
                        grp.set(k, v)
                for child in list(node):
                    grp.append(child)
            else:
                grp.append(node)

    # Populate <metadata> with engine mode, version v3.0-hybrid-geo, and custom fields
    engine_mode = _infer_engine_mode(root, meta_dict)
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hm_attrs = {
        "version": HYBRID_VERSION,
        "engine-mode": engine_mode,
        "composer": COMPOSER_NAME,
        "created-utc": created_utc,
        "viewbox": f"0 0 {_fmt_num(vb_w)} {_fmt_num(vb_h)}",
    }
    if meta_dict.get("pool"):
        hm_attrs["pool"] = str(meta_dict["pool"])
    if meta_dict.get("case_id"):
        hm_attrs["case-id"] = str(meta_dict["case_id"])

    hm_el = etree.SubElement(
        meta_el,
        f"{{{HYBRID_META_NS}}}hybrid-meta",
        attrib=hm_attrs,
        nsmap={None: HYBRID_META_NS},
    )
    emitted_layers = [lid for lid, _ in layer_payloads]
    meta_record = {
        "version": HYBRID_VERSION,
        "engine_mode": engine_mode,
        "composer": COMPOSER_NAME,
        "created_utc": created_utc,
        "viewbox": [0, 0, vb_w, vb_h],
        "layers": emitted_layers,
        "has_foreground_sprites": has_fg_sprites,
        "user_metadata": meta_dict,
    }
    json_el = etree.SubElement(hm_el, f"{{{HYBRID_META_NS}}}manifest")
    json_el.text = json.dumps(meta_record, ensure_ascii=False)

    if pretty_print:
        _indent_svg_preserving_text(root, space="  ")

    # Serialize with pretty_print=False so lxml NEVER mutates <text>/<tspan> whitespace
    svg_bytes = etree.tostring(
        root,
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=False,
    )
    svg_str = svg_bytes.decode("utf-8")

    # Re-splice verbatim <g id="locked-data-..."> raw XML bytes untouched
    for placeholder, raw_block in locked_verbatim_store.items():
        if placeholder not in svg_str:
            raise RuntimeError(f"Internal error: locked-data placeholder {placeholder} lost during serialization.")
        svg_str = svg_str.replace(placeholder, raw_block, 1)

    if pretty_print and not svg_str.endswith("\n"):
        svg_str += "\n"

    # Enforce post-composition structural validation on the final re-spliced SVG
    val = validate_hybrid_svg(svg_str)
    if not val["valid"]:
        raise ValueError(f"Composed hybrid SVG failed validation: {val['errors']}")

    return svg_str


# ---------------------------------------------------------------------------
# 6. Synthetic Generators & Comprehensive Self-Test (--selftest)
# ---------------------------------------------------------------------------
def _make_synthetic_white_bg_sprite(out_path: Path) -> dict[str, Any]:
    """Create a synthetic white-BG scientific fish sprite with enclosed interior white highlights."""
    w, h = 520, 340
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Dorsal & ventral fins (vivid teal/coral)
    draw.polygon([(205, 118), (265, 62), (318, 112)], fill=(45, 140, 110), outline=(25, 78, 66), width=3)
    draw.polygon([(230, 224), (275, 266), (312, 224)], fill=(224, 90, 58), outline=(140, 48, 28), width=3)
    # Caudal tail fin
    draw.polygon([(365, 170), (448, 102), (432, 170), (448, 238)], fill=(29, 111, 165), outline=(18, 68, 102), width=3)

    # Main streamlined body (cobalt-blue dorsal back)
    draw.ellipse([92, 106, 386, 236], fill=(42, 134, 188), outline=(22, 66, 98), width=4)

    # Interior PURE-WHITE belly highlight (MUST be preserved opaque by border-seeded matting!)
    belly_box = [138, 170, 336, 222]
    draw.ellipse(belly_box, fill=(255, 255, 255), outline=(92, 154, 194), width=2)

    # Interior warm coral lateral stripe
    draw.line([(132, 166), (348, 166)], fill=(232, 139, 40), width=7)

    # Gill curve
    draw.arc([145, 122, 195, 214], start=300, end=60, fill=(22, 66, 98), width=4)

    # Eye with interior PURE-WHITE sclera + pupil + PURE-WHITE specular glint
    draw.ellipse([116, 138, 146, 168], fill=(255, 255, 255), outline=(22, 66, 98), width=3)
    draw.ellipse([123, 145, 139, 161], fill=(20, 32, 48))
    draw.ellipse([125, 147, 131, 153], fill=(255, 255, 255))

    # Light anti-aliasing via subtle 2x supersample downscale simulation (slight blur on outer edge)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    # Return sample probe point inside the white belly (orig pixel coords)
    return {"size": [w, h], "interior_white_probe_xy": [235, 196]}


def _make_synthetic_base_scene(out_path: Path, dark_violation: bool = False) -> None:
    """Create a synthetic Curated105 light-vivid text-free watershed/geology scene (1600x1000)."""
    w, h = 1600, 1000
    arr = np.zeros((h, w, 3), dtype=np.uint8)

    if dark_violation:
        # Deliberately dark-mode slab background (>45% V < 0.35) to test luminance rejection
        arr[:, :] = (28, 36, 48)
        arr[620:, :] = (34, 42, 54)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([80, 100, 1520, 520], fill=(20, 32, 52), outline=(65, 110, 160), width=3)
        draw.ellipse([300, 180, 620, 440], fill=(45, 150, 210))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG")
        return

    # Bright daytime sky vertical gradient (top: soft sky blue #DCEEFB -> horizon: #F7FBFE)
    y_norm = np.linspace(0.0, 1.0, 480)[:, None]
    sky_r = (220 + (248 - 220) * y_norm).astype(np.uint8)
    sky_g = (238 + (252 - 238) * y_norm).astype(np.uint8)
    sky_b = (252 + (255 - 252) * y_norm).astype(np.uint8)
    arr[:480, :, 0] = sky_r
    arr[:480, :, 1] = sky_g
    arr[:480, :, 2] = sky_b
    arr[480:, :] = (242, 236, 224)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Soft sunlit clouds (pure bright tones, no sharp glyph clusters)
    for cx, cy, rx, ry in [(260, 125, 95, 34), (320, 118, 70, 30), (1180, 130, 115, 36), (1260, 122, 80, 32)]:
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(255, 255, 255))

    # Distant mountain range (mid-light slate-blue, V >= 0.65)
    draw.polygon(
        [(0, 470), (220, 255), (430, 395), (670, 230), (960, 430), (1250, 340), (1600, 460), (1600, 520), (0, 520)],
        fill=(146, 178, 206),
    )
    # Snow caps
    draw.polygon([(220, 255), (175, 302), (212, 294), (242, 310), (268, 298)], fill=(252, 254, 255))
    draw.polygon([(670, 230), (618, 286), (656, 276), (694, 292), (728, 280)], fill=(252, 254, 255))

    # Vegetated rolling watershed hillslopes (vivid sage-green, V >= 0.55)
    draw.polygon(
        [(0, 445), (360, 410), (740, 485), (1150, 465), (1600, 520), (1600, 620), (0, 620)],
        fill=(116, 178, 132),
    )

    # Meandering cobalt-blue river + coastal estuary (vivid light-mid blue)
    draw.polygon(
        [(520, 455), (640, 520), (880, 560), (1180, 535), (1600, 545), (1600, 675), (980, 675), (720, 625), (495, 470)],
        fill=(56, 148, 206),
    )

    # Geological cross-section cutaway strata (all mid-light V >= 0.45 per Curated105!)
    # Top organic topsoil band
    draw.rectangle([0, 620, 980, 675], fill=(168, 142, 108))
    # Sandstone aquifer layer (warm ochre)
    draw.rectangle([0, 675, 1600, 815], fill=(224, 198, 148))
    # Shale confining layer (mid-light slate-teal, V ~ 0.62)
    draw.rectangle([0, 815, 1600, 910], fill=(142, 162, 174))
    # Fractured bedrock base (mid warm gray, V ~ 0.54)
    draw.rectangle([0, 910, 1600, 1000], fill=(138, 132, 126))

    # Crisp stratigraphic interface lines
    for y_line in (675, 815, 910):
        draw.line([(0, y_line), (1600, y_line)], fill=(96, 104, 112), width=2)

    # Subtle large conifer silhouettes on left hillside (organic triangles, NOT glyph clusters)
    for tx, ty, sc in [(160, 455, 1.0), (225, 442, 1.15), (295, 452, 0.95)]:
        th = int(72 * sc)
        tw = int(28 * sc)
        draw.polygon([(tx, ty - th), (tx - tw, ty), (tx + tw, ty)], fill=(62, 128, 92))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def _make_text_polluted_copy(clean_path: Path, polluted_path: Path) -> None:
    """Stamp accidental dark-on-light and light-on-dark leaked labels onto a copy of clean base."""
    with Image.open(clean_path) as im:
        img = im.convert("RGB")
    draw = ImageDraw.Draw(img)
    font_big = _load_arial_font(34, bold=True)
    font_med = _load_arial_font(26, bold=False)

    # Leaked dark text on bright sky & sandstone
    draw.text((420, 92), "Alpine Watershed 2026", fill=(24, 34, 48), font=font_big)
    draw.text((210, 725), "Sandstone Aquifer", fill=(32, 26, 20), font=font_med)
    # Leaked white text on cobalt estuary water
    draw.text((1120, 585), "Coastal Estuary", fill=(252, 254, 255), font=font_med)

    polluted_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(polluted_path, format="PNG")


def run_selftest(out_dir: Path | None = None, report_path: Path | None = None) -> dict[str, Any]:
    """Run end-to-end self-test verifying U01/U02/U05 matting, auditing, grid overlay, and composition."""
    if out_dir is not None:
        work_dir = Path(out_dir)
    else:
        work_dir = Path(tempfile.gettempdir()) / "scansci_selftest_hybrid"
    rep_path = Path(report_path) if report_path else (work_dir / "selftest_hybrid_composer.json")

    work_dir.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    sprite_in = work_dir / "synthetic_sprite_white_bg.png"
    sprite_out = work_dir / "matted_sprite_rgba.png"
    sprite_holes_in = work_dir / "synthetic_sprite_with_holes.png"
    sprite_holes_out = work_dir / "matted_sprite_holes_rgba.png"
    snap_in = work_dir / "synthetic_offwhite_margin.png"
    snap_out = work_dir / "synthetic_snapped_white.png"
    base_clean = work_dir / "synthetic_base_clean.png"
    base_polluted = work_dir / "synthetic_base_text_polluted.png"
    base_dark = work_dir / "synthetic_base_dark_fail.png"
    text_probe_png = work_dir / "synthetic_text_recall_probe.png"
    organic_tex_png = work_dir / "synthetic_organic_texture_probe.png"
    grid_out = work_dir / "base_grid_overlay.png"
    svg_out = work_dir / "hybrid_composed.svg"
    svg_u01_out = work_dir / "hybrid_u01_easyplot.svg"

    checks: dict[str, bool] = {}
    errors: list[str] = []

    # Step 1: Synthesize test imagery
    sprite_meta = _make_synthetic_white_bg_sprite(sprite_in)
    _make_synthetic_base_scene(base_clean, dark_violation=False)
    _make_text_polluted_copy(base_clean, base_polluted)
    _make_synthetic_base_scene(base_dark, dark_violation=True)

    # Synthetic sprite with enclosed neutral-white leg/branch loops (for U02 hole punching)
    hole_im = Image.new("RGB", (400, 320), (255, 255, 255))
    hdr = ImageDraw.Draw(hole_im)
    hdr.ellipse([70, 60, 330, 260], fill=(74, 138, 102), outline=(42, 82, 62), width=14)
    # Two interior closed white pockets (~1100 px and ~750 px, well within [16, 8% of fg])
    hdr.ellipse([120, 115, 162, 150], fill=(254, 254, 254))
    hdr.ellipse([235, 160, 270, 190], fill=(252, 253, 253))
    # Tiny 4px glossy specular dot (must NOT be punched!)
    hdr.rectangle([200, 110, 202, 111], fill=(255, 255, 255))
    hole_im.save(sprite_holes_in, format="PNG")

    # Synthetic off-white #FDFDFD exterior margin + enclosed interior ice-wedge #FBFBFB
    snap_im = Image.new("RGB", (260, 200), (253, 253, 253))
    sdr = ImageDraw.Draw(snap_im)
    sdr.rectangle([40, 40, 220, 160], fill=(78, 136, 178), outline=(44, 82, 114), width=4)
    sdr.polygon([(100, 70), (160, 70), (130, 140)], fill=(250, 251, 252))
    snap_im.save(snap_in, format="PNG")

    # Step 2: Test extract_clean_sprite (Mode H2 matting + U02 white-hole removal & snap_exterior_white)
    matte_stats = extract_clean_sprite(sprite_in, sprite_out, bg_tol=24, feather_px=1.2, pad_px=4)
    with Image.open(sprite_out) as sp_im:
        sp_arr = np.asarray(sp_im)
    corner_alpha_max = int(
        max(sp_arr[0, 0, 3], sp_arr[0, -1, 3], sp_arr[-1, 0, 3], sp_arr[-1, -1, 3])
    )
    bx0, by0, _, _ = matte_stats["crop_bbox"]
    px_probe = sprite_meta["interior_white_probe_xy"][0] - bx0 + 4
    py_probe = sprite_meta["interior_white_probe_xy"][1] - by0 + 4
    probe_rgba = [int(v) for v in sp_arr[py_probe, px_probe]]

    checks["matte_cropped_smaller"] = (
        matte_stats["cropped_size"][0] < matte_stats["orig_size"][0]
        and matte_stats["cropped_size"][1] < matte_stats["orig_size"][1]
    )
    checks["matte_corners_transparent"] = corner_alpha_max == 0
    checks["matte_interior_white_preserved"] = (
        probe_rgba[3] >= 250 and min(probe_rgba[:3]) >= 245 and matte_stats["interior_white_preserved_px"] > 500
    )
    checks["matte_opaque_frac_sane"] = 0.20 <= matte_stats["opaque_frac"] <= 0.90

    # U02 white-hole punching verification on synthetic loop sprite
    holes_stats = extract_clean_sprite(sprite_holes_in, sprite_holes_out)
    with Image.open(sprite_holes_out) as h_im:
        h_arr = np.asarray(h_im)
    hbx0, hby0, _, _ = holes_stats["crop_bbox"]
    hole1_alpha = int(h_arr[132 - hby0 + 4, 141 - hbx0 + 4, 3])
    hole2_alpha = int(h_arr[175 - hby0 + 4, 252 - hbx0 + 4, 3])
    spec_alpha = int(h_arr[111 - hby0 + 4, 201 - hbx0 + 4, 3])
    checks["u02_white_holes_punched"] = bool(
        holes_stats["holes_punched_count"] == 2
        and holes_stats["holes_punched_px"] >= 1500
        and hole1_alpha == 0
        and hole2_alpha == 0
        and spec_alpha >= 250
    )

    # U02 snap_exterior_white verification
    snap_stats = snap_exterior_white(snap_in, snap_out, threshold=244, max_chroma=12)
    with Image.open(snap_out) as sn_im:
        sn_arr = np.asarray(sn_im)
    checks["u02_snap_exterior_white_exact"] = bool(
        snap_stats["snapped_px"] > 10000
        and tuple(int(c) for c in sn_arr[0, 0]) == (255, 255, 255)
        and tuple(int(c) for c in sn_arr[100, 130]) == (250, 251, 252)
    )

    # Step 3: Test audit_textfree_base (U05 clean PASS, text-polluted FAIL, real text recall, organic rejection, dark FAIL)
    audit_clean_b = audit_textfree_base(base_clean, pool="B", art_mode="h1-scene")
    audit_clean_c = audit_textfree_base(base_clean, pool="C", art_mode="h1-scene")
    audit_polluted_b = audit_textfree_base(base_polluted, pool="B", art_mode="h1-scene")
    audit_dark_a = audit_textfree_base(base_dark, pool="A")
    audit_dark_b = audit_textfree_base(base_dark, pool="B")
    audit_dark_c = audit_textfree_base(base_dark, pool="C")

    # U05 explicit real rendered text recall probe ("CO2 flux 12.5", "Stage 1") under BOTH h1-scene & h2-sprite
    tp_im = Image.new("RGB", (760, 320), (255, 255, 255))
    tdr = ImageDraw.Draw(tp_im)
    tdr.text((60, 70), "CO2 flux 12.5", fill=(28, 36, 48), font=_load_arial_font(24, bold=True))
    tdr.text((60, 175), "Stage 1", fill=(45, 58, 72), font=_load_arial_font(20, bold=False))
    tp_im.save(text_probe_png, format="PNG")
    audit_text_h1 = audit_textfree_base(text_probe_png, pool="B", art_mode="h1-scene")
    audit_text_h2 = audit_textfree_base(text_probe_png, pool="B", art_mode="h2-sprite")

    # U05 organic cellular/speckled sprite plate (hollow circular cell rings + mottled speckles -> 0 FP in h2-sprite)
    rng = np.random.default_rng(7)
    org_arr = np.full((420, 520, 3), 255, dtype=np.uint8)
    org_im = Image.fromarray(org_arr, mode="RGB")
    odr = ImageDraw.Draw(org_im)
    odr.ellipse([60, 60, 460, 360], fill=(122, 162, 118), outline=(72, 104, 68), width=4)
    for row_y in (140, 210, 280):
        for col_x in range(130, 390, 38):
            jy = int(rng.integers(-6, 7))
            odr.ellipse([col_x - 11, row_y + jy - 11, col_x + 11, row_y + jy + 11], outline=(58, 86, 56), width=2)
    org_im.save(organic_tex_png, format="PNG")
    audit_org_h2 = audit_textfree_base(organic_tex_png, pool="B", art_mode="h2-sprite")

    checks["audit_clean_poolB_pass"] = bool(audit_clean_b["pass"] and len(audit_clean_b["suspected_text_regions"]) == 0)
    checks["audit_clean_poolC_pass"] = bool(audit_clean_c["pass"] and len(audit_clean_c["suspected_text_regions"]) == 0)
    checks["audit_polluted_detects_text_and_fails"] = bool(
        (not audit_polluted_b["pass"])
        and audit_polluted_b["luminance"]["luminance_pass"]
        and (not audit_polluted_b["text_detection"]["textfree_pass"])
        and len(audit_polluted_b["suspected_text_regions"]) >= 2
    )
    checks["u05_real_text_recall_both_modes"] = bool(
        (not audit_text_h1["pass"])
        and len(audit_text_h1["suspected_text_regions"]) >= 2
        and (not audit_text_h2["pass"])
        and len(audit_text_h2["suspected_text_regions"]) >= 2
    )
    checks["u05_organic_hollow_cells_zero_fp"] = bool(
        audit_org_h2["pass"] and len(audit_org_h2["suspected_text_regions"]) == 0
    )
    checks["audit_dark_fails_all_pools"] = bool(
        (not audit_dark_a["pass"])
        and (not audit_dark_a["luminance"]["luminance_pass"])
        and (not audit_dark_b["pass"])
        and (not audit_dark_c["pass"])
    )

    # Step 4: Test render_coord_grid_overlay
    grid_stats = render_coord_grid_overlay(base_clean, grid_out, viewbox_w=1600, viewbox_h=1000, step=100)
    checks["grid_overlay_created"] = grid_out.is_file() and grid_stats["output_size"][0] > 1600

    # Step 5: Test encode_image_data_uri, make_image_element & provenance guards
    uri_base = encode_image_data_uri(base_clean)
    checks["data_uri_valid"] = bool(DATA_IMAGE_RE.match(uri_base))

    img_el_h1 = make_image_element(
        base_clean, 40, 40, 1520, 920,
        art_mode="h1-scene", preserve_aspect="xMidYMid slice",
        clip_id="clip-scene-frame", elem_id="base-watershed-scene",
    )
    img_el_h2 = make_image_element(
        sprite_out, 1080, 540, 220, 130,
        art_mode="h2-sprite", preserve_aspect="xMidYMid meet",
        elem_id="sprite-salmon",
    )
    img_el_src = make_image_element(
        sprite_in, 1280, 80, 180, 120,
        source_fig="fig2_panel_a", preserve_aspect="xMidYMid meet",
        elem_id="inset-authentic-ref",
    )

    external_rejected = False
    try:
        make_image_element("https://example.com/illegal.png", 0, 0, 100, 100)
    except ValueError:
        external_rejected = True
    checks["external_url_rejected"] = external_rejected
    checks["image_h1_attr"] = 'data-art-mode="h1-scene"' in img_el_h1 and 'clip-path="url(#clip-scene-frame)"' in img_el_h1
    checks["image_h2_attr"] = 'data-art-mode="h2-sprite"' in img_el_h2
    checks["image_source_fig_attr"] = 'data-source-fig="fig2_panel_a"' in img_el_src and "data-art-mode=" not in img_el_src

    # Step 6: Test compose_hybrid_svg (including U01 inline <tspan> preservation & U02 foreground_sprites_svg)
    defs_xml = """
      <clipPath id="clip-scene-frame">
        <rect x="40" y="40" width="1520" height="920" rx="8"/>
      </clipPath>
      <marker id="arrow-cobalt" viewBox="0 0 10 10" refX="8" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1D6FA5"/>
      </marker>
    """
    backdrop_xml = '<rect id="canvas-white-bg" x="0" y="0" width="1600" height="1000" fill="#FFFFFF"/>'
    base_art_xml = img_el_h1
    structure_xml = """
      <rect id="scene-border" x="40" y="40" width="1520" height="920" rx="8"
            fill="none" stroke="#334155" stroke-width="2"/>
      <line id="depth-axis" x1="72" y1="620" x2="72" y2="940" stroke="#1E293B" stroke-width="2.5"/>
    """
    locked_data_xml = """
      <g id="locked-data-selftest-slice" transform="translate(1240, 740)">
        <rect x="0" y="0" width="280" height="160" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1" stroke-width="1.5"/>
        <rect x="30" y="70" width="44" height="62" fill="#1D6FA5"/>
        <rect x="108" y="44" width="44" height="88" fill="#E05A3A"/>
        <rect x="186" y="88" width="44" height="44" fill="#2D8C6E"/>
      </g>
    """
    arrows_xml = """
      <path id="runoff-arrow" d="M 380 430 C 480 465, 570 515, 760 560"
            fill="none" stroke="#1D6FA5" stroke-width="4" marker-end="url(#arrow-cobalt)"/>
    """
    typography_xml = """
      <g font-family="Arial, sans-serif" fill="#0F172A">
        <text id="lbl-title" x="72" y="92" font-size="28" font-weight="bold">Watershed-Aquifer Hybrid Architecture</text>
        <text id="lbl-co2" x="515" y="455" font-size="18" font-weight="bold" fill="#1D6FA5">CO<tspan baseline-shift="sub">2</tspan></text>
        <text id="lbl-ch4" x="615" y="455" font-size="18" font-weight="bold" fill="#1F8A70"><tspan>CH</tspan><tspan baseline-shift="sub">4</tspan></text>
      </g>
    """

    composed_svg = compose_hybrid_svg(
        viewbox_w=1600,
        viewbox_h=1000,
        defs_xml=defs_xml,
        backdrop_xml=backdrop_xml,
        base_art_xml=base_art_xml,
        structure_xml=structure_xml,
        foreground_sprites_svg=img_el_h2,
        locked_data_xml=locked_data_xml,
        arrows_xml=arrows_xml,
        typography_xml=typography_xml,
        metadata={
            "title": "Hybrid Layer Composer Self-Test",
            "pool": "C",
            "case_id": "selftest_hybrid_geo",
        },
        pretty_print=True,
    )
    svg_out.write_text(composed_svg, encoding="utf-8")
    svg_val = validate_hybrid_svg(svg_out)

    # Verify foreground-sprites ordering between layer-structure and layer-arrows
    comp_root = etree.fromstring(composed_svg.encode("utf-8"))
    direct_g_ids = [c.get("id") for c in comp_root if isinstance(c.tag, str) and _local_tag(c.tag) == "g"]
    checks["u02_foreground_sprites_layer_order"] = bool(
        "layer-foreground-sprites" in direct_g_ids
        and direct_g_ids.index("layer-structure")
        < direct_g_ids.index("layer-foreground-sprites")
        < direct_g_ids.index("layer-arrows")
    )
    # Verify U01 compact <text>/<tspan> with ZERO injected newlines/spaces
    checks["u01_text_tspan_no_injected_ws"] = bool(
        '<text id="lbl-co2" x="515" y="455" font-size="18" font-weight="bold" fill="#1D6FA5">CO<tspan baseline-shift="sub">2</tspan></text>'
        in composed_svg
        and '<text id="lbl-ch4" x="615" y="455" font-size="18" font-weight="bold" fill="#1F8A70"><tspan>CH</tspan><tspan baseline-shift="sub">4</tspan></text>'
        in composed_svg
    )
    checks["svg_valid_xml_and_6_layers"] = bool(
        svg_val["valid"]
        and tuple(svg_val["semantic_layers"]) == SEMANTIC_LAYERS
        and svg_val["version"] == HYBRID_VERSION
        and svg_val["engine_mode"] == "hybrid-h1-h2"
        and svg_val["image_count"] == 2
    )

    # Step 7: U01 real EasyPlot export_svg_data_panel() -> compose_hybrid_svg(pretty_print=True) -> verify_locked_svg_integrity(strict=True)
    u01_easyplot_pass = False
    easyplot_scripts = Path(__file__).resolve().parents[2] / "easyplot" / "scripts"
    if (easyplot_scripts / "easyplot_composite_py.py").is_file():
        import importlib.util
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep_dir_str = str(easyplot_scripts)
        if ep_dir_str not in sys.path:
            sys.path.insert(0, ep_dir_str)
        ep_spec = importlib.util.spec_from_file_location(
            "easyplot_composite_py", str(easyplot_scripts / "easyplot_composite_py.py")
        )
        assert ep_spec is not None and ep_spec.loader is not None
        ep_mod = importlib.util.module_from_spec(ep_spec)
        ep_spec.loader.exec_module(ep_mod)

        fig, ax = plt.subplots(figsize=(3.2, 2.1))
        ax.bar(["Wet", "Dry", "Peak"], [12.4, 5.8, 18.2], color=["#2B4570", "#D9822B", "#1F8A70"])
        ax.set_ylabel("CO2 flux (g m-2 d-1)", fontfamily="Arial", fontsize=9)
        ax.tick_params(labelsize=8)
        st1_svg = work_dir / "stage1_easyplot.svg"
        st1_man = ep_mod.export_svg_data_panel(fig, st1_svg, panel_ids={"flux": ax})
        plt.close(fig)

        st1_raw = st1_svg.read_text(encoding="utf-8")
        # Extract verbatim <g id="locked-data-flux"> first, then extract ONLY outer <defs>
        store_tmp: dict[str, str] = {}
        st1_outside = _extract_locked_groups_verbatim(st1_raw, store_tmp)
        st1_defs = "\n".join(re.findall(r"<defs\b[^>]*>.*?</defs>", st1_outside, re.S))
        raw_locked_g = next(iter(store_tmp.values()))

        u01_svg = compose_hybrid_svg(
            viewbox_w=1600,
            viewbox_h=1000,
            defs_xml=st1_defs,
            backdrop_xml=backdrop_xml,
            locked_data_xml=f'<g transform="translate(960, 560) scale(1.8)">{raw_locked_g}</g>',
            typography_xml='<text id="lbl-u01" x="80" y="90" font-size="22">CO<tspan baseline-shift="sub">2</tspan></text>',
            metadata={"pool": "B", "case_id": "selftest_u01"},
            pretty_print=True,
        )
        svg_u01_out.write_text(u01_svg, encoding="utf-8")
        ver = ep_mod.verify_locked_svg_integrity(st1_man, svg_u01_out, strict=True)
        u01_easyplot_pass = bool(ver["passed"] and "locked-data-flux" in ver["verified_groups"])
    checks["u01_real_easyplot_gate_e_sha256"] = u01_easyplot_pass

    for k, ok in checks.items():
        if not ok:
            errors.append(f"Selftest assertion failed: {k}")

    overall_pass = len(errors) == 0
    report = {
        "version": HYBRID_VERSION,
        "composer": COMPOSER_NAME,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selftest_pass": overall_pass,
        "checks": checks,
        "errors": errors,
        "artifacts": {
            "work_dir": str(work_dir),
            "sprite_input": str(sprite_in),
            "sprite_matted": str(sprite_out),
            "sprite_holes_matted": str(sprite_holes_out),
            "snap_white_out": str(snap_out),
            "base_clean": str(base_clean),
            "base_polluted": str(base_polluted),
            "base_dark_fail": str(base_dark),
            "base_grid_overlay": str(grid_out),
            "composed_svg": str(svg_out),
            "composed_u01_svg": str(svg_u01_out),
            "report_json": str(rep_path),
        },
        "results": {
            "matte": {
                **matte_stats,
                "corner_alpha_max": corner_alpha_max,
                "interior_white_probe_rgba": probe_rgba,
            },
            "matte_holes": holes_stats,
            "snap_exterior_white": snap_stats,
            "audit_clean_poolB": audit_clean_b,
            "audit_clean_poolC": audit_clean_c,
            "audit_polluted_poolB": audit_polluted_b,
            "audit_text_probe_h1": audit_text_h1,
            "audit_text_probe_h2": audit_text_h2,
            "audit_organic_h2": audit_org_h2,
            "audit_dark_poolA": audit_dark_a,
            "audit_dark_poolB": audit_dark_b,
            "audit_dark_poolC": audit_dark_c,
            "grid_overlay": grid_stats,
            "svg_validation": svg_val,
        },
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------
def _read_optional_text(path_str: str | None) -> str:
    if not path_str:
        return ""
    return Path(path_str).read_text(encoding="utf-8-sig")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid_layer_composer.py",
        description="Hybrid Base-Art & Sprite Compositor (v3.0-hybrid-geo) for scansci-svg.",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run built-in end-to-end self-test and write JSON receipt.",
    )
    parser.add_argument(
        "--selftest-dir",
        type=Path,
        default=None,
        help="Optional override output directory for --selftest artifacts.",
    )
    parser.add_argument(
        "--selftest-report",
        type=Path,
        default=None,
        help="Optional override JSON report path for --selftest.",
    )

    sub = parser.add_subparsers(dest="command")

    # matte
    p_matte = sub.add_parser("matte", help="Mode H2 white-background matting -> transparent RGBA PNG.")
    p_matte.add_argument("input_png", type=Path)
    p_matte.add_argument("output_png", type=Path)
    p_matte.add_argument("--bg-tol", type=int, default=24)
    p_matte.add_argument("--feather-px", type=float, default=1.2)
    p_matte.add_argument("--pad-px", type=int, default=4)
    p_matte.add_argument("--no-remove-holes", action="store_true")
    p_matte.add_argument("--hole-min-v", type=int, default=238)
    p_matte.add_argument("--hole-max-chroma", type=int, default=14)
    p_matte.add_argument("--hole-min-area", type=int, default=16)
    p_matte.add_argument("--hole-max-area-frac", type=float, default=0.08)
    p_matte.add_argument("--inward-feather-px", type=float, default=0.8)

    # snap-white
    p_snap = sub.add_parser("snap-white", help="Snap exterior border-reachable near-white margins to exact #FFFFFF.")
    p_snap.add_argument("input_png", type=Path)
    p_snap.add_argument("output_png", type=Path)
    p_snap.add_argument("--threshold", type=int, default=244)
    p_snap.add_argument("--max-chroma", type=int, default=12)

    # audit
    p_audit = sub.add_parser("audit", help="Audit text-free base artwork for luminance ceiling & leaked text.")
    p_audit.add_argument("input_png", type=Path)
    p_audit.add_argument("--pool", type=str, default="B", help="Pool A, B, or C (default: B).")
    p_audit.add_argument(
        "--art-mode",
        type=str,
        default="h1-scene",
        choices=["h1-scene", "h2-sprite"],
        help="Artwork mode for MSER/CC calibration (default: h1-scene).",
    )
    p_audit.add_argument("--json-out", type=Path, default=None)

    # grid
    p_grid = sub.add_parser("grid", help="Render semi-transparent SVG viewBox coordinate grid overlay.")
    p_grid.add_argument("input_png", type=Path)
    p_grid.add_argument("output_png", type=Path)
    p_grid.add_argument("--viewbox-w", type=float, default=1600.0)
    p_grid.add_argument("--viewbox-h", type=float, default=1000.0)
    p_grid.add_argument("--step", type=int, default=100)

    # compose
    p_comp = sub.add_parser("compose", help="Assemble 6-layer standalone hybrid SVG.")
    p_comp.add_argument("--output", "-o", type=Path, required=True)
    p_comp.add_argument("--spec-json", type=Path, default=None, help="Optional JSON composition spec.")
    p_comp.add_argument("--viewbox-w", type=float, default=1600.0)
    p_comp.add_argument("--viewbox-h", type=float, default=1000.0)
    p_comp.add_argument("--defs-file", type=str, default=None)
    p_comp.add_argument("--backdrop-file", type=str, default=None)
    p_comp.add_argument("--base-art-file", type=str, default=None)
    p_comp.add_argument("--structure-file", type=str, default=None)
    p_comp.add_argument("--foreground-sprites-file", type=str, default=None)
    p_comp.add_argument("--locked-data-file", type=str, default=None)
    p_comp.add_argument("--arrows-file", type=str, default=None)
    p_comp.add_argument("--typography-file", type=str, default=None)
    p_comp.add_argument("--metadata-json", type=str, default=None, help="JSON string or path to metadata JSON.")
    p_comp.add_argument("--no-pretty-print", action="store_true")

    return parser


def _run_compose_cli(args: argparse.Namespace) -> dict[str, Any]:
    vb_w = args.viewbox_w
    vb_h = args.viewbox_h
    parts: dict[str, str] = {
        "defs_xml": _read_optional_text(args.defs_file),
        "backdrop_xml": _read_optional_text(args.backdrop_file),
        "base_art_xml": _read_optional_text(args.base_art_file),
        "structure_xml": _read_optional_text(args.structure_file),
        "foreground_sprites_svg": _read_optional_text(args.foreground_sprites_file),
        "locked_data_xml": _read_optional_text(args.locked_data_file),
        "arrows_xml": _read_optional_text(args.arrows_file),
        "typography_xml": _read_optional_text(args.typography_file),
    }
    metadata: dict[str, Any] = {}

    if args.spec_json is not None:
        spec = json.loads(args.spec_json.read_text(encoding="utf-8-sig"))
        base_dir = args.spec_json.parent
        vb_w = float(spec.get("viewbox_w", vb_w))
        vb_h = float(spec.get("viewbox_h", vb_h))
        if isinstance(spec.get("metadata"), dict):
            metadata.update(spec["metadata"])

        # Support inline XML strings OR relative *_file entries in spec JSON
        for key in list(parts.keys()):
            if spec.get(key) and not parts[key]:
                parts[key] = str(spec[key])
            file_key = key.replace("_xml", "_file").replace("_svg", "_file")
            if spec.get(file_key) and not parts[key]:
                fp = Path(spec[file_key])
                if not fp.is_absolute():
                    fp = base_dir / fp
                parts[key] = fp.read_text(encoding="utf-8-sig")

        # Support structured "images" list in spec JSON -> auto-builds provenance <image> tags
        if isinstance(spec.get("images"), list):
            img_tags: list[str] = []
            for item in spec["images"]:
                img_p = Path(item["path"])
                if not img_p.is_absolute():
                    img_p = base_dir / img_p
                img_tags.append(
                    make_image_element(
                        img_path=img_p,
                        x=item["x"],
                        y=item["y"],
                        w=item["w"],
                        h=item["h"],
                        art_mode=item.get("art_mode", "h1-scene"),
                        source_fig=item.get("source_fig"),
                        preserve_aspect=item.get("preserve_aspect", "xMidYMid slice"),
                        clip_id=item.get("clip_id"),
                        elem_id=item.get("id"),
                        opacity=item.get("opacity"),
                    )
                )
            if img_tags:
                parts["base_art_xml"] = ("\n".join(img_tags) + "\n" + parts["base_art_xml"]).strip()

    if args.metadata_json:
        mp = Path(args.metadata_json)
        if mp.is_file():
            metadata.update(json.loads(mp.read_text(encoding="utf-8-sig")))
        else:
            metadata.update(json.loads(args.metadata_json))

    svg_str = compose_hybrid_svg(
        viewbox_w=vb_w,
        viewbox_h=vb_h,
        metadata=metadata,
        pretty_print=not bool(getattr(args, "no_pretty_print", False)),
        **parts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg_str, encoding="utf-8")
    val = validate_hybrid_svg(args.output)
    return {"output_path": str(args.output), "validation": val}


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        report = run_selftest(out_dir=args.selftest_dir, report_path=args.selftest_report)
        summary = {
            "selftest_pass": report["selftest_pass"],
            "checks": report["checks"],
            "errors": report["errors"],
            "report_json": report["artifacts"]["report_json"],
            "composed_svg": report["artifacts"]["composed_svg"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if report["selftest_pass"] else 1

    if args.command == "matte":
        res = extract_clean_sprite(
            args.input_png,
            args.output_png,
            bg_tol=args.bg_tol,
            feather_px=args.feather_px,
            pad_px=args.pad_px,
            remove_neutral_white_holes=not args.no_remove_holes,
            hole_min_v=args.hole_min_v,
            hole_max_chroma=args.hole_max_chroma,
            hole_min_area=args.hole_min_area,
            hole_max_area_frac=args.hole_max_area_frac,
            inward_feather_px=args.inward_feather_px,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "snap-white":
        res = snap_exterior_white(
            args.input_png,
            args.output_png,
            threshold=args.threshold,
            max_chroma=args.max_chroma,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "audit":
        res = audit_textfree_base(args.input_png, pool=args.pool, art_mode=args.art_mode)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["pass"] else 1

    if args.command == "grid":
        res = render_coord_grid_overlay(
            args.input_png,
            args.output_png,
            viewbox_w=args.viewbox_w,
            viewbox_h=args.viewbox_h,
            step=args.step,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "compose":
        res = _run_compose_cli(args)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["validation"]["valid"] else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
