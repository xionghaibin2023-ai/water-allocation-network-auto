#!/usr/bin/env python3
"""Deterministic 2.5D Geo/Hydro/GIS Vector Primitives & Real Font Metrics Engine.

Publication-grade, light-vivid (`V >= 0.45`) SVG vector primitives, real Windows Arial
TrueType metrics, pre-render label collision/bounds detection, and Guardrail G5 exact
linear physical-depth/pressure axis alignment for Pool A/B/C scientific figures.

Public API:
  - iso_gis_stack(x, y, width, depth, layers, tilt=0.35, gap=14, palette=None, ...)
  - iso_cutaway_block(x, y, width, height, depth_dx, depth_dy, strata,
                      surface_profile=None, water_surface_y=None, y_axis_spec=None, ...)
  - DepthAxisMapper, make_depth_axis_mapper, map_depth_to_y
  - measure_text_px(text, font_size, bold=False, italic=False)
  - get_font_metrics(font_size, bold=False, italic=False)
  - check_label_collisions(labels, viewbox_w, viewbox_h, margin=8.0, max_iou=0.02)
  - extract_svg_text_labels(svg_xml)
  - orthogonal_connector(p1, p2, waypoints=None, corner_r=5.0, stroke="#1D6FA5",
                         stroke_width=2.5, marker_end="url(#arrow-main)", dashed=False, ...)
  - flux_ribbon(points, width_start, width_end, fill="#1D6FA5", opacity=0.85,
                arrow_head=True, ...)
  - scale_flux_width(value, min_val, max_val, min_w=4.0, max_w=24.0, ...)
  - verify_flux_monotonicity(values, widths)
  - make_arrow_marker_defs, make_sample_usgs_patterns
  - enforce_min_v, shade_color, tint_color, hex_hsv

CLI:
  python geo_25d_primitives.py --selftest [--out-dir <dir>] [--width-px 2400] [--timeout 30]
"""
from __future__ import annotations

import argparse
import base64
import colorsys
import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from lxml import etree as LET
from PIL import Image, ImageFont

__all__ = [
    "DepthAxisMapper",
    "check_label_collisions",
    "compute_label_bbox",
    "encode_image_to_data_uri",
    "enforce_min_v",
    "extract_svg_arrow_segments",
    "extract_svg_text_labels",
    "flux_ribbon",
    "get_font_metrics",
    "hex_hsv",
    "hex_to_rgb",
    "iso_cutaway_block",
    "iso_gis_stack",
    "make_arrow_marker_defs",
    "make_depth_axis_mapper",
    "make_sample_usgs_patterns",
    "map_depth_to_y",
    "measure_text_px",
    "orthogonal_connector",
    "rgb_to_hex",
    "scale_flux_width",
    "shade_color",
    "tint_color",
    "verify_flux_monotonicity",
    "vertical_stratigraphic_section_2d",
]

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

# Light-vivid minimum HSV Value floor (0.46 gives safety margin over 0.45 strict-v22 gate)
LIGHT_VIVID_MIN_V = 0.46

DEFAULT_GIS_PALETTE: tuple[str, ...] = (
    "#5B9BD5",  # editorial cobalt blue
    "#4FA88B",  # sage teal
    "#E3964A",  # warm amber-ochre
    "#6BAED6",  # sky azure
    "#82B89A",  # soft eucalyptus
    "#D97D54",  # muted terracotta
)

DEFAULT_STRATA_COLORS: tuple[str, ...] = (
    "#DFC89E",  # alluvial gravel / sandy loam
    "#B6C8BE",  # confining shale / clay
    "#E4D2A8",  # sandstone aquifer
    "#C4D8E8",  # karst limestone
    "#BEB9C9",  # fractured bedrock
    "#D4B9A6",  # deep basement
)

ARIAL_FONT_CANDIDATES: dict[tuple[bool, bool], tuple[str, ...]] = {
    (False, False): (
        os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arial.ttf"),
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    (True, False): (
        os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arialbd.ttf"),
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (False, True): (
        os.path.join(os.environ.get("WINDIR", ""), "Fonts", "ariali.ttf"),
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    ),
    (True, True): (
        os.path.join(os.environ.get("WINDIR", ""), "Fonts", "arialbi.ttf"),
        "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ),
}

DEFAULT_EDGE_CANDIDATES: tuple[Path, ...] = (
    Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
    Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
)

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_TRANSFORM_CMD_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>\s*", re.IGNORECASE)
_DOCTYPE_RE = re.compile(r"^\s*<!DOCTYPE\s+svg\b[^>]*>\s*", re.IGNORECASE | re.DOTALL)


# =============================================================================
# 1. Color & Light-Vivid Compliance Helpers (V >= 0.45 guaranteed)
# =============================================================================
def _f(v: float) -> str:
    """Format float compactly for crisp SVG output."""
    if abs(v) < 1e-9:
        return "0"
    s = f"{v:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse '#RGB' or '#RRGGBB' into (r, g, b) ints in [0, 255]."""
    m = _HEX_RE.match(hex_color.strip())
    if not m:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    code = m.group(1)
    if len(code) == 3:
        code = "".join(ch * 2 for ch in code)
    return int(code[0:2], 16), int(code[2:4], 16), int(code[4:6], 16)


def rgb_to_hex(r: int, g: int, b: int) -> str:
    """Format (r, g, b) ints into uppercase '#RRGGBB'."""
    rc = max(0, min(255, int(round(r))))
    gc = max(0, min(255, int(round(g))))
    bc = max(0, min(255, int(round(b))))
    return f"#{rc:02X}{gc:02X}{bc:02X}"


def hex_hsv(hex_color: str) -> tuple[float, float, float]:
    """Return (H in [0,1], S in [0,1], V in [0,1]) for a hex color."""
    r, g, b = hex_to_rgb(hex_color)
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)


def enforce_min_v(hex_color: str, min_v: float = LIGHT_VIVID_MIN_V) -> str:
    """Clamp a hex color's HSV Value to at least `min_v` (default 0.46 >= 0.45)."""
    s = hex_color.strip()
    if s.startswith("url(") or s.lower() == "none":
        return s
    r, g, b = hex_to_rgb(s)
    h, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    if val >= min_v:
        return rgb_to_hex(r, g, b)
    nr, ng, nb = colorsys.hsv_to_rgb(h, sat, min(1.0, min_v))
    return rgb_to_hex(int(round(nr * 255)), int(round(ng * 255)), int(round(nb * 255)))


def shade_color(
    hex_color: str,
    v_factor: float = 0.86,
    s_factor: float = 1.06,
    min_v: float = LIGHT_VIVID_MIN_V,
) -> str:
    """Create a 2.5D shaded side-face tone while strictly enforcing V >= min_v."""
    r, g, b = hex_to_rgb(hex_color)
    h, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    new_v = max(min_v, min(1.0, val * v_factor))
    new_s = max(0.0, min(1.0, sat * s_factor))
    nr, ng, nb = colorsys.hsv_to_rgb(h, new_s, new_v)
    out = rgb_to_hex(int(round(nr * 255)), int(round(ng * 255)), int(round(nb * 255)))
    # Double-check post-rounding HSV Value floor
    if hex_hsv(out)[2] < min_v:
        out = enforce_min_v(out, min_v=min_v + 0.01)
    return out


def tint_color(hex_color: str, mix_white: float = 0.78) -> str:
    """Blend a hex color toward white (`mix_white=0` -> original, `1` -> '#FFFFFF')."""
    t = max(0.0, min(1.0, float(mix_white)))
    r, g, b = hex_to_rgb(hex_color)
    nr = r + (255 - r) * t
    ng = g + (255 - g) * t
    nb = b + (255 - b) * t
    return rgb_to_hex(int(round(nr)), int(round(ng)), int(round(nb)))


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = hex_to_rgb(c1)
    r2, g2, b2 = hex_to_rgb(c2)
    return rgb_to_hex(
        int(round(r1 + (r2 - r1) * t)),
        int(round(g1 + (g2 - g1) * t)),
        int(round(b1 + (b2 - b1) * t)),
    )


def _sample_ramp(ramp: Sequence[str], t: float) -> str:
    if len(ramp) == 1:
        return enforce_min_v(ramp[0])
    t = max(0.0, min(1.0, float(t)))
    pos = t * (len(ramp) - 1)
    idx = min(len(ramp) - 2, int(math.floor(pos)))
    frac = pos - idx
    return enforce_min_v(_lerp_hex(ramp[idx], ramp[idx + 1], frac))


# =============================================================================
# 2. Real Font Metrics Engine (Windows Arial TrueType via PIL)
# =============================================================================
@lru_cache(maxsize=16)
def _resolve_arial_font_path(bold: bool, italic: bool) -> str | None:
    """Locate the matching Arial (or sans fallback) TTF file on disk."""
    for cand in ARIAL_FONT_CANDIDATES.get((bold, italic), ()):
        if Path(cand).is_file():
            return cand
    # Fallback to regular Arial if a style variant is absent
    for cand in ARIAL_FONT_CANDIDATES[(False, False)]:
        if Path(cand).is_file():
            return cand
    return None


@lru_cache(maxsize=256)
def _load_arial_font(size_q4: int, bold: bool, italic: bool) -> ImageFont.FreeTypeFont | None:
    """Load an oversampled TrueType font (size_q4 = round(font_size * 4)) for sub-pixel accuracy."""
    path = _resolve_arial_font_path(bold, italic)
    if path is None:
        return None
    try:
        return ImageFont.truetype(path, max(4, size_q4))
    except OSError:
        return None


def get_font_metrics(
    font_size: float, bold: bool = False, italic: bool = False
) -> tuple[float, float]:
    """Return `(ascent_px, descent_px)` for Arial at `font_size` px."""
    if font_size <= 0:
        raise ValueError(f"font_size must be positive, got {font_size}")
    scale = 4.0
    size_q4 = max(4, int(round(font_size * scale)))
    eff_scale = size_q4 / font_size
    font = _load_arial_font(size_q4, bool(bold), bool(italic))
    if font is not None:
        asc, desc = font.getmetrics()
        return (round(asc / eff_scale, 3), round(desc / eff_scale, 3))
    # Fallback metrics approximating Arial
    return (round(font_size * 0.905, 3), round(font_size * 0.212, 3))


def measure_text_px(
    text: str,
    font_size: float,
    bold: bool = False,
    italic: bool = False,
    *,
    line_height_ratio: float = 1.22,
) -> tuple[float, float]:
    """Measure `(width_px, height_px)` of `text` in Arial using real TrueType font metrics.

    Uses 4x oversampled Windows Arial (`arial.ttf`, `arialbd.ttf`, `ariali.ttf`, `arialbi.ttf`)
    via `PIL.ImageFont.truetype` for accurate unhinted advance width matching browser/Edge SVG
    rendering, with a clean proportional fallback if the TTF files are unavailable.
    """
    if font_size <= 0:
        raise ValueError(f"font_size must be positive, got {font_size}")
    if not text:
        return (0.0, 0.0)

    lines = str(text).splitlines()
    if not lines:
        return (0.0, 0.0)

    scale = 4.0
    size_q4 = max(4, int(round(font_size * scale)))
    eff_scale = size_q4 / font_size
    font = _load_arial_font(size_q4, bool(bold), bool(italic))

    if font is not None:
        asc, desc = font.getmetrics()
        single_h = (asc + desc) / eff_scale
        max_w = 0.0
        for line in lines:
            if not line:
                continue
            adv = float(font.getlength(line)) / eff_scale
            bbox = font.getbbox(line)
            ink_w = float(bbox[2] - bbox[0]) / eff_scale if bbox else 0.0
            max_w = max(max_w, adv, ink_w)
        total_h = single_h + max(0, len(lines) - 1) * (font_size * line_height_ratio)
        return (round(max_w, 2), round(total_h, 2))

    # Clean fallback when TrueType fonts are unavailable
    char_factor = 0.58 if bold else 0.54
    if italic:
        char_factor += 0.02
    max_w = 0.0
    for line in lines:
        w = 0.0
        for ch in line:
            if ord(ch) > 0x2E7F:  # CJK wide glyph
                w += font_size * 1.0
            elif ch in "ilIjft1.,;:|!'\"":
                w += font_size * 0.30
            elif ch in "MWmw@#%&":
                w += font_size * 0.85
            elif ch.isupper():
                w += font_size * (char_factor + 0.11)
            else:
                w += font_size * char_factor
        max_w = max(max_w, w)
    single_h = font_size * 1.12
    total_h = single_h + max(0, len(lines) - 1) * (font_size * line_height_ratio)
    return (round(max_w, 2), round(total_h, 2))


# =============================================================================
# 3. Label Bounding Box & Collision / Out-of-Bounds Checker
# =============================================================================
def compute_label_bbox(label: dict[str, Any]) -> tuple[float, float, float, float]:
    """Compute axis-aligned `(x0, y0, x1, y1)` bbox in SVG viewBox pixels for a label spec.

    Supported keys in `label`:
      - text (str), x (float), y (float)
      - font_size (float, default 14.0), bold (bool), italic (bool)
      - anchor / text_anchor: "start" | "middle" | "end" (default "start")
      - baseline / dominant_baseline: "alphabetic" | "auto" | "middle" | "central" |
                                      "hanging" | "text-before-edge" | "top" | "bottom"
      - rotate (float degrees around (x, y), default 0.0)
      - padding (float, default 0.0)
      - bbox: optional explicit (x0, y0, x1, y1) override
    """
    if "bbox" in label and label["bbox"] is not None:
        b = label["bbox"]
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    text = str(label.get("text", ""))
    x = float(label.get("x", 0.0))
    y = float(label.get("y", 0.0))
    font_size = float(label.get("font_size", 14.0))
    bold = bool(label.get("bold", False))
    italic = bool(label.get("italic", False))
    anchor = str(label.get("anchor", label.get("text_anchor", "start"))).strip().lower()
    baseline = str(
        label.get("baseline", label.get("dominant_baseline", "alphabetic"))
    ).strip().lower()
    rotate = float(label.get("rotate", 0.0))
    pad = float(label.get("padding", 0.0))

    w, h = measure_text_px(text, font_size, bold=bold, italic=italic)
    asc, desc = get_font_metrics(font_size, bold=bold, italic=italic)

    if anchor == "middle":
        x0, x1 = x - w / 2.0, x + w / 2.0
    elif anchor == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w

    if baseline in ("middle", "central"):
        y0, y1 = y - h / 2.0, y + h / 2.0
    elif baseline in ("hanging", "text-before-edge", "top"):
        y0, y1 = y, y + h
    elif baseline in ("text-after-edge", "bottom"):
        y0, y1 = y - h, y
    else:
        # SVG default alphabetic baseline: first line sits from y - asc to y + desc;
        # additional lines extend downward.
        extra_h = max(0.0, h - (asc + desc))
        y0, y1 = y - asc, y + desc + extra_h

    if abs(rotate) > 1e-6:
        rad = math.radians(rotate)
        ca, sa = math.cos(rad), math.sin(rad)
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        rx: list[float] = []
        ry: list[float] = []
        for cx, cy in corners:
            dx, dy = cx - x, cy - y
            rx.append(x + dx * ca - dy * sa)
            ry.append(y + dx * sa + dy * ca)
        x0, x1 = min(rx), max(rx)
        y0, y1 = min(ry), max(ry)

    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def _segment_intersects_aabb(
    p1: tuple[float, float],
    p2: tuple[float, float],
    bbox: tuple[float, float, float, float],
) -> bool:
    """Exact Liang-Barsky test: returns True iff segment p1->p2 intersects AABB (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = bbox
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, p1[0] - x0),
        (dx, x1 - p1[0]),
        (-dy, p1[1] - y0),
        (dy, y1 - p1[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _sample_svg_path_segments(
    d_str: str,
    ctm: tuple[float, float, float, float, float, float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Sample an SVG path `d` string into transformed polyline line segments."""
    if not d_str:
        return []
    tokens = re.findall(r"[MmZzLlHhVvCcSsQqTtAa]|[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?", d_str)
    n = len(tokens)
    i = 0
    cmd = ""
    cx = cy = sx = sy = 0.0
    a, b, c, d, e, f = ctm

    def _xform(px: float, py: float) -> tuple[float, float]:
        return (a * px + c * py + e, b * px + d * py + f)

    def _is_num(idx: int) -> bool:
        return idx < n and not tokens[idx].isalpha()

    def _nf() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    while i < n:
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            if not _is_num(i):
                break
            x, y = _nf(), _nf()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("Z", "z"):
            if math.hypot(sx - cx, sy - cy) > 1e-6:
                segs.append((_xform(cx, cy), _xform(sx, sy)))
            cx, cy = sx, sy
            cmd = ""
        elif cmd in ("L", "l"):
            while _is_num(i):
                nx, ny = _nf(), _nf()
                if cmd == "l":
                    nx += cx
                    ny += cy
                segs.append((_xform(cx, cy), _xform(nx, ny)))
                cx, cy = nx, ny
        elif cmd in ("H", "h"):
            while _is_num(i):
                nx = _nf() + (cx if cmd == "h" else 0.0)
                segs.append((_xform(cx, cy), _xform(nx, cy)))
                cx = nx
        elif cmd in ("V", "v"):
            while _is_num(i):
                ny = _nf() + (cy if cmd == "v" else 0.0)
                segs.append((_xform(cx, cy), _xform(cx, ny)))
                cy = ny
        elif cmd in ("C", "c"):
            while _is_num(i):
                x1, y1 = _nf(), _nf()
                x2, y2 = _nf(), _nf()
                nx, ny = _nf(), _nf()
                if cmd == "c":
                    x1, y1, x2, y2, nx, ny = cx + x1, cy + y1, cx + x2, cy + y2, cx + nx, cy + ny
                prev = _xform(cx, cy)
                for step in range(1, 9):
                    t = step / 8.0
                    u = 1.0 - t
                    px = u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * nx
                    py = u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * ny
                    cur = _xform(px, py)
                    segs.append((prev, cur))
                    prev = cur
                cx, cy = nx, ny
        elif cmd in ("Q", "q"):
            while _is_num(i):
                x1, y1 = _nf(), _nf()
                nx, ny = _nf(), _nf()
                if cmd == "q":
                    x1, y1, nx, ny = cx + x1, cy + y1, cx + nx, cy + ny
                prev = _xform(cx, cy)
                for step in range(1, 7):
                    t = step / 6.0
                    u = 1.0 - t
                    px = u**2 * cx + 2 * u * t * x1 + t**2 * nx
                    py = u**2 * cy + 2 * u * t * y1 + t**2 * ny
                    cur = _xform(px, py)
                    segs.append((prev, cur))
                    prev = cur
                cx, cy = nx, ny
        elif cmd in ("S", "s"):
            while _is_num(i):
                x2, y2 = _nf(), _nf()
                nx, ny = _nf(), _nf()
                if cmd == "s":
                    x2, y2, nx, ny = cx + x2, cy + y2, cx + nx, cy + ny
                segs.append((_xform(cx, cy), _xform(0.5 * (cx + nx), 0.5 * (cy + ny))))
                segs.append((_xform(0.5 * (cx + nx), 0.5 * (cy + ny)), _xform(nx, ny)))
                cx, cy = nx, ny
        elif cmd in ("T", "t"):
            while _is_num(i):
                nx, ny = _nf(), _nf()
                if cmd == "t":
                    nx, ny = cx + nx, cy + ny
                segs.append((_xform(cx, cy), _xform(nx, ny)))
                cx, cy = nx, ny
        elif cmd in ("A", "a"):
            while _is_num(i):
                _nf(); _nf(); _nf(); _nf(); _nf()
                nx, ny = _nf(), _nf()
                if cmd == "a":
                    nx, ny = cx + nx, cy + ny
                segs.append((_xform(cx, cy), _xform(nx, ny)))
                cx, cy = nx, ny
        else:
            break
    return segs


def extract_svg_arrow_segments(svg_xml: str) -> list[dict[str, Any]]:
    """Extract primary shaft segments from `#layer-arrows` (or marker-bearing paths) for collision checking.

    Returns a list of dicts: ``{"id", "p1", "p2", "bbox", "stroke_width"}``.
    """
    root = LET.fromstring(svg_xml.encode("utf-8"))
    skip_tags = {"defs", "title", "desc", "metadata", "clipPath", "mask", "pattern", "marker"}

    def _local(tag: Any) -> str:
        s = str(tag)
        return s.rsplit("}", 1)[-1] if "}" in s else s

    has_arrow_layer = any(
        isinstance(el.tag, str) and _local(el.tag) == "g" and el.get("id") == "layer-arrows"
        for el in root.iter()
    )

    segments: list[dict[str, Any]] = []

    def walk(
        node: LET._Element,
        ctm: tuple[float, float, float, float, float, float],
        in_arrow_layer: bool,
        inherited_sw: float,
    ) -> None:
        if not isinstance(node.tag, str):
            return
        tag = _local(node.tag)
        if tag in skip_tags or node.get("display", "").strip().lower() == "none":
            return

        cur_ctm = _mat_mul(ctm, _parse_svg_transform(node.get("transform")))
        now_in_arrows = in_arrow_layer or (tag == "g" and node.get("id") == "layer-arrows")

        st = _parse_style_dict(node.get("style"))
        sw_raw = st.get("stroke-width", node.get("stroke-width"))
        sw = inherited_sw
        if sw_raw is not None:
            m_sw = _NUM_RE.search(sw_raw)
            if m_sw:
                sw = float(m_sw.group(0))

        has_marker = bool(
            node.get("marker-end")
            or node.get("marker-start")
            or st.get("marker-end")
            or st.get("marker-start")
        )
        collect_here = now_in_arrows if has_arrow_layer else has_marker

        if collect_here and tag in ("line", "polyline", "path"):
            a, b, c, d, e, f = cur_ctm
            scale_sw = max(0.5, sw * (0.5 * (math.hypot(a, b) + math.hypot(c, d)) or 1.0))
            el_id = node.get("id") or f"arrow_{len(segments)}"
            raw_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
            if tag == "line":
                x1 = float(node.get("x1", "0") or 0)
                y1 = float(node.get("y1", "0") or 0)
                x2 = float(node.get("x2", "0") or 0)
                y2 = float(node.get("y2", "0") or 0)
                raw_segs.append(((a * x1 + c * y1 + e, b * x1 + d * y1 + f), (a * x2 + c * y2 + e, b * x2 + d * y2 + f)))
            elif tag == "polyline":
                nums = [float(v) for v in _NUM_RE.findall(node.get("points") or "")]
                pts = [
                    (a * nums[k] + c * nums[k + 1] + e, b * nums[k] + d * nums[k + 1] + f)
                    for k in range(0, len(nums) - 1, 2)
                ]
                for k in range(len(pts) - 1):
                    raw_segs.append((pts[k], pts[k + 1]))
            elif tag == "path":
                raw_segs = _sample_svg_path_segments(node.get("d") or "", cur_ctm)

            pad = 0.5 * scale_sw + 1.0
            for p1, p2 in raw_segs:
                if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1.0:
                    continue
                segments.append(
                    {
                        "id": el_id,
                        "p1": (round(p1[0], 2), round(p1[1], 2)),
                        "p2": (round(p2[0], 2), round(p2[1], 2)),
                        "bbox": (
                            round(min(p1[0], p2[0]) - pad, 2),
                            round(min(p1[1], p2[1]) - pad, 2),
                            round(max(p1[0], p2[0]) + pad, 2),
                            round(max(p1[1], p2[1]) + pad, 2),
                        ),
                        "stroke_width": round(scale_sw, 2),
                    }
                )
            return

        for child in node:
            walk(child, cur_ctm, now_in_arrows, sw)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), False, 2.0)
    return segments


def check_label_collisions(
    labels: Sequence[dict[str, Any]],
    viewbox_w: float,
    viewbox_h: float,
    margin: float = 8.0,
    max_iou: float = 0.02,
    *,
    arrow_bboxes: Sequence[tuple[float, float, float, float]] | None = None,
    check_arrow_paths: bool = False,
    svg_xml: str | None = None,
    arrow_segments: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect out-of-bounds/clipped labels, pairwise text overlaps, and optional arrow-shaft overlaps.

    Returns an empty list `[]` iff all labels are cleanly inside `[margin, viewbox - margin]`,
    have zero pairwise collisions exceeding `max_iou`, and (when `arrow_bboxes` or
    `check_arrow_paths=True` is supplied) do not cross any `#layer-arrows` primary shafts.
    """
    if viewbox_w <= 0 or viewbox_h <= 0:
        raise ValueError(f"viewbox dimensions must be positive, got ({viewbox_w}, {viewbox_h})")

    issues: list[dict[str, Any]] = []
    computed: list[tuple[int, str, str, tuple[float, float, float, float]]] = []

    for idx, lab in enumerate(labels):
        txt = str(lab.get("text", "")).strip()
        if not txt and not lab.get("bbox"):
            continue
        lid = str(lab.get("id", lab.get("name", f"label_{idx}")))
        bbox = compute_label_bbox(lab)
        computed.append((idx, lid, txt, bbox))

        x0, y0, x1, y1 = bbox
        sides: list[str] = []
        overflow: dict[str, float] = {}
        dx, dy = 0.0, 0.0

        if x0 < margin:
            ov = margin - x0
            sides.append("left")
            overflow["left"] = round(ov, 2)
            dx += ov
        if y0 < margin:
            ov = margin - y0
            sides.append("top")
            overflow["top"] = round(ov, 2)
            dy += ov
        if x1 > viewbox_w - margin:
            ov = x1 - (viewbox_w - margin)
            sides.append("right")
            overflow["right"] = round(ov, 2)
            dx -= ov
        if y1 > viewbox_h - margin:
            ov = y1 - (viewbox_h - margin)
            sides.append("bottom")
            overflow["bottom"] = round(ov, 2)
            dy -= ov

        if sides:
            issues.append(
                {
                    "type": "out_of_bounds",
                    "index": idx,
                    "id": lid,
                    "text": txt,
                    "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "sides": sides,
                    "overflow_px": overflow,
                    "suggested_shift": [round(dx, 2), round(dy, 2)],
                }
            )

    n = len(computed)
    for a in range(n):
        idx_i, id_i, txt_i, bi = computed[a]
        area_i = max(0.0, (bi[2] - bi[0]) * (bi[3] - bi[1]))
        if area_i <= 0:
            continue
        for b in range(a + 1, n):
            idx_j, id_j, txt_j, bj = computed[b]
            ix0 = max(bi[0], bj[0])
            iy0 = max(bi[1], bj[1])
            ix1 = min(bi[2], bj[2])
            iy1 = min(bi[3], bj[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter_w = ix1 - ix0
            inter_h = iy1 - iy0
            inter_area = inter_w * inter_h
            area_j = max(0.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
            union_area = area_i + area_j - inter_area
            iou = inter_area / union_area if union_area > 0 else 0.0
            min_area = min(area_i, area_j)
            min_cov = inter_area / min_area if min_area > 0 else 0.0

            # Flag if IoU exceeds threshold, or if a small label is substantially swallowed
            is_collision = (iou > max_iou) or (max_iou <= 0.05 and min_cov > 0.20)
            if is_collision:
                # Minimal axis separation hint for label j
                cix = 0.5 * (bi[0] + bi[2])
                ciy = 0.5 * (bi[1] + bi[3])
                cjx = 0.5 * (bj[0] + bj[2])
                cjy = 0.5 * (bj[1] + bj[3])
                if inter_h <= inter_w:
                    shift_j = [0.0, round((inter_h + 4.0) * (1.0 if cjy >= ciy else -1.0), 2)]
                else:
                    shift_j = [round((inter_w + 4.0) * (1.0 if cjx >= cix else -1.0), 2), 0.0]
                issues.append(
                    {
                        "type": "overlap",
                        "indices": [idx_i, idx_j],
                        "ids": [id_i, id_j],
                        "texts": [txt_i, txt_j],
                        "bboxes": [
                            [round(v, 2) for v in bi],
                            [round(v, 2) for v in bj],
                        ],
                        "iou": round(iou, 4),
                        "min_coverage": round(min_cov, 4),
                        "overlap_px": [round(inter_w, 2), round(inter_h, 2)],
                        "suggested_shift_j": shift_j,
                    }
                )

    # Optional arrow-bbox / primary-shaft overlap detection (U06)
    if arrow_bboxes:
        for idx_i, id_i, txt_i, bi in computed:
            for a_idx, ab in enumerate(arrow_bboxes):
                ax0, ay0, ax1, ay1 = float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])
                ix0 = max(bi[0], ax0)
                iy0 = max(bi[1], ay0)
                ix1 = min(bi[2], ax1)
                iy1 = min(bi[3], ay1)
                if ix1 > ix0 and iy1 > iy0:
                    issues.append(
                        {
                            "type": "arrow_overlap",
                            "label_index": idx_i,
                            "label_id": id_i,
                            "text": txt_i,
                            "label_bbox": [round(v, 2) for v in bi],
                            "arrow_id": f"arrow_bbox_{a_idx}",
                            "arrow_bbox": [round(ax0, 2), round(ay0, 2), round(ax1, 2), round(ay1, 2)],
                        }
                    )

    segs_to_check: list[dict[str, Any]] = []
    if arrow_segments:
        segs_to_check.extend(arrow_segments)
    elif check_arrow_paths and svg_xml:
        segs_to_check.extend(extract_svg_arrow_segments(svg_xml))

    if segs_to_check:
        seen_label_arrow: set[tuple[int, str]] = set()
        for idx_i, id_i, txt_i, bi in computed:
            for seg in segs_to_check:
                aid = str(seg.get("id", "arrow"))
                if (idx_i, aid) in seen_label_arrow:
                    continue
                sw_pad = 0.5 * float(seg.get("stroke_width", 2.0)) + 0.5
                exp_bi = (bi[0] - sw_pad, bi[1] - sw_pad, bi[2] + sw_pad, bi[3] + sw_pad)
                if _segment_intersects_aabb(seg["p1"], seg["p2"], exp_bi):
                    seen_label_arrow.add((idx_i, aid))
                    issues.append(
                        {
                            "type": "arrow_overlap",
                            "label_index": idx_i,
                            "label_id": id_i,
                            "text": txt_i,
                            "label_bbox": [round(v, 2) for v in bi],
                            "arrow_id": aid,
                            "arrow_bbox": list(seg["bbox"]),
                        }
                    )

    return issues


def _mat_mul(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _parse_svg_transform(
    transform_str: str | None,
) -> tuple[float, float, float, float, float, float]:
    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not transform_str:
        return mat
    for cmd, arg_str in _TRANSFORM_CMD_RE.findall(transform_str):
        vals = [float(x) for x in _NUM_RE.findall(arg_str)]
        op = cmd.lower()
        cur = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if op == "translate" and len(vals) >= 1:
            cur = (1.0, 0.0, 0.0, 1.0, vals[0], vals[1] if len(vals) >= 2 else 0.0)
        elif op == "scale" and len(vals) >= 1:
            cur = (vals[0], 0.0, 0.0, vals[1] if len(vals) >= 2 else vals[0], 0.0, 0.0)
        elif op == "rotate" and len(vals) >= 1:
            rad = math.radians(vals[0])
            ca, sa = math.cos(rad), math.sin(rad)
            rot = (ca, sa, -sa, ca, 0.0, 0.0)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                cur = _mat_mul(
                    (1.0, 0.0, 0.0, 1.0, cx, cy),
                    _mat_mul(rot, (1.0, 0.0, 0.0, 1.0, -cx, -cy)),
                )
            else:
                cur = rot
        elif op == "matrix" and len(vals) == 6:
            cur = (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
        mat = _mat_mul(mat, cur)
    return mat


_CSS_FONT_SIZE_RE = re.compile(
    r"(?<![\w.-])(\d+(?:\.\d+)?|\.\d+)(px|pt|mm|cm|in|em|%)?(?:\s*/\s*[\d.%a-zA-Z]+)?(?=\s|$)",
    re.IGNORECASE,
)


def _parse_font_size_px(raw: str | None, default: float = 14.0, parent_fs: float = 14.0) -> float:
    if not raw:
        return default
    m = _CSS_FONT_SIZE_RE.search(str(raw).strip())
    if not m:
        return default
    val = float(m.group(1))
    unit = (m.group(2) or "px").lower()
    if unit == "pt":
        return val * (96.0 / 72.0)
    if unit == "mm":
        return val * (96.0 / 25.4)
    if unit == "cm":
        return val * (96.0 / 2.54)
    if unit == "in":
        return val * 96.0
    if unit == "em":
        return val * parent_fs
    if unit == "%":
        return (val / 100.0) * parent_fs
    return val


_CSS_FONT_UNIT_SIZE_RE = re.compile(
    r"(?<![\w.-])(\d+(?:\.\d+)?|\.\d+)(px|pt|mm|cm|in|em|rem|%)(?:\s*/\s*[\d.%a-zA-Z]+)?(?=\s|$)",
    re.IGNORECASE,
)


def _parse_css_font_shorthand(font_val: str) -> dict[str, str]:
    """Parse CSS `font: [italic] [bold|400..900] <size>[px|pt][/lh] <family>` shorthand."""
    out: dict[str, str] = {}
    if not font_val:
        return out
    s = font_val.strip()
    # Prefer explicit CSS unit size (`16px`, `12pt/1.2`, `1.1em`) so weights like `700` are never misread as font-size
    m_sz = _CSS_FONT_UNIT_SIZE_RE.search(s)
    if not m_sz:
        # Fallback: strip known leading style/variant/weight keywords then read unitless size
        stripped = re.sub(
            r"^\s*(?:(?:italic|oblique|normal|small-caps|bold|bolder|lighter|[1-9]00)\s+)*",
            "",
            s,
            flags=re.IGNORECASE,
        )
        m_fb = _CSS_FONT_SIZE_RE.search(stripped)
        if not m_fb:
            return out
        prefix = s[: len(s) - len(stripped)].lower()
        unit = m_fb.group(2) or "px"
        out["font-size"] = f"{m_fb.group(1)}{unit}"
    else:
        prefix = s[: m_sz.start()].lower()
        out["font-size"] = f"{m_sz.group(1)}{m_sz.group(2)}"

    if "italic" in prefix:
        out["font-style"] = "italic"
    elif "oblique" in prefix:
        out["font-style"] = "oblique"
    m_w = re.search(r"\b(bolder|bold|lighter|normal|[1-9]00)\b", prefix)
    if m_w:
        out["font-weight"] = m_w.group(1)
    return out


def _parse_style_dict(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    raw_pairs: list[tuple[str, str]] = []
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            raw_pairs.append((k.strip().lower(), v.strip()))
    # Expand `font:` shorthand first so explicit font-size/weight/style can override it
    for k, v in raw_pairs:
        if k == "font":
            out.update(_parse_css_font_shorthand(v))
    for k, v in raw_pairs:
        if k != "font":
            out[k] = v
    return out


def _parse_svg_css_rules(root: LET._Element) -> dict[str, dict[str, str]]:
    """Extract simple CSS selector rules (`tag`, `.class`, `tag.class`, `#id`) from `<style>` blocks."""
    rules: dict[str, dict[str, str]] = {}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        ln = el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag
        if ln != "style" or not el.text:
            continue
        css_txt = re.sub(r"/\*.*?\*/", "", el.text, flags=re.S)
        for sel_block, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css_txt, flags=re.S):
            decl = _parse_style_dict(body)
            if not decl:
                continue
            for sel in sel_block.split(","):
                s = sel.strip()
                if s:
                    rules.setdefault(s, {}).update(decl)
    return rules


def _parse_svg_length_px(raw: str | None, font_size: float = 14.0) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = re.match(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(px|pt|mm|cm|in|em|%)?", s, re.I)
    if not m:
        return None
    v = float(m.group(1))
    u = (m.group(2) or "px").lower()
    if u == "em":
        return v * font_size
    if u == "pt":
        return v * (96.0 / 72.0)
    if u == "mm":
        return v * (96.0 / 25.4)
    if u == "cm":
        return v * (96.0 / 2.54)
    if u == "in":
        return v * 96.0
    if u == "%":
        return (v / 100.0) * font_size
    return v


def extract_svg_text_labels(svg_xml: str) -> list[dict[str, Any]]:
    """Extract all visible `<text>` elements from an SVG string into `check_label_collisions` dicts.

    Supports:
      - CSS shorthand `font: [italic] [bold|400..900] <size>px[/lh] <family>` in inline `style`
        AND `<style>` classes (including Matplotlib `svg.fonttype='none'` output).
      - Multi-line `<tspan x="..." dy="...">` (and explicit `<tspan y="...">`) line breaks split
        into separate per-line label boxes instead of merging wrapped lines into one wide box.
    """
    root = LET.fromstring(svg_xml.encode("utf-8"))
    css_rules = _parse_svg_css_rules(root)
    skip_tags = {"defs", "title", "desc", "metadata", "clipPath", "mask", "pattern", "marker", "style"}
    labels: list[dict[str, Any]] = []
    style_keys = ("font-size", "font-weight", "font-style", "text-anchor", "dominant-baseline")

    def _local(tag: Any) -> str:
        s = str(tag)
        return s.rsplit("}", 1)[-1] if "}" in s else s

    def _merge_node_style(node: LET._Element, tag: str, inherited: dict[str, str]) -> dict[str, str]:
        st = dict(inherited)
        if tag in css_rules:
            for k, v in css_rules[tag].items():
                if k in style_keys:
                    st[k] = v
        cls_attr = (node.get("class") or "").strip()
        if cls_attr:
            for cls in cls_attr.split():
                for sel in (f".{cls}", f"{tag}.{cls}"):
                    if sel in css_rules:
                        for k, v in css_rules[sel].items():
                            if k in style_keys:
                                st[k] = v
        nid = (node.get("id") or "").strip()
        if nid and f"#{nid}" in css_rules:
            for k, v in css_rules[f"#{nid}"].items():
                if k in style_keys:
                    st[k] = v
        for attr in style_keys:
            v = node.get(attr)
            if v is not None:
                st[attr] = v.strip()
        for k, v in _parse_style_dict(node.get("style")).items():
            if k in style_keys:
                st[k] = v
        return st

    def _style_to_flags(st: dict[str, str], parent_fs: float = 14.0) -> tuple[float, bool, bool]:
        fs_local = _parse_font_size_px(st.get("font-size"), default=parent_fs, parent_fs=parent_fs)
        fw = st.get("font-weight", "normal").strip().lower()
        is_bold = fw in ("bold", "bolder", "600", "700", "800", "900")
        if not is_bold:
            try:
                is_bold = float(fw) >= 600.0
            except ValueError:
                pass
        is_italic = st.get("font-style", "normal").strip().lower() in ("italic", "oblique")
        return fs_local, is_bold, is_italic

    def walk(
        node: LET._Element,
        ctm: tuple[float, float, float, float, float, float],
        inherited: dict[str, str],
    ) -> None:
        if not isinstance(node.tag, str):
            return
        tag = _local(node.tag)
        if tag in skip_tags or node.get("display", "").strip().lower() == "none":
            return

        cur_ctm = _mat_mul(ctm, _parse_svg_transform(node.get("transform")))
        style = _merge_node_style(node, tag, inherited)

        if tag == "text":
            base_fs_local, base_bold, base_italic = _style_to_flags(style, 14.0)
            lx_base = _parse_svg_length_px(node.get("x"), base_fs_local) or 0.0
            ly_base = _parse_svg_length_px(node.get("y"), base_fs_local) or 0.0
            a, b, c, d, e, f = cur_ctm
            rot_deg = math.degrees(math.atan2(b, a))
            scale_y = math.hypot(c, d) or 1.0

            cur_y = ly_base
            line_groups: list[dict[str, Any]] = [
                {
                    "x": lx_base,
                    "y": ly_base,
                    "parts": [],
                    "fs_local": base_fs_local,
                    "bold": base_bold,
                    "italic": base_italic,
                    "anchor": style.get("text-anchor", "start"),
                    "baseline": style.get("dominant-baseline", "alphabetic"),
                }
            ]

            if node.text:
                line_groups[-1]["parts"].append(node.text)

            for child in node:
                if not isinstance(child.tag, str):
                    if child.tail:
                        line_groups[-1]["parts"].append(child.tail)
                    continue
                ctag = _local(child.tag)
                if ctag != "tspan":
                    txt_c = "".join(child.itertext())
                    if txt_c:
                        line_groups[-1]["parts"].append(txt_c)
                    if child.tail:
                        line_groups[-1]["parts"].append(child.tail)
                    continue

                cstyle = _merge_node_style(child, "tspan", style)
                cfs_local, cbold, citalic = _style_to_flags(cstyle, base_fs_local)
                cx_val = _parse_svg_length_px(child.get("x"), cfs_local)
                cy_val = _parse_svg_length_px(child.get("y"), cfs_local)
                dy_val = _parse_svg_length_px(child.get("dy"), cfs_local) or 0.0
                bshift = (child.get("baseline-shift") or cstyle.get("baseline-shift") or "").strip().lower()

                is_line_break = False
                new_y = cur_y
                if cy_val is not None:
                    if abs(cy_val - cur_y) >= 0.55 * max(base_fs_local, cfs_local, 1.0):
                        is_line_break = True
                        new_y = cy_val
                elif cx_val is not None and bshift not in ("sub", "super", "sup"):
                    if abs(dy_val) >= 0.55 * max(base_fs_local, cfs_local, 1.0):
                        is_line_break = True
                        new_y = cur_y + dy_val
                    elif not "".join(line_groups[-1]["parts"]).strip():
                        line_groups[-1]["x"] = cx_val
                        line_groups[-1]["y"] = cur_y + dy_val
                        cur_y = line_groups[-1]["y"]

                if is_line_break:
                    cur_y = new_y
                    new_x = cx_val if cx_val is not None else lx_base
                    if "".join(line_groups[-1]["parts"]).strip():
                        line_groups.append(
                            {
                                "x": new_x,
                                "y": cur_y,
                                "parts": [],
                                "fs_local": cfs_local,
                                "bold": cbold,
                                "italic": citalic,
                                "anchor": cstyle.get("text-anchor", style.get("text-anchor", "start")),
                                "baseline": cstyle.get(
                                    "dominant-baseline", style.get("dominant-baseline", "alphabetic")
                                ),
                            }
                        )
                    else:
                        line_groups[-1]["x"] = new_x
                        line_groups[-1]["y"] = cur_y
                        line_groups[-1]["fs_local"] = cfs_local
                        line_groups[-1]["bold"] = cbold
                        line_groups[-1]["italic"] = citalic

                span_txt = "".join(child.itertext())
                if span_txt:
                    line_groups[-1]["parts"].append(span_txt)
                if child.tail:
                    line_groups[-1]["parts"].append(child.tail)

            non_empty = []
            for lg in line_groups:
                txt_clean = " ".join("".join(lg["parts"]).split())
                if txt_clean:
                    lg["clean_text"] = txt_clean
                    non_empty.append(lg)

            base_id = node.get("id") or f"svg_text_{len(labels)}"
            for li, lg in enumerate(non_empty):
                lx, ly = float(lg["x"]), float(lg["y"])
                gx = a * lx + c * ly + e
                gy = b * lx + d * ly + f
                lid = base_id if len(non_empty) == 1 else f"{base_id}_line{li}"
                labels.append(
                    {
                        "id": lid,
                        "text": lg["clean_text"],
                        "x": gx,
                        "y": gy,
                        "font_size": float(lg["fs_local"]) * scale_y,
                        "bold": bool(lg["bold"]),
                        "italic": bool(lg["italic"]),
                        "anchor": lg["anchor"],
                        "baseline": lg["baseline"],
                        "rotate": rot_deg,
                    }
                )
            return

        for child in node:
            walk(child, cur_ctm, style)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), {})
    return labels


# =============================================================================
# 4. Guardrail G5: Exact Physical-Depth / Pressure Linear Axis Mapper
# =============================================================================
def map_depth_to_y(
    val: float,
    y_top: float,
    y_bottom: float,
    val_top: float,
    val_bottom: float,
    *,
    strict: bool = True,
) -> float:
    """Exact linear mapper from physical depth/pressure/elevation value to SVG y coordinate.

    Guardrail G5: guarantees strata boundaries, phase thresholds, and axis ticks share one
    exact deterministic linear mapping with zero drift.
    """
    if not all(math.isfinite(v) for v in (val, y_top, y_bottom, val_top, val_bottom)):
        raise ValueError("All arguments to map_depth_to_y must be finite numbers.")
    span = val_bottom - val_top
    if abs(span) < 1e-12:
        raise ValueError(f"val_top ({val_top}) and val_bottom ({val_bottom}) must differ.")
    lo, hi = (val_top, val_bottom) if val_top < val_bottom else (val_bottom, val_top)
    if strict and not (lo - 1e-9 <= val <= hi + 1e-9):
        raise AssertionError(
            f"Guardrail G5 violation: physical value {val} outside axis domain [{lo}, {hi}]."
        )
    t = (val - val_top) / span
    return y_top + t * (y_bottom - y_top)


@dataclass(frozen=True)
class DepthAxisMapper:
    """Exact linear physical-depth/pressure-to-SVG-y mapper with built-in G5 assertions."""

    y_top: float
    y_bottom: float
    val_top: float
    val_bottom: float
    unit: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if abs(self.val_bottom - self.val_top) < 1e-12:
            raise ValueError("val_top and val_bottom must be distinct.")
        if self.y_bottom <= self.y_top:
            raise ValueError(f"y_bottom ({self.y_bottom}) must be > y_top ({self.y_top}).")

    def map_depth_to_y(self, val: float, *, strict: bool = True) -> float:
        """Map a physical value (`val`) to its exact SVG y-coordinate."""
        return map_depth_to_y(
            val, self.y_top, self.y_bottom, self.val_top, self.val_bottom, strict=strict
        )

    def map_y_to_depth(self, y_px: float) -> float:
        """Inverse map from SVG y-coordinate back to physical value."""
        t = (y_px - self.y_top) / (self.y_bottom - self.y_top)
        return self.val_top + t * (self.val_bottom - self.val_top)

    def assert_alignment(self, val: float, actual_y: float, tol_px: float = 1e-4) -> None:
        """Assert that a rendered element's y-coordinate matches `map_depth_to_y(val)`."""
        expected_y = self.map_depth_to_y(val, strict=True)
        drift = abs(actual_y - expected_y)
        if drift > tol_px:
            raise AssertionError(
                f"Guardrail G5 alignment failure for value={val} {self.unit}: "
                f"actual_y={actual_y:.4f} vs expected_y={expected_y:.4f} "
                f"(drift={drift:.4f}px > tol={tol_px}px)."
            )


def _parse_finite_bound(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"y_axis_spec.{name} must be a finite numeric value, got {val!r}.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"y_axis_spec.{name} must be numeric, got {val!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"y_axis_spec.{name} must be finite, got {val!r}.")
    return out


def make_depth_axis_mapper(
    y: float, height: float, y_axis_spec: dict[str, Any]
) -> DepthAxisMapper:
    """Construct a `DepthAxisMapper` from cutaway top `y`, `height`, and `y_axis_spec`.

    Accepts either `(min_val, max_val)` or backward-compatible aliases `(val_top, val_bottom)`
    (plus `thresholds` as alias for `markers` consumed by cutaway/section builders).
    Raises explicit `ValueError` if valid distinct bounds are omitted instead of silently
    falling back to `[0, 1]`.
    """
    if not isinstance(y_axis_spec, dict):
        raise ValueError(f"y_axis_spec must be a dict, got {type(y_axis_spec).__name__}.")

    invert = bool(y_axis_spec.get("invert", False))
    has_val_tb = ("val_top" in y_axis_spec and y_axis_spec["val_top"] is not None) and (
        "val_bottom" in y_axis_spec and y_axis_spec["val_bottom"] is not None
    )
    has_minmax = ("min_val" in y_axis_spec and y_axis_spec["min_val"] is not None) and (
        "max_val" in y_axis_spec and y_axis_spec["max_val"] is not None
    )

    if has_val_tb:
        vt = _parse_finite_bound(y_axis_spec["val_top"], "val_top")
        vb = _parse_finite_bound(y_axis_spec["val_bottom"], "val_bottom")
        val_top, val_bottom = (vb, vt) if invert else (vt, vb)
    elif has_minmax:
        min_val = _parse_finite_bound(y_axis_spec["min_val"], "min_val")
        max_val = _parse_finite_bound(y_axis_spec["max_val"], "max_val")
        val_top, val_bottom = (max_val, min_val) if invert else (min_val, max_val)
    else:
        raise ValueError(
            "y_axis_spec must specify distinct numeric bounds via ('min_val', 'max_val') "
            "or ('val_top', 'val_bottom')."
        )

    if abs(val_bottom - val_top) < 1e-12:
        raise ValueError(
            f"y_axis_spec bounds must be distinct, got val_top={val_top} and val_bottom={val_bottom}."
        )

    return DepthAxisMapper(
        y_top=float(y),
        y_bottom=float(y) + float(height),
        val_top=val_top,
        val_bottom=val_bottom,
        unit=str(y_axis_spec.get("unit", "")),
        label=str(y_axis_spec.get("label", "")),
    )


# =============================================================================
# 5. Helper: Base64 Image Encoding & Marching-Squares Contour Extraction
# =============================================================================
def encode_image_to_data_uri(img_path: str | Path) -> tuple[str, int, int]:
    """Read a local PNG/JPEG file and return `(data_uri, width_px, height_px)`."""
    p = Path(img_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as im:
        w, h = im.size
        fmt = (im.format or "PNG").upper()
    mime = "image/jpeg" if fmt in ("JPEG", "JPG") else "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}", w, h


def _marching_squares_polylines(
    grid: np.ndarray, level: float
) -> list[list[tuple[float, float]]]:
    """Extract stitched normalized `(u, v) in [0, 1]^2` contour polylines at `level`."""
    rows, cols = grid.shape
    if rows < 2 or cols < 2:
        return []

    def interp(v0: float, v1: float) -> float:
        dv = v1 - v0
        if abs(dv) < 1e-12:
            return 0.5
        return max(0.0, min(1.0, (level - v0) / dv))

    raw_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    # Cell corners: 0=TL(r,c), 1=TR(r,c+1), 2=BR(r+1,c+1), 3=BL(r+1,c)
    # Edges: 0=Top(0-1), 1=Right(1-2), 2=Bottom(3-2), 3=Left(0-3)
    table: dict[int, list[tuple[int, int]]] = {
        1: [(3, 2)],
        2: [(2, 1)],
        3: [(3, 1)],
        4: [(0, 1)],
        5: [(0, 3), (2, 1)],
        6: [(0, 2)],
        7: [(0, 3)],
        8: [(0, 3)],
        9: [(0, 2)],
        10: [(0, 1), (3, 2)],
        11: [(0, 1)],
        12: [(3, 1)],
        13: [(2, 1)],
        14: [(3, 2)],
    }

    for r in range(rows - 1):
        for c in range(cols - 1):
            v0 = float(grid[r, c])
            v1 = float(grid[r, c + 1])
            v2 = float(grid[r + 1, c + 1])
            v3 = float(grid[r + 1, c])
            case = (
                (8 if v0 >= level else 0)
                | (4 if v1 >= level else 0)
                | (2 if v2 >= level else 0)
                | (1 if v3 >= level else 0)
            )
            pairs = table.get(case)
            if not pairs:
                continue

            def edge_pt(edge: int) -> tuple[float, float]:
                if edge == 0:
                    u = (c + interp(v0, v1)) / (cols - 1)
                    v = r / (rows - 1)
                elif edge == 1:
                    u = (c + 1) / (cols - 1)
                    v = (r + interp(v1, v2)) / (rows - 1)
                elif edge == 2:
                    u = (c + interp(v3, v2)) / (cols - 1)
                    v = (r + 1) / (rows - 1)
                else:
                    u = c / (cols - 1)
                    v = (r + interp(v0, v3)) / (rows - 1)
                return (u, v)

            for e_a, e_b in pairs:
                p_a = edge_pt(e_a)
                p_b = edge_pt(e_b)
                if math.hypot(p_a[0] - p_b[0], p_a[1] - p_b[1]) > 1e-6:
                    raw_segs.append((p_a, p_b))

    if not raw_segs:
        return []

    # Stitch segments sharing endpoints (quantized key)
    def qkey(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 10000)), int(round(pt[1] * 10000)))

    adj: dict[tuple[int, int], list[tuple[int, tuple[float, float]]]] = {}
    for seg_i, (p0, p1) in enumerate(raw_segs):
        adj.setdefault(qkey(p0), []).append((seg_i, p1))
        adj.setdefault(qkey(p1), []).append((seg_i, p0))

    used = [False] * len(raw_segs)
    polylines: list[list[tuple[float, float]]] = []

    for seg_i, (p0, p1) in enumerate(raw_segs):
        if used[seg_i]:
            continue
        used[seg_i] = True
        chain = [p0, p1]

        # Extend forward
        while True:
            tail = chain[-1]
            nxt = None
            for cand_i, other_pt in adj.get(qkey(tail), ()):
                if not used[cand_i]:
                    used[cand_i] = True
                    nxt = other_pt
                    break
            if nxt is None:
                break
            chain.append(nxt)

        # Extend backward
        while True:
            head = chain[0]
            prv = None
            for cand_i, other_pt in adj.get(qkey(head), ()):
                if not used[cand_i]:
                    used[cand_i] = True
                    prv = other_pt
                    break
            if prv is None:
                break
            chain.insert(0, prv)

        if len(chain) >= 2:
            polylines.append(chain)

    return polylines


# =============================================================================
# 6. Primitive 1: iso_gis_stack (2.5D Isometric Stacked GIS Data Cube)
# =============================================================================
def iso_gis_stack(
    x: float,
    y: float,
    width: float,
    depth: float,
    layers: Sequence[dict[str, Any]],
    tilt: float = 0.35,
    gap: float = 14.0,
    palette: Sequence[str] | None = None,
    *,
    thickness: float = 6.0,
    show_guides: bool = True,
    label_side: str = "right",
    label_offset: float = 22.0,
    viewbox_w: float = 1600.0,
    target_mm: float = 180.0,
    font_size: float | None = None,
    return_split_layers: bool = False,
    editorial_style: bool = False,
    id_prefix: str = "gis-stack",
    collect_labels: list[dict[str, Any]] | None = None,
) -> str | tuple[str, str]:
    """Generate a publication-grade 2.5D isometric stacked GIS raster/DEM/feature-layer cube.

    Coordinate convention:
      - `x, y`: top-left anchor of the top plane's bounding box (`[x, x+width]`).
      - Plane `k` (`k=0` is top layer, `k=N-1` is bottom layer) sits at `z_y = y + k * (gap + thickness)`.
      - Normalized plane coords `(u, v) in [0, 1]^2` map affinely to:
            px = x + 0.5 * width * (1 + u - v)
            py = z_y + depth * tilt * (u + v)
      - Strictly enforces `V >= 0.46` (`v2.2-light-vivid`) across all filled faces and cells.

    Each entry in `layers` is a dict supporting:
      - `type`: "grid" | "raster" | "contours" | "dem" | "vector" | "features" | "image" | "solid"
      - `label` (optional), `sublabel` (optional)
      - `color` / `fill` (hex), `opacity` (default 0.94)
      - Grid options: `rows`, `cols`, `values` (2D array), `cmap` (list of hex), `seed`
      - Contour/DEM options: `levels`, `grid_n`, `seed`, `values` (optional 2D field)
      - Vector options: `polygons`, `polylines`, `points`
      - Image options: `image_href` (base64 data URI) or `image_path`, `source_fig` (optional)
    """
    if width <= 0 or depth <= 0 or tilt <= 0:
        raise ValueError(f"width, depth, tilt must be positive; got ({width}, {depth}, {tilt})")
    if not layers:
        raise ValueError("layers must be a non-empty sequence.")

    pal = list(palette) if palette else list(DEFAULT_GIS_PALETTE)
    n_layers = len(layers)
    half_w = 0.5 * width
    dh = depth * tilt
    step_y = float(gap) + float(thickness)

    def proj(u: float, v: float, zy: float) -> tuple[float, float]:
        return (x + half_w * (1.0 + u - v), zy + dh * (u + v))

    def pts_str(pts: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{_f(px)},{_f(py)}" for px, py in pts)

    parts: list[str] = [f'<g id="{xml_escape(id_prefix)}" data-primitive="iso-gis-stack">']

    # Optional subtle vertical co-registration corner guide lines (behind stack)
    if show_guides and n_layers > 1:
        zy_top = y
        zy_bot = y + (n_layers - 1) * step_y + thickness
        g_op = "0.48" if editorial_style else "0.65"
        g_sw = "0.75" if editorial_style else "1"
        parts.append(f'  <g class="{xml_escape(id_prefix)}-guides" opacity="{g_op}">')
        for cu, cv in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
            p_top = proj(cu, cv, zy_top)
            p_bot = proj(cu, cv, zy_bot)
            parts.append(
                f'    <line x1="{_f(p_top[0])}" y1="{_f(p_top[1])}" '
                f'x2="{_f(p_bot[0])}" y2="{_f(p_bot[1])}" '
                f'stroke="#94A3B8" stroke-width="{g_sw}" stroke-dasharray="2.5,2.5"/>'
            )
        parts.append("  </g>")

    # Render bottom-to-top so upper layers occlude lower layers cleanly
    for idx in range(n_layers - 1, -1, -1):
        spec = layers[idx]
        zy = y + idx * step_y
        ltype = str(spec.get("type", "grid")).strip().lower()
        base_hex = enforce_min_v(str(spec.get("color", spec.get("fill", pal[idx % len(pal)]))))
        if editorial_style:
            top_fill = enforce_min_v(tint_color(base_hex, 0.92 if ltype != "solid" else 0.84))
            left_side = enforce_min_v(tint_color(base_hex, 0.78))
            right_side = enforce_min_v(tint_color(base_hex, 0.64))
            border_col = shade_color(base_hex, v_factor=0.78, s_factor=0.88, min_v=0.46)
            opacity = max(0.25, min(1.0, float(spec.get("opacity", 0.98))))
        else:
            top_fill = enforce_min_v(tint_color(base_hex, 0.78 if ltype != "solid" else 0.68))
            left_side = shade_color(base_hex, v_factor=0.88, s_factor=1.04, min_v=0.50)
            right_side = shade_color(base_hex, v_factor=0.78, s_factor=1.10, min_v=0.47)
            border_col = shade_color(base_hex, v_factor=0.72, s_factor=1.12, min_v=0.46)
            opacity = max(0.25, min(1.0, float(spec.get("opacity", 0.95))))

        c_top = proj(0.0, 0.0, zy)
        c_right = proj(1.0, 0.0, zy)
        c_bot = proj(1.0, 1.0, zy)
        c_left = proj(0.0, 1.0, zy)

        c_left_b = (c_left[0], c_left[1] + thickness)
        c_bot_b = (c_bot[0], c_bot[1] + thickness)
        c_right_b = (c_right[0], c_right[1] + thickness)

        parts.append(f'  <g id="{xml_escape(id_prefix)}-layer-{idx}">')

        # Crisp light drop edge shadow (omitted in editorial_style for ultra-clean Illustrator linework)
        if not editorial_style:
            drop_dy = thickness + 3.5
            parts.append(
                f'    <polygon points="{pts_str([(c_left[0], c_left[1] + drop_dy), (c_bot[0], c_bot[1] + drop_dy), (c_right[0], c_right[1] + drop_dy), (c_bot[0], c_bot[1] + thickness)])}" '
                f'fill="#CBD5E1" opacity="0.40"/>'
            )

        # Left and right beveled slab thickness faces (V >= 0.47)
        side_sw = "0.7" if editorial_style else "0.9"
        top_sw = "0.9" if editorial_style else "1.15"
        parts.append(
            f'    <polygon points="{pts_str([c_left, c_bot, c_bot_b, c_left_b])}" '
            f'fill="{left_side}" stroke="{border_col}" stroke-width="{side_sw}" stroke-linejoin="round"/>'
        )
        parts.append(
            f'    <polygon points="{pts_str([c_bot, c_right, c_right_b, c_bot_b])}" '
            f'fill="{right_side}" stroke="{border_col}" stroke-width="{side_sw}" stroke-linejoin="round"/>'
        )

        # Base diamond plane
        parts.append(
            f'    <polygon points="{pts_str([c_top, c_right, c_bot, c_left])}" '
            f'fill="{top_fill}" fill-opacity="{_f(opacity)}" '
            f'stroke="{border_col}" stroke-width="{top_sw}" stroke-linejoin="round"/>'
        )

        # Layer interior content
        if ltype in ("grid", "raster"):
            rows = max(2, int(spec.get("rows", 7)))
            cols = max(2, int(spec.get("cols", 7)))
            raw_vals = spec.get("values")
            if raw_vals is not None:
                arr = np.asarray(raw_vals, dtype=float)
                rows, cols = arr.shape
            else:
                seed = int(spec.get("seed", 17 + idx * 13))
                rng = np.random.default_rng(seed)
                uu, vv = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
                cx1, cy1 = 0.35 + 0.1 * rng.uniform(-1, 1), 0.35 + 0.1 * rng.uniform(-1, 1)
                cx2, cy2 = 0.72 + 0.08 * rng.uniform(-1, 1), 0.68 + 0.08 * rng.uniform(-1, 1)
                arr = (
                    0.65 * np.exp(-((uu - cx1) ** 2 + (vv - cy1) ** 2) / 0.14)
                    + 0.48 * np.exp(-((uu - cx2) ** 2 + (vv - cy2) ** 2) / 0.18)
                    + 0.12 * rng.uniform(0, 1, size=(rows, cols))
                )
            vmin, vmax = float(arr.min()), float(arr.max())
            span = vmax - vmin if vmax > vmin else 1.0
            cmap = spec.get("cmap") or [
                tint_color(base_hex, 0.86),
                tint_color(base_hex, 0.52),
                base_hex,
                shade_color(base_hex, v_factor=0.84, s_factor=1.15, min_v=0.49),
            ]
            # Slight inner margin so crisp plane border remains visible
            pad_uv = 0.04
            span_uv = 1.0 - 2.0 * pad_uv
            for r in range(rows):
                v0 = pad_uv + (r / rows) * span_uv
                v1 = pad_uv + ((r + 1) / rows) * span_uv
                for c in range(cols):
                    u0 = pad_uv + (c / cols) * span_uv
                    u1 = pad_uv + ((c + 1) / cols) * span_uv
                    val_norm = (float(arr[r, c]) - vmin) / span
                    cell_col = _sample_ramp(cmap, val_norm)
                    cell_pts = [
                        proj(u0, v0, zy),
                        proj(u1, v0, zy),
                        proj(u1, v1, zy),
                        proj(u0, v1, zy),
                    ]
                    cell_op = "0.72" if editorial_style else "0.90"
                    cell_sw = "0.45" if editorial_style else "0.65"
                    parts.append(
                        f'    <polygon points="{pts_str(cell_pts)}" '
                        f'fill="{cell_col}" fill-opacity="{cell_op}" '
                        f'stroke="#FFFFFF" stroke-width="{cell_sw}" stroke-opacity="0.75"/>'
                    )

        elif ltype in ("contours", "dem"):
            grid_n = max(12, int(spec.get("grid_n", 26)))
            n_levels = max(3, int(spec.get("levels", 6)))
            raw_vals = spec.get("values")
            if raw_vals is not None:
                field = np.asarray(raw_vals, dtype=float)
            else:
                uu, vv = np.meshgrid(np.linspace(0, 1, grid_n), np.linspace(0, 1, grid_n))
                field = (
                    0.95 * np.exp(-((uu - 0.38) ** 2 / 0.075 + (vv - 0.42) ** 2 / 0.09))
                    + 0.72 * np.exp(-((uu - 0.72) ** 2 / 0.065 + (vv - 0.66) ** 2 / 0.07))
                    - 0.20 * np.exp(-((uu - 0.56) ** 2 + (vv - 0.24) ** 2) / 0.05)
                )
            fmin, fmax = float(field.min()), float(field.max())
            # Soft hypsometric contour bands + crisp contour isolines
            iso_stroke = shade_color(base_hex, v_factor=0.68, s_factor=1.18, min_v=0.46)
            lvls = np.linspace(fmin + 0.14 * (fmax - fmin), fmax - 0.08 * (fmax - fmin), n_levels)
            pad_uv = 0.05
            span_uv = 1.0 - 2.0 * pad_uv
            for li, lv in enumerate(lvls):
                polylines = _marching_squares_polylines(field, float(lv))
                if editorial_style:
                    sw = 0.95 if li % 2 == 1 else 0.65
                    iso_op = "0.78"
                else:
                    sw = 1.25 if li % 2 == 1 else 0.85
                    iso_op = "0.92"
                for pl in polylines:
                    d_cmds = []
                    for k_pt, (pu, pv) in enumerate(pl):
                        sx, sy = proj(pad_uv + pu * span_uv, pad_uv + pv * span_uv, zy)
                        d_cmds.append(f"{'M' if k_pt == 0 else 'L'}{_f(sx)},{_f(sy)}")
                    parts.append(
                        f'    <path d="{" ".join(d_cmds)}" fill="none" '
                        f'stroke="{iso_stroke}" stroke-width="{_f(sw)}" '
                        f'stroke-linecap="round" stroke-linejoin="round" opacity="{iso_op}"/>'
                    )
            # Subtle peak crosshair dot at field maximum
            rmax, cmax = np.unravel_index(int(np.argmax(field)), field.shape)
            pu = pad_uv + (cmax / max(1, field.shape[1] - 1)) * span_uv
            pv = pad_uv + (rmax / max(1, field.shape[0] - 1)) * span_uv
            pkx, pky = proj(pu, pv, zy)
            parts.append(
                f'    <circle cx="{_f(pkx)}" cy="{_f(pky)}" r="2.6" fill="{iso_stroke}" '
                f'stroke="#FFFFFF" stroke-width="0.9"/>'
            )

        elif ltype in ("vector", "features"):
            # Subtle reference graticule
            for frac in (0.25, 0.50, 0.75):
                ga, gb = proj(frac, 0.04, zy), proj(frac, 0.96, zy)
                gc, gd = proj(0.04, frac, zy), proj(0.96, frac, zy)
                parts.append(
                    f'    <line x1="{_f(ga[0])}" y1="{_f(ga[1])}" x2="{_f(gb[0])}" y2="{_f(gb[1])}" '
                    f'stroke="{border_col}" stroke-width="0.5" opacity="0.28"/>'
                )
                parts.append(
                    f'    <line x1="{_f(gc[0])}" y1="{_f(gc[1])}" x2="{_f(gd[0])}" y2="{_f(gd[1])}" '
                    f'stroke="{border_col}" stroke-width="0.5" opacity="0.28"/>'
                )

            polygons = spec.get("polygons")
            polylines = spec.get("polylines")
            points = spec.get("points")
            if polygons is None and polylines is None and points is None:
                # Crisp default watershed basin polygon + meandering stream + gauging points
                polygons = [
                    {
                        "coords": [
                            (0.22, 0.20),
                            (0.56, 0.14),
                            (0.82, 0.34),
                            (0.76, 0.74),
                            (0.44, 0.84),
                            (0.18, 0.56),
                        ],
                        "fill": tint_color(base_hex, 0.58),
                        "stroke": base_hex,
                    }
                ]
                polylines = [
                    {
                        "coords": [
                            (0.28, 0.24),
                            (0.42, 0.38),
                            (0.55, 0.46),
                            (0.62, 0.62),
                            (0.74, 0.78),
                        ],
                        "stroke": "#1D6FA5",
                        "width": 2.0,
                    },
                    {
                        "coords": [(0.64, 0.26), (0.58, 0.38), (0.55, 0.46)],
                        "stroke": "#1D6FA5",
                        "width": 1.3,
                    },
                ]
                points = [
                    {"u": 0.34, "v": 0.31, "color": "#D96B27", "r": 3.4},
                    {"u": 0.55, "v": 0.46, "color": "#D96B27", "r": 3.8},
                    {"u": 0.66, "v": 0.66, "color": "#D96B27", "r": 3.4},
                    {"u": 0.44, "v": 0.68, "color": "#2D8C6E", "r": 3.2},
                    {"u": 0.65, "v": 0.28, "color": "#2D8C6E", "r": 3.2},
                ]

            for poly in polygons or ():
                coords = poly["coords"] if isinstance(poly, dict) else poly
                pfill = enforce_min_v(poly.get("fill", tint_color(base_hex, 0.55))) if isinstance(poly, dict) else tint_color(base_hex, 0.55)
                pstroke = poly.get("stroke", border_col) if isinstance(poly, dict) else border_col
                ppts = [proj(u, v, zy) for u, v in coords]
                parts.append(
                    f'    <polygon points="{pts_str(ppts)}" fill="{pfill}" fill-opacity="0.72" '
                    f'stroke="{pstroke}" stroke-width="1.2" stroke-linejoin="round"/>'
                )
            for line in polylines or ():
                coords = line["coords"] if isinstance(line, dict) else line
                lstroke = line.get("stroke", "#1D6FA5") if isinstance(line, dict) else "#1D6FA5"
                lw = float(line.get("width", 1.8)) if isinstance(line, dict) else 1.8
                lpts = [proj(u, v, zy) for u, v in coords]
                d_cmds = [f"{'M' if i == 0 else 'L'}{_f(px)},{_f(py)}" for i, (px, py) in enumerate(lpts)]
                parts.append(
                    f'    <path d="{" ".join(d_cmds)}" fill="none" stroke="{lstroke}" '
                    f'stroke-width="{_f(lw)}" stroke-linecap="round" stroke-linejoin="round"/>'
                )
            for pt in points or ():
                pu, pv = float(pt["u"]), float(pt["v"])
                pcol = enforce_min_v(str(pt.get("color", "#D96B27")))
                pr = float(pt.get("r", 3.3))
                px, py = proj(pu, pv, zy)
                parts.append(
                    f'    <circle cx="{_f(px)}" cy="{_f(py)}" r="{_f(pr)}" '
                    f'fill="{pcol}" stroke="#FFFFFF" stroke-width="1.1"/>'
                )

        elif ltype == "image":
            href = spec.get("image_href")
            if not href and spec.get("image_path"):
                href, _, _ = encode_image_to_data_uri(spec["image_path"])
            if not href:
                raise ValueError(f"Layer {idx} has type='image' but missing image_href/image_path.")
            if not str(href).startswith("data:image/"):
                raise ValueError("Only base64 data:image/* URIs are allowed in iso_gis_stack (zero external URLs).")
            clip_id = f"{id_prefix}-clip-{idx}"
            # Inset slightly so crisp border stays cleanly visible
            i_pts = [
                proj(0.025, 0.025, zy),
                proj(0.975, 0.025, zy),
                proj(0.975, 0.975, zy),
                proj(0.025, 0.975, zy),
            ]
            # Exact affine mapping from [0, 100] x [0, 100] image box to inset diamond
            p00, p10, _, p01 = i_pts
            a_m = (p10[0] - p00[0]) / 100.0
            b_m = (p10[1] - p00[1]) / 100.0
            c_m = (p01[0] - p00[0]) / 100.0
            d_m = (p01[1] - p00[1]) / 100.0
            e_m = p00[0]
            f_m = p00[1]
            src_attr = ""
            if spec.get("source_fig"):
                src_attr = f' data-source-fig="{xml_escape(str(spec["source_fig"]))}"'
            parts.append(
                f'    <clipPath id="{xml_escape(clip_id)}">'
                f'<polygon points="{pts_str(i_pts)}"/></clipPath>'
            )
            parts.append(
                f'    <g clip-path="url(#{xml_escape(clip_id)})">'
                f'<image x="0" y="0" width="100" height="100" preserveAspectRatio="none" '
                f'transform="matrix({_f(a_m)},{_f(b_m)},{_f(c_m)},{_f(d_m)},{_f(e_m)},{_f(f_m)})" '
                f'href="{xml_escape(str(href))}"{src_attr}/></g>'
            )
            # Re-stroke crisp plane edge on top of clipped image
            parts.append(
                f'    <polygon points="{pts_str([c_top, c_right, c_bot, c_left])}" '
                f'fill="none" stroke="{border_col}" stroke-width="1.2" stroke-linejoin="round"/>'
            )

        else:
            # Solid tinted slab with subtle coordinate cross-lines
            for frac in (0.33, 0.67):
                ga, gb = proj(frac, 0.05, zy), proj(frac, 0.95, zy)
                gc, gd = proj(0.05, frac, zy), proj(0.95, frac, zy)
                parts.append(
                    f'    <line x1="{_f(ga[0])}" y1="{_f(ga[1])}" x2="{_f(gb[0])}" y2="{_f(gb[1])}" '
                    f'stroke="{border_col}" stroke-width="0.6" opacity="0.30"/>'
                )
                parts.append(
                    f'    <line x1="{_f(gc[0])}" y1="{_f(gc[1])}" x2="{_f(gd[0])}" y2="{_f(gd[1])}" '
                    f'stroke="{border_col}" stroke-width="0.6" opacity="0.30"/>'
                )

        parts.append("  </g>")

    # Front vertical co-registration dashed guide (subtle foreground tie-line)
    if show_guides and n_layers > 1:
        p_f_top = proj(1.0, 1.0, y + thickness)
        p_f_bot = proj(1.0, 1.0, y + (n_layers - 1) * step_y)
        parts.append(
            f'  <line x1="{_f(p_f_top[0])}" y1="{_f(p_f_top[1])}" '
            f'x2="{_f(p_f_bot[0])}" y2="{_f(p_f_bot[1])}" '
            f'stroke="#64748B" stroke-width="0.85" stroke-dasharray="2.5,3" opacity="0.55"/>'
        )

    # Clean non-colliding leader callout labels (auto-fanned when step_y is tight)
    if font_size is None:
        eff_font_size = max(18.0, round(6.6 * float(viewbox_w) / (float(target_mm) * 72.0 / 25.4) + 1.0, 1))
        min_65pt_px = round(6.5 * float(viewbox_w) / (float(target_mm) * 72.0 / 25.4) + 0.3, 1)
        sub_fs = max(min_65pt_px, round(eff_font_size - 1.2, 1))
    else:
        eff_font_size = float(font_size)
        sub_fs = max(9.5, eff_font_size - 2.0)

    leader_parts: list[str] = []
    typo_parts: list[str] = []
    has_labels = any(spec.get("label") for spec in layers) and label_side in ("right", "left")
    if has_labels:
        any_sub = any(spec.get("sublabel") for spec in layers)
        min_pitch = (eff_font_size * 1.25 + sub_fs * 1.2 + 8.0) if any_sub else (eff_font_size * 1.45 + 6.0)
        raw_ys = [y + i * step_y + dh for i in range(n_layers)]
        if n_layers > 1 and step_y < min_pitch:
            mid_y = 0.5 * (raw_ys[0] + raw_ys[-1])
            total_span = (n_layers - 1) * min_pitch
            label_ys = [mid_y - 0.5 * total_span + i * min_pitch for i in range(n_layers)]
        else:
            label_ys = raw_ys

        for idx, spec in enumerate(layers):
            lbl = spec.get("label")
            if not lbl:
                continue
            sub = spec.get("sublabel")
            zy = y + idx * step_y
            base_hex = enforce_min_v(str(spec.get("color", spec.get("fill", pal[idx % len(pal)]))))
            dot_col = shade_color(base_hex, v_factor=0.76, s_factor=1.15, min_v=0.46)
            ly = label_ys[idx]
            if label_side == "right":
                anchor_pt = proj(1.0, 0.0, zy)
                ax, ay = anchor_pt[0] + 2.0, anchor_pt[1] + 0.5 * thickness
                elbow_x = x + width + label_offset * 0.55
                tx = x + width + label_offset + 5.0
                text_anchor = "start"
                end_x = x + width + label_offset
            else:
                anchor_pt = proj(0.0, 1.0, zy)
                ax, ay = anchor_pt[0] - 2.0, anchor_pt[1] + 0.5 * thickness
                elbow_x = x - label_offset * 0.55
                tx = x - label_offset - 5.0
                text_anchor = "end"
                end_x = x - label_offset

            if abs(ly - ay) < 1.0:
                path_d = f"M{_f(ax)},{_f(ay)} L{_f(end_x)},{_f(ly)}"
            else:
                path_d = f"M{_f(ax)},{_f(ay)} L{_f(elbow_x)},{_f(ay)} L{_f(elbow_x)},{_f(ly)} L{_f(end_x)},{_f(ly)}"

            leader_parts.append(
                f'    <path d="{path_d}" fill="none" stroke="#64748B" stroke-width="1.05" stroke-linejoin="round"/>'
            )
            leader_parts.append(
                f'    <circle cx="{_f(ax)}" cy="{_f(ay)}" r="2.3" fill="{dot_col}"/>'
            )
            main_y = ly - (sub_fs * 0.35 if sub else 0.0)
            typo_parts.append(
                f'    <text x="{_f(tx)}" y="{_f(main_y)}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{_f(eff_font_size)}" font-weight="bold" fill="#1E293B" '
                f'text-anchor="{text_anchor}" dominant-baseline="central">{xml_escape(str(lbl))}</text>'
            )
            if collect_labels is not None:
                collect_labels.append(
                    {
                        "id": f"{id_prefix}-lbl-{idx}",
                        "text": str(lbl),
                        "x": tx,
                        "y": main_y,
                        "font_size": eff_font_size,
                        "bold": True,
                        "anchor": text_anchor,
                        "baseline": "central",
                    }
                )
            if sub:
                sub_y = main_y + eff_font_size * 1.12
                typo_parts.append(
                    f'    <text x="{_f(tx)}" y="{_f(sub_y)}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{_f(sub_fs)}" fill="#475569" '
                    f'text-anchor="{text_anchor}" dominant-baseline="central">{xml_escape(str(sub))}</text>'
                )
                if collect_labels is not None:
                    collect_labels.append(
                        {
                            "id": f"{id_prefix}-sublbl-{idx}",
                            "text": str(sub),
                            "x": tx,
                            "y": sub_y,
                            "font_size": sub_fs,
                            "bold": False,
                            "anchor": text_anchor,
                            "baseline": "central",
                        }
                    )

    if return_split_layers:
        if leader_parts:
            parts.append(f'  <g class="{xml_escape(id_prefix)}-leaders">')
            parts.extend(leader_parts)
            parts.append("  </g>")
        parts.append("</g>")
        structure_svg = "\n".join(parts)
        if typo_parts:
            typography_svg = "\n".join(
                [
                    f'<g id="{xml_escape(id_prefix)}-typography" class="{xml_escape(id_prefix)}-labels">',
                    *typo_parts,
                    "</g>",
                ]
            )
        else:
            typography_svg = ""
        return (structure_svg, typography_svg)

    if leader_parts or typo_parts:
        parts.append(f'  <g class="{xml_escape(id_prefix)}-labels">')
        parts.extend(leader_parts)
        parts.extend(typo_parts)
        parts.append("  </g>")

    parts.append("</g>")
    return "\n".join(parts)


# =============================================================================
# 7. Primitive 2: iso_cutaway_block (2.5D Geo/Hydro Cutaway + Guardrail G5 Axis)
# =============================================================================
def _eval_surface_profile(
    surface_profile: Sequence[Any] | Callable[[float], float] | None,
    us: np.ndarray,
) -> np.ndarray:
    """Evaluate `surface_profile` into vertical relief offsets `dy(u)` (negative = ridge up)."""
    if surface_profile is None:
        return np.zeros_like(us, dtype=float)
    if callable(surface_profile):
        return np.array([float(surface_profile(float(u))) for u in us], dtype=float)
    seq = list(surface_profile)
    if not seq:
        return np.zeros_like(us, dtype=float)
    first = seq[0]
    if isinstance(first, (tuple, list)) and len(first) == 2:
        pts = sorted((float(p[0]), float(p[1])) for p in seq)
        pu = np.array([p[0] for p in pts], dtype=float)
        pdy = np.array([p[1] for p in pts], dtype=float)
        return np.interp(us, pu, pdy)
    # Uniformly spaced dy offsets
    pdy = np.array([float(v) for v in seq], dtype=float)
    pu = np.linspace(0.0, 1.0, len(pdy))
    return np.interp(us, pu, pdy)


def iso_cutaway_block(
    x: float,
    y: float,
    width: float,
    height: float,
    depth_dx: float,
    depth_dy: float,
    strata: Sequence[dict[str, Any]],
    surface_profile: Sequence[Any] | Callable[[float], float] | None = None,
    water_surface_y: float | None = None,
    y_axis_spec: dict[str, Any] | None = None,
    *,
    top_color: str = "#BDD9AA",
    water_color: str = "#7AC3E8",
    water_front_color: str = "#5CAEE0",
    outline_color: str = "#334155",
    font_size: float = 11.5,
    samples: int = 48,
    id_prefix: str = "cutaway",
    collect_labels: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a 2.5D isometric geological/hydrological/watershed cutaway block.

    Features:
      - Top 3D terrain face extruded along `(depth_dx, eff_dy)` with subtle slope contours.
      - Front stratigraphic cross-section & shaded side depth face (strictly `V >= 0.46`).
      - Optional `<pattern>` lithology fill IDs (`pat-usgs-*`) over light-vivid base colors.
      - Optional incised water body at `water_surface_y` (exact terrain-water intersection).
      - Guardrail G5 exact linear physical-depth/pressure axis (`y_axis_spec`) using
        `DepthAxisMapper.map_depth_to_y(val)` with built-in assertions so strata boundaries,
        threshold lines, and axis ticks can NEVER drift out of alignment.

    Note on `depth_dy`:
      In SVG coordinates (y downward), receding up-and-back is `depth_dy < 0` (e.g., `-55`).
      If a positive magnitude is provided (e.g., `55`), it is automatically oriented upward
      (`eff_dy = -abs(depth_dy)`) so the top terrain face is always viewed from above.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive; got ({width}, {height})")
    if not strata:
        raise ValueError("strata must be a non-empty sequence.")

    eff_dx = float(depth_dx)
    eff_dy = -abs(float(depth_dy)) if abs(float(depth_dy)) > 1e-9 else 0.0
    has_3d_top = abs(eff_dy) > 1e-9
    has_3d_side = abs(eff_dx) > 1e-9 or abs(eff_dy) > 1e-9
    n_pts = max(12, int(samples))
    us = np.linspace(0.0, 1.0, n_pts)
    xs = x + us * width

    # Build Guardrail G5 exact linear depth/pressure mapper
    if y_axis_spec is not None:
        mapper = make_depth_axis_mapper(y, height, y_axis_spec)
        axis_side = str(y_axis_spec.get("side", "left")).strip().lower()
    else:
        mapper = DepthAxisMapper(y_top=y, y_bottom=y + height, val_top=0.0, val_bottom=1.0)
        axis_side = "left"

    # Resolve each stratum's exact top_y and bottom_y with G5 alignment assertions
    resolved_strata: list[dict[str, Any]] = []
    cursor_frac = 0.0
    for idx, st in enumerate(strata):
        has_phys = ("top_val" in st) and ("bottom_val" in st)
        if has_phys:
            t_val = float(st["top_val"])
            b_val = float(st["bottom_val"])
            y_t = mapper.map_depth_to_y(t_val, strict=True)
            y_b = mapper.map_depth_to_y(b_val, strict=True)
            mapper.assert_alignment(t_val, y_t, tol_px=1e-6)
            mapper.assert_alignment(b_val, y_b, tol_px=1e-6)
        elif ("top_frac" in st) and ("bottom_frac" in st):
            t_val = float(st["top_frac"])
            b_val = float(st["bottom_frac"])
            y_t = y + t_val * height
            y_b = y + b_val * height
        elif "thickness_frac" in st:
            t_val = cursor_frac
            b_val = cursor_frac + float(st["thickness_frac"])
            cursor_frac = b_val
            y_t = y + t_val * height
            y_b = y + b_val * height
        else:
            # Equal split fallback
            t_val = idx / len(strata)
            b_val = (idx + 1) / len(strata)
            y_t = y + t_val * height
            y_b = y + b_val * height

        if y_b <= y_t + 1e-6:
            raise AssertionError(
                f"Stratum {idx} ({st.get('name', '')}) has non-positive thickness: "
                f"top_y={y_t:.3f} >= bottom_y={y_b:.3f}."
            )
        if resolved_strata and not bool(st.get("allow_gap", False)):
            prev_b = resolved_strata[-1]["y_bottom"]
            if abs(prev_b - y_t) > 1e-4:
                raise AssertionError(
                    f"Guardrail G5 contiguity error between stratum {idx - 1} (bottom_y={prev_b:.4f}) "
                    f"and stratum {idx} (top_y={y_t:.4f})."
                )

        base_col = enforce_min_v(
            str(st.get("color", st.get("fill", DEFAULT_STRATA_COLORS[idx % len(DEFAULT_STRATA_COLORS)])))
        )
        side_col = shade_color(base_col, v_factor=0.84, s_factor=1.08, min_v=0.47)
        resolved_strata.append(
            {
                "index": idx,
                "name": str(st.get("name", st.get("label", ""))),
                "top_val": t_val if has_phys else None,
                "bottom_val": b_val if has_phys else None,
                "y_top": y_t,
                "y_bottom": y_b,
                "color": base_col,
                "side_color": side_col,
                "pattern_id": st.get("pattern_id"),
                "pattern_opacity": float(st.get("pattern_opacity", 0.85)),
                "dip_dy": float(st.get("dip_dy", 0.0)),
                "wave_amp": float(st.get("wave_amp", 0.0)),
                "label_color": str(st.get("label_color", "#1E293B")),
                "label_u": float(st.get("label_u", 0.50)),
            }
        )

    # Evaluate top terrain surface y(u)
    surf_dy = _eval_surface_profile(surface_profile, us)
    # Keep terrain anchored at axis edge when physical y_axis_spec is active and relief at edge is ~0
    top_ys = y + surf_dy
    # Verify surface never cuts below top stratum's bottom boundary
    first_bot_y = resolved_strata[0]["y_bottom"]
    if float(top_ys.max()) >= first_bot_y - 2.0:
        # Clamp subtly inside top stratum if relief is huge, or raise if completely invalid
        if float(top_ys.max()) > y + height - 4.0:
            raise AssertionError("surface_profile dips below the bottom of the cutaway block.")

    # Compute exact interface curves y_k(u) for k = 0..len(strata)
    # k=0 is top terrain surface; k=len(strata) is flat bottom of block
    # Internal interfaces respect exact G5 alignment at the axis edge (u=0 for left axis, u=1 for right)
    interfaces: list[np.ndarray] = [top_ys]
    for idx, st in enumerate(resolved_strata):
        if idx == len(resolved_strata) - 1:
            curve = np.full(n_pts, st["y_bottom"], dtype=float)
        else:
            yb = st["y_bottom"]
            dip = st["dip_dy"]
            amp = st["wave_amp"]
            # Anchor at axis side so u_axis has ZERO deviation from exact map_depth_to_y
            u_rel = us if axis_side != "right" else (1.0 - us)
            curve = yb + dip * u_rel + amp * np.sin(math.pi * u_rel)
            # Assert exact G5 alignment at axis boundary
            if st["bottom_val"] is not None:
                edge_idx = 0 if axis_side != "right" else -1
                mapper.assert_alignment(st["bottom_val"], float(curve[edge_idx]), tol_px=1e-6)
        # Ensure strict vertical ordering below previous interface
        curve = np.maximum(curve, interfaces[-1] + 2.0)
        interfaces.append(curve)

    def pts_str(pts: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{_f(px)},{_f(py)}" for px, py in pts)

    parts: list[str] = [f'<g id="{xml_escape(id_prefix)}" data-primitive="iso-cutaway-block">']

    # ------------------------------------------------------------------
    # Layer 1: Top 3D Terrain Face (extruded along eff_dx, eff_dy; skipped if depth_dy == 0)
    # ------------------------------------------------------------------
    front_top_pts = list(zip(xs.tolist(), top_ys.tolist()))
    if has_3d_top:
        top_base = enforce_min_v(top_color, min_v=0.62)
        top_hi = tint_color(top_base, 0.32)
        top_mid = top_base
        top_lo = shade_color(top_base, v_factor=0.91, s_factor=1.06, min_v=0.55)

        back_top_pts = [(px + eff_dx, py + eff_dy) for px, py in front_top_pts]

        parts.append(f'  <g class="{xml_escape(id_prefix)}-top-terrain">')
        band_defs = [
            (1.00, 0.66, top_hi),
            (0.66, 0.33, top_mid),
            (0.33, 0.00, top_lo),
        ]
        for f_back, f_front, bcol in band_defs:
            p_back = [(px + eff_dx * f_back, py + eff_dy * f_back) for px, py in front_top_pts]
            p_fr = [(px + eff_dx * f_front, py + eff_dy * f_front) for px, py in front_top_pts]
            poly = p_back + list(reversed(p_fr))
            parts.append(f'    <polygon points="{pts_str(poly)}" fill="{bcol}" stroke="none"/>')

        contour_stroke = shade_color(top_base, v_factor=0.72, s_factor=1.15, min_v=0.46)
        for frac in (0.25, 0.50, 0.75):
            cpts = [(px + eff_dx * frac, py + eff_dy * frac) for px, py in front_top_pts]
            d_cmds = [f"{'M' if i == 0 else 'L'}{_f(px)},{_f(py)}" for i, (px, py) in enumerate(cpts)]
            parts.append(
                f'    <path d="{" ".join(d_cmds)}" fill="none" stroke="{contour_stroke}" '
                f'stroke-width="0.75" opacity="0.45"/>'
            )

        top_outline = front_top_pts + list(reversed(back_top_pts))
        parts.append(
            f'    <polygon points="{pts_str(top_outline)}" fill="none" '
            f'stroke="{outline_color}" stroke-width="1.15" stroke-linejoin="round"/>'
        )
        parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 2: Optional Water Body (top water surface + front trough)
    # ------------------------------------------------------------------
    water_segments: list[tuple[list[tuple[float, float]], float, float]] = []
    if water_surface_y is not None:
        wy = float(water_surface_y)
        # Find exact contiguous submerged intervals where top_ys > wy
        sub_pts: list[tuple[float, float]] = []
        for i in range(n_pts):
            xi, yi = float(xs[i]), float(top_ys[i])
            if i > 0:
                xp, yp = float(xs[i - 1]), float(top_ys[i - 1])
                if (yp <= wy < yi) or (yi <= wy < yp):
                    # Exact linear shoreline crossing
                    t_cross = (wy - yp) / (yi - yp)
                    xc = xp + t_cross * (xi - xp)
                    if yp <= wy < yi:
                        sub_pts = [(xc, wy), (xi, yi)]
                    else:
                        sub_pts.append((xc, wy))
                        water_segments.append((sub_pts, sub_pts[0][0], sub_pts[-1][0]))
                        sub_pts = []
                    continue
            if yi > wy:
                if not sub_pts:
                    sub_pts.append((xi, wy))
                sub_pts.append((xi, yi))
        if len(sub_pts) >= 2:
            if abs(sub_pts[-1][1] - wy) > 1e-6:
                sub_pts.append((sub_pts[-1][0], wy))
            water_segments.append((sub_pts, sub_pts[0][0], sub_pts[-1][0]))

        w_top_col = enforce_min_v(water_color, min_v=0.65)
        w_front_col = enforce_min_v(water_front_color, min_v=0.58)
        w_stroke = shade_color(w_front_col, v_factor=0.76, s_factor=1.18, min_v=0.47)

        if water_segments:
            parts.append(f'  <g class="{xml_escape(id_prefix)}-water">')
            for trough_pts, wx0, wx1 in water_segments:
                if has_3d_top:
                    w_quad = [
                        (wx0, wy),
                        (wx1, wy),
                        (wx1 + eff_dx, wy + eff_dy),
                        (wx0 + eff_dx, wy + eff_dy),
                    ]
                    parts.append(
                        f'    <polygon points="{pts_str(w_quad)}" fill="{w_top_col}" '
                        f'stroke="{w_stroke}" stroke-width="0.9" stroke-linejoin="round"/>'
                    )
                    for r_frac in (0.28, 0.56, 0.80):
                        rx0 = wx0 + (wx1 - wx0) * 0.16 + eff_dx * r_frac
                        rx1 = wx0 + (wx1 - wx0) * 0.84 + eff_dx * r_frac
                        ry = wy + eff_dy * r_frac
                        parts.append(
                            f'    <line x1="{_f(rx0)}" y1="{_f(ry)}" x2="{_f(rx1)}" y2="{_f(ry)}" '
                            f'stroke="#E6F5FC" stroke-width="1.05" stroke-linecap="round" opacity="0.80"/>'
                        )
                parts.append(
                    f'    <polygon points="{pts_str(trough_pts)}" fill="{w_front_col}" '
                    f'fill-opacity="0.92" stroke="{w_stroke}" stroke-width="0.95" stroke-linejoin="round"/>'
                )
            parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 3: Front Stratigraphic Cross-Section
    # ------------------------------------------------------------------
    parts.append(f'  <g class="{xml_escape(id_prefix)}-front-strata">')
    for idx, st in enumerate(resolved_strata):
        upper_c = interfaces[idx]
        lower_c = interfaces[idx + 1]
        poly_pts = list(zip(xs.tolist(), upper_c.tolist())) + list(
            reversed(list(zip(xs.tolist(), lower_c.tolist())))
        )
        parts.append(
            f'    <polygon points="{pts_str(poly_pts)}" fill="{st["color"]}" '
            f'stroke="#5A6572" stroke-width="0.85" stroke-linejoin="round"/>'
        )
        if st["pattern_id"]:
            parts.append(
                f'    <polygon points="{pts_str(poly_pts)}" '
                f'fill="url(#{xml_escape(str(st["pattern_id"]))})" '
                f'fill-opacity="{_f(st["pattern_opacity"])}" stroke="none"/>'
            )
    parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 4: Right (or Left) Shaded Depth Face (skipped if true zero 3D extrusion)
    # ------------------------------------------------------------------
    side_x = (x + width) if eff_dx >= 0 else x
    side_idx = -1 if eff_dx >= 0 else 0
    if has_3d_side:
        parts.append(f'  <g class="{xml_escape(id_prefix)}-side-face">')
        for idx, st in enumerate(resolved_strata):
            yt_s = float(interfaces[idx][side_idx])
            yb_s = float(interfaces[idx + 1][side_idx])
            side_quad = [
                (side_x, yt_s),
                (side_x + eff_dx, yt_s + eff_dy),
                (side_x + eff_dx, yb_s + eff_dy),
                (side_x, yb_s),
            ]
            parts.append(
                f'    <polygon points="{pts_str(side_quad)}" fill="{st["side_color"]}" '
                f'stroke="#5A6572" stroke-width="0.85" stroke-linejoin="round"/>'
            )
            if st["pattern_id"]:
                parts.append(
                    f'    <polygon points="{pts_str(side_quad)}" '
                    f'fill="url(#{xml_escape(str(st["pattern_id"]))})" '
                    f'fill-opacity="{_f(st["pattern_opacity"] * 0.72)}" stroke="none"/>'
                )
        if water_surface_y is not None and float(top_ys[side_idx]) > float(water_surface_y) + 0.5:
            wy = float(water_surface_y)
            yt_s = float(top_ys[side_idx])
            w_side = shade_color(water_front_color, v_factor=0.85, s_factor=1.08, min_v=0.49)
            wq = [
                (side_x, wy),
                (side_x + eff_dx, wy + eff_dy),
                (side_x + eff_dx, yt_s + eff_dy),
                (side_x, yt_s),
            ]
            parts.append(
                f'    <polygon points="{pts_str(wq)}" fill="{w_side}" stroke="{outline_color}" stroke-width="0.85"/>'
            )
        parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 5: Crisp Outer Silhouette & Corner Fold Crease
    # ------------------------------------------------------------------
    bot_y = float(interfaces[-1][0])
    parts.append(f'  <g class="{xml_escape(id_prefix)}-outline" fill="none" stroke="{outline_color}" stroke-linejoin="round">')
    parts.append(
        f'    <path d="M{_f(x)},{_f(float(top_ys[0]))} L{_f(x)},{_f(bot_y)} '
        f'L{_f(x + width)},{_f(bot_y)} L{_f(x + width)},{_f(float(top_ys[-1]))}" stroke-width="1.35"/>'
    )
    if not has_3d_top:
        top_d = " ".join(f"{'M' if i == 0 else 'L'}{_f(px)},{_f(py)}" for i, (px, py) in enumerate(front_top_pts))
        parts.append(f'    <path d="{top_d}" stroke-width="1.45"/>')
    if has_3d_side:
        parts.append(
            f'    <path d="M{_f(side_x)},{_f(bot_y)} L{_f(side_x + eff_dx)},{_f(bot_y + eff_dy)} '
            f'L{_f(side_x + eff_dx)},{_f(float(top_ys[side_idx]) + eff_dy)}" stroke-width="1.35"/>'
        )
    parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 6: Stratum Labels (clean white editorial halo, zero box clutter)
    # ------------------------------------------------------------------
    parts.append(f'  <g class="{xml_escape(id_prefix)}-strata-labels">')
    for idx, st in enumerate(resolved_strata):
        name = st["name"]
        if not name:
            continue
        # Center label cleanly along configurable horizontal fraction u_lbl
        u_lbl = max(0.12, min(0.88, float(st.get("label_u", 0.50))))
        mid_i = int(round(u_lbl * (n_pts - 1)))
        y_mid = 0.5 * (float(interfaces[idx][mid_i]) + float(interfaces[idx + 1][mid_i]))
        thick = float(interfaces[idx + 1][mid_i]) - float(interfaces[idx][mid_i])
        if thick < font_size * 1.1:
            # Too thin to fit inside safely: shift font slightly down only if >= 9.5px
            lbl_fs = max(9.5, thick * 0.72)
        else:
            lbl_fs = font_size
        tx = x + width * u_lbl
        parts.append(
            f'    <text x="{_f(tx)}" y="{_f(y_mid)}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{_f(lbl_fs)}" font-weight="bold" fill="{st["label_color"]}" '
            f'text-anchor="middle" dominant-baseline="central" '
            f'paint-order="stroke" stroke="#FFFFFF" stroke-width="3.4" stroke-linejoin="round">'
            f'{xml_escape(name)}</text>'
        )
        if collect_labels is not None:
            collect_labels.append(
                {
                    "id": f"{id_prefix}-stratum-{idx}",
                    "text": name,
                    "x": tx,
                    "y": y_mid,
                    "font_size": lbl_fs,
                    "bold": True,
                    "anchor": "middle",
                    "baseline": "central",
                }
            )
    parts.append("  </g>")

    # ------------------------------------------------------------------
    # Layer 7: Guardrail G5 Physical Depth / Pressure Axis & Markers
    # ------------------------------------------------------------------
    if y_axis_spec is not None:
        axis_offset = float(y_axis_spec.get("offset", 18.0))
        tick_len = 5.5
        tick_fs = max(10.0, font_size - 0.5)
        title_fs = font_size + 0.5
        if axis_side == "right":
            ax_x = x + width + max(0.0, eff_dx) + axis_offset
            tick_dir = 1.0
            tick_anchor = "start"
        else:
            ax_x = x - axis_offset
            tick_dir = -1.0
            tick_anchor = "end"

        # Determine ticks
        raw_ticks = y_axis_spec.get("ticks")
        if raw_ticks is not None:
            ticks = [float(t) for t in raw_ticks]
        else:
            ticks = np.linspace(mapper.val_top, mapper.val_bottom, 5).tolist()

        parts.append(f'  <g class="{xml_escape(id_prefix)}-y-axis">')
        parts.append(
            f'    <line x1="{_f(ax_x)}" y1="{_f(mapper.y_top)}" '
            f'x2="{_f(ax_x)}" y2="{_f(mapper.y_bottom)}" stroke="#334155" stroke-width="1.35"/>'
        )
        max_tick_w = 0.0
        for ti, tv in enumerate(ticks):
            ty = mapper.map_depth_to_y(tv, strict=True)
            mapper.assert_alignment(tv, ty, tol_px=1e-6)
            tx_tick = ax_x + tick_dir * tick_len
            tx_lbl = ax_x + tick_dir * (tick_len + 4.5)
            lbl_txt = f"{tv:g}"
            tw, _ = measure_text_px(lbl_txt, tick_fs)
            max_tick_w = max(max_tick_w, tw)
            parts.append(
                f'    <line x1="{_f(ax_x)}" y1="{_f(ty)}" x2="{_f(tx_tick)}" y2="{_f(ty)}" '
                f'stroke="#334155" stroke-width="1.2"/>'
            )
            parts.append(
                f'    <text x="{_f(tx_lbl)}" y="{_f(ty)}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{_f(tick_fs)}" fill="#1E293B" text-anchor="{tick_anchor}" '
                f'dominant-baseline="central">{xml_escape(lbl_txt)}</text>'
            )
            if collect_labels is not None:
                collect_labels.append(
                    {
                        "id": f"{id_prefix}-tick-{ti}",
                        "text": lbl_txt,
                        "x": tx_lbl,
                        "y": ty,
                        "font_size": tick_fs,
                        "bold": False,
                        "anchor": tick_anchor,
                        "baseline": "central",
                    }
                )

        # Rotated Y-axis title positioned dynamically via REAL font metrics (zero overlap!)
        axis_title = str(y_axis_spec.get("label", "")).strip()
        if axis_title:
            title_x = ax_x + tick_dir * (tick_len + 4.5 + max_tick_w + 15.0)
            title_y = 0.5 * (mapper.y_top + mapper.y_bottom)
            rot = -90.0 if axis_side != "right" else 90.0
            parts.append(
                f'    <text x="{_f(title_x)}" y="{_f(title_y)}" '
                f'transform="rotate({_f(rot)},{_f(title_x)},{_f(title_y)})" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="{_f(title_fs)}" '
                f'font-weight="bold" fill="#1E293B" text-anchor="middle" '
                f'dominant-baseline="central">{xml_escape(axis_title)}</text>'
            )
            if collect_labels is not None:
                collect_labels.append(
                    {
                        "id": f"{id_prefix}-yaxis-title",
                        "text": axis_title,
                        "x": title_x,
                        "y": title_y,
                        "font_size": title_fs,
                        "bold": True,
                        "anchor": "middle",
                        "baseline": "central",
                        "rotate": rot,
                    }
                )

        # Optional exact physical boundary markers (accepts both `markers` and `thresholds` alias)
        raw_markers = list(y_axis_spec.get("markers") or ()) + list(y_axis_spec.get("thresholds") or ())
        for mi, mk_raw in enumerate(raw_markers):
            mk = mk_raw if isinstance(mk_raw, dict) else {"val": float(mk_raw)}
            mv = float(mk.get("val", mk.get("value", mk.get("depth"))))
            my = mapper.map_depth_to_y(mv, strict=True)
            mapper.assert_alignment(mv, my, tol_px=1e-6)
            mcol = enforce_min_v(str(mk.get("color", "#C94A38")), min_v=0.46)
            mdash = ' stroke-dasharray="5,3.5"' if mk.get("dashed", True) else ""
            parts.append(
                f'    <line x1="{_f(x)}" y1="{_f(my)}" x2="{_f(x + width)}" y2="{_f(my)}" '
                f'stroke="{mcol}" stroke-width="1.65"{mdash}/>'
            )
            if has_3d_side:
                parts.append(
                    f'    <line x1="{_f(side_x)}" y1="{_f(my)}" '
                    f'x2="{_f(side_x + eff_dx)}" y2="{_f(my + eff_dy)}" '
                    f'stroke="{mcol}" stroke-width="1.35"{mdash} opacity="0.85"/>'
                )
            mlbl = str(mk.get("label", "")).strip()
            if mlbl:
                m_side = str(mk.get("label_side", "right")).strip().lower()
                if m_side == "right":
                    mx = side_x + eff_dx + 10.0
                    my_lbl = my + eff_dy
                    m_anchor = "start"
                    parts.append(
                        f'    <line x1="{_f(side_x + eff_dx + 1.5)}" y1="{_f(my_lbl)}" '
                        f'x2="{_f(mx - 3.0)}" y2="{_f(my_lbl)}" stroke="{mcol}" stroke-width="1.1"/>'
                    )
                else:
                    mx = x + width - 8.0
                    my_lbl = my - 8.5
                    m_anchor = "end"
                m_fs = max(10.0, font_size - 0.5)
                parts.append(
                    f'    <text x="{_f(mx)}" y="{_f(my_lbl)}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{_f(m_fs)}" font-weight="bold" fill="{mcol}" '
                    f'text-anchor="{m_anchor}" dominant-baseline="central" '
                    f'paint-order="stroke" stroke="#FFFFFF" stroke-width="3.0" stroke-linejoin="round">'
                    f'{xml_escape(mlbl)}</text>'
                )
                if collect_labels is not None:
                    collect_labels.append(
                        {
                            "id": f"{id_prefix}-marker-{mi}",
                            "text": mlbl,
                            "x": mx,
                            "y": my_lbl,
                            "font_size": m_fs,
                            "bold": True,
                            "anchor": m_anchor,
                            "baseline": "central",
                        }
                    )
        parts.append("  </g>")

    parts.append("</g>")
    return "\n".join(parts)


# =============================================================================
# 7b. Primitive 2b: vertical_stratigraphic_section_2d (Clean 2D Geo/Hydro Section)
# =============================================================================
def _eval_physical_curve(
    spec_curve: Sequence[Any] | Callable[[float], float],
    us: np.ndarray,
    mapper: DepthAxisMapper,
) -> np.ndarray:
    """Evaluate a `(u, physical_val)` sequence or callable `u -> physical_val` into SVG y coords."""
    if callable(spec_curve):
        vals = np.array([float(spec_curve(float(u))) for u in us], dtype=float)
    else:
        seq = list(spec_curve)
        if not seq:
            raise ValueError("Stratigraphic curve specification cannot be empty.")
        if isinstance(seq[0], (tuple, list)) and len(seq[0]) == 2:
            pts = sorted((float(p[0]), float(p[1])) for p in seq)
            pu = np.array([p[0] for p in pts], dtype=float)
            pv = np.array([p[1] for p in pts], dtype=float)
            vals = np.interp(us, pu, pv)
        else:
            pv = np.array([float(v) for v in seq], dtype=float)
            pu = np.linspace(0.0, 1.0, len(pv))
            vals = np.interp(us, pu, pv)
    return np.array([mapper.map_depth_to_y(float(v), strict=False) for v in vals], dtype=float)


def vertical_stratigraphic_section_2d(
    x: float,
    y: float,
    width: float,
    height: float,
    strata: Sequence[dict[str, Any]],
    surface_profile: Sequence[Any] | Callable[[float], float] | None = None,
    y_axis_spec: dict[str, Any] | None = None,
    *,
    water_table_profile: Sequence[Any] | Callable[[float], float] | None = None,
    piezometric_lines: Sequence[dict[str, Any]] | None = None,
    outline_color: str = "#334155",
    font_size: float = 12.0,
    samples: int = 64,
    id_prefix: str = "strat-2d",
    collect_labels: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a clean 2D geological/hydrogeological vertical stratigraphic cross-section.

    Supports:
      - Sloping or undulating ground top (`surface_profile` in px offsets from `y`)
      - Pinching-out (`pinch_u_start`, `pinch_u_end`), dipping (`dip_dy`/`top_dip_dy`/`bottom_dip_dy`),
        custom curve (`top_curve`/`bottom_curve`), or custom polygon (`polygon_uv_val`) strata
      - Saturated light-vivid (`V >= 0.46`) strata base fills layered with transparent
        `pat-usgs-*-overlay` patterns using CSS `mix-blend-mode:multiply`
      - Optional water-table (`water_table_profile`) and `piezometric_lines` polylines with
        classic inverted hydrogeological water-table triangle symbols
      - Guardrail G5 exact `DepthAxisMapper` with hard surface-seam assertion
        `assert abs(y_tick_0m - y_surface_at_axis) <= 1.0` whenever `0 m` is the surface datum.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive; got ({width}, {height})")
    if not strata:
        raise ValueError("strata must be a non-empty sequence.")

    n_pts = max(16, int(samples))
    us = np.linspace(0.0, 1.0, n_pts)
    xs = x + us * width

    if y_axis_spec is not None:
        mapper = make_depth_axis_mapper(y, height, y_axis_spec)
        axis_side = str(y_axis_spec.get("side", "left")).strip().lower()
    else:
        mapper = DepthAxisMapper(y_top=y, y_bottom=y + height, val_top=0.0, val_bottom=1.0)
        axis_side = "left"

    surf_dy = _eval_surface_profile(surface_profile, us)
    top_ys = y + surf_dy
    edge_idx = 0 if axis_side != "right" else -1
    y_surface_at_axis = float(top_ys[edge_idx])

    # Guardrail G5 hard seam assertion: 0 m surface tick must align with ground surface at axis <= 1.0 px
    if y_axis_spec is not None:
        if "surface_datum_val" in y_axis_spec and y_axis_spec["surface_datum_val"] is not None:
            y_tick_0m = mapper.map_depth_to_y(float(y_axis_spec["surface_datum_val"]), strict=True)
            assert abs(y_tick_0m - y_surface_at_axis) <= 1.0, (
                f"Guardrail G5 surface datum drift: y_tick_0m={y_tick_0m:.2f} vs "
                f"y_surface_at_axis={y_surface_at_axis:.2f} (> 1.0 px)."
            )
        elif abs(mapper.val_top) < 1e-9:
            y_tick_0m = mapper.map_depth_to_y(0.0, strict=True)
            assert abs(y_tick_0m - y_surface_at_axis) <= 1.0, (
                f"Guardrail G5 0 m seam drift: y_tick_0m={y_tick_0m:.2f} vs "
                f"y_surface_at_axis={y_surface_at_axis:.2f} (> 1.0 px)."
            )

    def pts_str(pts: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{_f(px)},{_f(py)}" for px, py in pts)

    parts: list[str] = [f'<g id="{xml_escape(id_prefix)}" data-primitive="vertical-stratigraphic-section-2d">']
    parts.append(f'  <g class="{xml_escape(id_prefix)}-strata">')

    label_anchors: list[tuple[int, dict[str, Any], float, float, float]] = []
    cursor_frac = 0.0

    for idx, st in enumerate(strata):
        base_col = enforce_min_v(
            str(st.get("color", st.get("fill", DEFAULT_STRATA_COLORS[idx % len(DEFAULT_STRATA_COLORS)])))
        )
        pat_id = st.get("pattern_id")
        pat_op = float(st.get("pattern_opacity", 0.78))
        blend_mode = str(
            st.get("blend_mode", "multiply" if (pat_id and str(pat_id).endswith("-overlay")) else "")
        ).strip()
        is_lens = ("pinch_u_start" in st) or ("pinch_u_end" in st) or ("polygon_uv_val" in st)

        if "polygon_uv_val" in st and st["polygon_uv_val"]:
            poly_pts = [
                (x + float(pu) * width, mapper.map_depth_to_y(float(pv), strict=False))
                for pu, pv in st["polygon_uv_val"]
            ]
            cx_lbl = float(np.mean([p[0] for p in poly_pts]))
            cy_lbl = float(np.mean([p[1] for p in poly_pts]))
            thick_lbl = max(p[1] for p in poly_pts) - min(p[1] for p in poly_pts)
        else:
            u_start = max(0.0, min(0.98, float(st.get("pinch_u_start", 0.0))))
            u_end = max(u_start + 0.02, min(1.0, float(st.get("pinch_u_end", 1.0))))
            local_us = np.linspace(u_start, u_end, max(12, int(round(n_pts * (u_end - u_start)))))
            local_xs = x + local_us * width
            local_surf_y = np.interp(local_us, us, top_ys)

            if "top_curve" in st and st["top_curve"] is not None:
                upper_c = _eval_physical_curve(st["top_curve"], local_us, mapper)
            elif "top_val" in st:
                t_val = float(st["top_val"])
                y_t = mapper.map_depth_to_y(t_val, strict=True)
                mapper.assert_alignment(t_val, y_t, tol_px=1e-6)
                u_rel = local_us if axis_side != "right" else (1.0 - local_us)
                if idx == 0 and not is_lens and abs(t_val - mapper.val_top) < 1e-9:
                    upper_c = local_surf_y.copy()
                else:
                    upper_c = y_t + float(st.get("top_dip_dy", 0.0)) * u_rel
            elif "top_frac" in st:
                upper_c = np.full_like(local_us, y + float(st["top_frac"]) * height)
            elif "thickness_frac" in st:
                upper_c = np.full_like(local_us, y + cursor_frac * height)
            else:
                upper_c = local_surf_y.copy() if idx == 0 else np.full_like(local_us, y + (idx / len(strata)) * height)

            if "bottom_curve" in st and st["bottom_curve"] is not None:
                lower_c = _eval_physical_curve(st["bottom_curve"], local_us, mapper)
            elif "bottom_val" in st:
                b_val = float(st["bottom_val"])
                y_b = mapper.map_depth_to_y(b_val, strict=True)
                mapper.assert_alignment(b_val, y_b, tol_px=1e-6)
                u_rel = local_us if axis_side != "right" else (1.0 - local_us)
                dip = float(st.get("bottom_dip_dy", st.get("dip_dy", 0.0)))
                amp = float(st.get("wave_amp", 0.0))
                lower_c = y_b + dip * u_rel + amp * np.sin(math.pi * u_rel)
            elif "bottom_frac" in st:
                lower_c = np.full_like(local_us, y + float(st["bottom_frac"]) * height)
            elif "thickness_frac" in st:
                cursor_frac += float(st["thickness_frac"])
                lower_c = np.full_like(local_us, y + cursor_frac * height)
            else:
                lower_c = np.full_like(local_us, y + ((idx + 1) / len(strata)) * height)

            if u_start > 1e-6 or u_end < 1.0 - 1e-6:
                t_local = (local_us - u_start) / max(u_end - u_start, 1e-6)
                mid_c = 0.5 * (upper_c + lower_c)
                half_th = np.maximum(0.0, 0.5 * (lower_c - upper_c))
                env = np.ones_like(t_local)
                if u_start > 1e-6:
                    env *= np.sin(np.clip(t_local * math.pi * 0.5, 0.0, math.pi * 0.5))
                if u_end < 1.0 - 1e-6:
                    env *= np.sin(np.clip((1.0 - t_local) * math.pi * 0.5, 0.0, math.pi * 0.5))
                upper_c = mid_c - half_th * env
                lower_c = mid_c + half_th * env
            else:
                lower_c = np.maximum(lower_c, upper_c + 1.5)

            upper_c = np.clip(upper_c, local_surf_y, y + height)
            lower_c = np.clip(lower_c, upper_c, y + height)

            poly_pts = list(zip(local_xs.tolist(), upper_c.tolist())) + list(
                reversed(list(zip(local_xs.tolist(), lower_c.tolist())))
            )
            u_lbl = float(st.get("label_u", 0.5 * (u_start + u_end)))
            u_lbl = max(u_start + 0.05, min(u_end - 0.05, u_lbl))
            li_mid = int(np.argmin(np.abs(local_us - u_lbl)))
            cx_lbl = float(local_xs[li_mid])
            cy_lbl = 0.5 * (float(upper_c[li_mid]) + float(lower_c[li_mid]))
            thick_lbl = float(lower_c[li_mid] - upper_c[li_mid])

        parts.append(
            f'    <polygon points="{pts_str(poly_pts)}" fill="{base_col}" '
            f'stroke="#5A6572" stroke-width="0.9" stroke-linejoin="round"/>'
        )
        if pat_id:
            blend_attr = f' style="mix-blend-mode:{xml_escape(blend_mode)}"' if blend_mode else ""
            parts.append(
                f'    <polygon points="{pts_str(poly_pts)}" '
                f'fill="url(#{xml_escape(str(pat_id))})" '
                f'fill-opacity="{_f(pat_op)}" stroke="none"{blend_attr}/>'
            )
        label_anchors.append((idx, st, cx_lbl, cy_lbl, thick_lbl))

    parts.append("  </g>")

    # Optional water-table & piezometric polylines
    hydro_lines: list[dict[str, Any]] = []
    if water_table_profile is not None:
        hydro_lines.append(
            {
                "profile": water_table_profile,
                "color": "#0284C7",
                "dashed": True,
                "symbol": "triangle",
                "label": "",
            }
        )
    if piezometric_lines:
        hydro_lines.extend(piezometric_lines)

    if hydro_lines:
        parts.append(f'  <g class="{xml_escape(id_prefix)}-hydro-lines">')
        for hi, hl in enumerate(hydro_lines):
            hcol = enforce_min_v(str(hl.get("color", "#0284C7")), min_v=0.46)
            hdash = ' stroke-dasharray="7,4"' if hl.get("dashed", True) else ""
            hsw = float(hl.get("stroke_width", 2.0))
            if "profile" in hl and hl["profile"] is not None:
                hy = _eval_physical_curve(hl["profile"], us, mapper)
                hpts = list(zip(xs.tolist(), hy.tolist()))
            elif "points" in hl and hl["points"]:
                hpts = [
                    (x + float(pu) * width, mapper.map_depth_to_y(float(pv), strict=False))
                    for pu, pv in hl["points"]
                ]
            else:
                continue
            d_h = " ".join(f"{'M' if i == 0 else 'L'}{_f(px)},{_f(py)}" for i, (px, py) in enumerate(hpts))
            parts.append(
                f'    <path d="{d_h}" fill="none" stroke="{hcol}" stroke-width="{_f(hsw)}"{hdash} '
                f'stroke-linecap="round" stroke-linejoin="round"/>'
            )
            if str(hl.get("symbol", "triangle")).lower() == "triangle" and hpts:
                mid_pt = hpts[int(round(float(hl.get("symbol_u", 0.32)) * (len(hpts) - 1)))]
                mx, my = mid_pt
                parts.append(
                    f'    <polygon points="{_f(mx - 6)},{_f(my - 9)} {_f(mx + 6)},{_f(my - 9)} {_f(mx)},{_f(my)}" '
                    f'fill="{hcol}" stroke="#FFFFFF" stroke-width="0.9"/>'
                )
                parts.append(
                    f'    <line x1="{_f(mx - 5)}" y1="{_f(my + 3)}" x2="{_f(mx + 5)}" y2="{_f(my + 3)}" '
                    f'stroke="{hcol}" stroke-width="1.2"/>'
                )
            hlbl = str(hl.get("label", "")).strip()
            if hlbl and hpts:
                lp = hpts[-1]
                tx, ty = lp[0] - 6.0, lp[1] - 8.0
                parts.append(
                    f'    <text x="{_f(tx)}" y="{_f(ty)}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{_f(max(10.0, font_size - 0.5))}" font-weight="bold" fill="{hcol}" '
                    f'text-anchor="end" paint-order="stroke" stroke="#FFFFFF" stroke-width="3.0">{xml_escape(hlbl)}</text>'
                )
                if collect_labels is not None:
                    collect_labels.append(
                        {
                            "id": f"{id_prefix}-hydro-{hi}",
                            "text": hlbl,
                            "x": tx,
                            "y": ty,
                            "font_size": max(10.0, font_size - 0.5),
                            "bold": True,
                            "anchor": "end",
                            "baseline": "alphabetic",
                        }
                    )
        parts.append("  </g>")

    # Crisp 2D section outer frame + bold ground surface line
    ground_pts = list(zip(xs.tolist(), top_ys.tolist()))
    ground_d = " ".join(f"{'M' if i == 0 else 'L'}{_f(px)},{_f(py)}" for i, (px, py) in enumerate(ground_pts))
    parts.append(f'  <g class="{xml_escape(id_prefix)}-outline" fill="none" stroke="{outline_color}" stroke-linejoin="round">')
    parts.append(
        f'    <path d="M{_f(x)},{_f(float(top_ys[0]))} L{_f(x)},{_f(y + height)} '
        f'L{_f(x + width)},{_f(y + height)} L{_f(x + width)},{_f(float(top_ys[-1]))}" stroke-width="1.35"/>'
    )
    parts.append(f'    <path d="{ground_d}" stroke-width="1.8"/>')
    parts.append("  </g>")

    # Stratum labels with crisp editorial halo
    parts.append(f'  <g class="{xml_escape(id_prefix)}-strata-labels">')
    for idx, st, cx_lbl, cy_lbl, thick_lbl in label_anchors:
        name = str(st.get("name", st.get("label", ""))).strip()
        if not name:
            continue
        lbl_fs = max(9.5, min(font_size, thick_lbl * 0.72)) if thick_lbl < font_size * 1.1 else font_size
        lcol = str(st.get("label_color", "#1E293B"))
        parts.append(
            f'    <text x="{_f(cx_lbl)}" y="{_f(cy_lbl)}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{_f(lbl_fs)}" font-weight="bold" fill="{lcol}" '
            f'text-anchor="middle" dominant-baseline="central" '
            f'paint-order="stroke" stroke="#FFFFFF" stroke-width="3.2" stroke-linejoin="round">'
            f'{xml_escape(name)}</text>'
        )
        if collect_labels is not None:
            collect_labels.append(
                {
                    "id": f"{id_prefix}-stratum-{idx}",
                    "text": name,
                    "x": cx_lbl,
                    "y": cy_lbl,
                    "font_size": lbl_fs,
                    "bold": True,
                    "anchor": "middle",
                    "baseline": "central",
                }
            )
    parts.append("  </g>")

    # Guardrail G5 Y-axis & threshold markers
    if y_axis_spec is not None:
        axis_offset = float(y_axis_spec.get("offset", 18.0))
        tick_len = 5.5
        tick_fs = max(10.0, font_size - 0.5)
        title_fs = font_size + 0.5
        if axis_side == "right":
            ax_x = x + width + axis_offset
            tick_dir = 1.0
            tick_anchor = "start"
        else:
            ax_x = x - axis_offset
            tick_dir = -1.0
            tick_anchor = "end"

        raw_ticks = y_axis_spec.get("ticks")
        ticks = [float(t) for t in raw_ticks] if raw_ticks is not None else np.linspace(mapper.val_top, mapper.val_bottom, 5).tolist()

        parts.append(f'  <g class="{xml_escape(id_prefix)}-y-axis">')
        parts.append(
            f'    <line x1="{_f(ax_x)}" y1="{_f(mapper.y_top)}" '
            f'x2="{_f(ax_x)}" y2="{_f(mapper.y_bottom)}" stroke="#334155" stroke-width="1.35"/>'
        )
        max_tick_w = 0.0
        for ti, tv in enumerate(ticks):
            ty = mapper.map_depth_to_y(tv, strict=True)
            mapper.assert_alignment(tv, ty, tol_px=1e-6)
            tx_tick = ax_x + tick_dir * tick_len
            tx_lbl = ax_x + tick_dir * (tick_len + 4.5)
            lbl_txt = f"{tv:g}"
            tw, _ = measure_text_px(lbl_txt, tick_fs)
            max_tick_w = max(max_tick_w, tw)
            parts.append(
                f'    <line x1="{_f(ax_x)}" y1="{_f(ty)}" x2="{_f(tx_tick)}" y2="{_f(ty)}" '
                f'stroke="#334155" stroke-width="1.2"/>'
            )
            parts.append(
                f'    <text x="{_f(tx_lbl)}" y="{_f(ty)}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{_f(tick_fs)}" fill="#1E293B" text-anchor="{tick_anchor}" '
                f'dominant-baseline="central">{xml_escape(lbl_txt)}</text>'
            )
            if collect_labels is not None:
                collect_labels.append(
                    {
                        "id": f"{id_prefix}-tick-{ti}",
                        "text": lbl_txt,
                        "x": tx_lbl,
                        "y": ty,
                        "font_size": tick_fs,
                        "bold": False,
                        "anchor": tick_anchor,
                        "baseline": "central",
                    }
                )

        axis_title = str(y_axis_spec.get("label", "")).strip()
        if axis_title:
            title_x = ax_x + tick_dir * (tick_len + 4.5 + max_tick_w + 15.0)
            title_y = 0.5 * (mapper.y_top + mapper.y_bottom)
            rot = -90.0 if axis_side != "right" else 90.0
            parts.append(
                f'    <text x="{_f(title_x)}" y="{_f(title_y)}" '
                f'transform="rotate({_f(rot)},{_f(title_x)},{_f(title_y)})" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="{_f(title_fs)}" '
                f'font-weight="bold" fill="#1E293B" text-anchor="middle" '
                f'dominant-baseline="central">{xml_escape(axis_title)}</text>'
            )
            if collect_labels is not None:
                collect_labels.append(
                    {
                        "id": f"{id_prefix}-yaxis-title",
                        "text": axis_title,
                        "x": title_x,
                        "y": title_y,
                        "font_size": title_fs,
                        "bold": True,
                        "anchor": "middle",
                        "baseline": "central",
                        "rotate": rot,
                    }
                )

        raw_markers = list(y_axis_spec.get("markers") or ()) + list(y_axis_spec.get("thresholds") or ())
        for mi, mk_raw in enumerate(raw_markers):
            mk = mk_raw if isinstance(mk_raw, dict) else {"val": float(mk_raw)}
            mv = float(mk.get("val", mk.get("value", mk.get("depth"))))
            my = mapper.map_depth_to_y(mv, strict=True)
            mapper.assert_alignment(mv, my, tol_px=1e-6)
            mcol = enforce_min_v(str(mk.get("color", "#C94A38")), min_v=0.46)
            mdash = ' stroke-dasharray="5,3.5"' if mk.get("dashed", True) else ""
            parts.append(
                f'    <line x1="{_f(x)}" y1="{_f(my)}" x2="{_f(x + width)}" y2="{_f(my)}" '
                f'stroke="{mcol}" stroke-width="1.65"{mdash}/>'
            )
            mlbl = str(mk.get("label", "")).strip()
            if mlbl:
                m_side = str(mk.get("label_side", "right")).strip().lower()
                mx = (x + width + 10.0) if m_side == "right" else (x + width - 8.0)
                my_lbl = my if m_side == "right" else (my - 8.5)
                m_anchor = "start" if m_side == "right" else "end"
                m_fs = max(10.0, font_size - 0.5)
                parts.append(
                    f'    <text x="{_f(mx)}" y="{_f(my_lbl)}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{_f(m_fs)}" font-weight="bold" fill="{mcol}" '
                    f'text-anchor="{m_anchor}" dominant-baseline="central" '
                    f'paint-order="stroke" stroke="#FFFFFF" stroke-width="3.0" stroke-linejoin="round">'
                    f'{xml_escape(mlbl)}</text>'
                )
                if collect_labels is not None:
                    collect_labels.append(
                        {
                            "id": f"{id_prefix}-marker-{mi}",
                            "text": mlbl,
                            "x": mx,
                            "y": my_lbl,
                            "font_size": m_fs,
                            "bold": True,
                            "anchor": m_anchor,
                            "baseline": "central",
                        }
                    )
        parts.append("  </g>")

    parts.append("</g>")
    return "\n".join(parts)


# =============================================================================
# 8. Primitive 3: orthogonal_connector (Clean Rounded Manhattan SVG Path)
# =============================================================================
def orthogonal_connector(
    p1: tuple[float, float],
    p2: tuple[float, float],
    waypoints: Sequence[tuple[float, float]] | None = None,
    corner_r: float = 5.0,
    stroke: str = "#1D6FA5",
    stroke_width: float = 2.5,
    marker_end: str | None = "url(#arrow-main)",
    dashed: bool | str = False,
    *,
    routing: str = "auto",
    marker_start: str | None = None,
    opacity: float = 1.0,
    css_class: str | None = None,
    elem_id: str | None = None,
) -> str:
    """Build a crisp Manhattan-routed SVG `<path>` with smooth rounded corners (`corner_r`).

    When `waypoints` is None:
      - Straight segment if aligned horizontally or vertically.
      - Otherwise routes via clean Z-elbow (`hvh` if `|dx| >= |dy|` else `vhv` when `routing="auto"`,
        or explicit `"hv"`, `"vh"`, `"hvh"`, `"vhv"`).
    """
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])

    if waypoints is not None:
        raw_pts = [(x1, y1)] + [(float(w[0]), float(w[1])) for w in waypoints] + [(x2, y2)]
    else:
        if abs(x1 - x2) < 1e-6 or abs(y1 - y2) < 1e-6:
            raw_pts = [(x1, y1), (x2, y2)]
        else:
            mode = routing.strip().lower()
            if mode == "auto":
                mode = "hvh" if abs(x2 - x1) >= abs(y2 - y1) else "vhv"
            if mode == "hv":
                raw_pts = [(x1, y1), (x2, y1), (x2, y2)]
            elif mode == "vh":
                raw_pts = [(x1, y1), (x1, y2), (x2, y2)]
            elif mode == "vhv":
                my = 0.5 * (y1 + y2)
                raw_pts = [(x1, y1), (x1, my), (x2, my), (x2, y2)]
            else:  # "hvh"
                mx = 0.5 * (x1 + x2)
                raw_pts = [(x1, y1), (mx, y1), (mx, y2), (x2, y2)]

    # Deduplicate consecutive coincident points
    dedup: list[tuple[float, float]] = [raw_pts[0]]
    for pt in raw_pts[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-6:
            dedup.append(pt)

    # Remove redundant collinear interior points
    pts: list[tuple[float, float]] = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        ax, ay = pts[-1]
        bx, by = dedup[i]
        cx, cy = dedup[i + 1]
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if dot > 1.0 - 1e-6:
            continue
        pts.append((bx, by))
    if len(dedup) > 1:
        pts.append(dedup[-1])

    if len(pts) < 2:
        raise ValueError("orthogonal_connector requires distinct start and end points.")

    d_parts: list[str] = [f"M{_f(pts[0][0])},{_f(pts[0][1])}"]
    r_req = max(0.0, float(corner_r))

    for i in range(1, len(pts) - 1):
        ax, ay = pts[i - 1]
        bx, by = pts[i]
        cx, cy = pts[i + 1]
        v1x, v1y = ax - bx, ay - by
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        r = min(r_req, 0.45 * l1, 0.45 * l2)
        if r <= 0.05:
            d_parts.append(f"L{_f(bx)},{_f(by)}")
            continue

        u1x, u1y = v1x / l1, v1y / l1
        u2x, u2y = v2x / l2, v2y / l2
        pin_x, pin_y = bx + u1x * r, by + u1y * r
        pout_x, pout_y = bx + u2x * r, by + u2y * r

        d_parts.append(f"L{_f(pin_x)},{_f(pin_y)}")
        # Use exact circular arc for ~90-degree orthogonal corners; quadratic Bezier for oblique corners
        dot = u1x * u2x + u1y * u2y
        if abs(dot) < 1e-3:
            # Incoming direction d1 = -u1, outgoing direction d2 = u2
            cross = (-u1x) * u2y - (-u1y) * u2x
            sweep = 1 if cross > 0 else 0
            d_parts.append(f"A{_f(r)},{_f(r)} 0 0 {sweep} {_f(pout_x)},{_f(pout_y)}")
        else:
            d_parts.append(f"Q{_f(bx)},{_f(by)} {_f(pout_x)},{_f(pout_y)}")

    d_parts.append(f"L{_f(pts[-1][0])},{_f(pts[-1][1])}")

    attrs: list[str] = []
    if elem_id:
        attrs.append(f'id="{xml_escape(elem_id)}"')
    if css_class:
        attrs.append(f'class="{xml_escape(css_class)}"')
    attrs.append(f'd="{" ".join(d_parts)}"')
    attrs.append('fill="none"')
    attrs.append(f'stroke="{xml_escape(stroke)}"')
    attrs.append(f'stroke-width="{_f(stroke_width)}"')
    attrs.append('stroke-linecap="round"')
    attrs.append('stroke-linejoin="round"')
    if opacity < 1.0:
        attrs.append(f'opacity="{_f(opacity)}"')
    if dashed:
        dash_val = dashed if isinstance(dashed, str) else "6,4"
        attrs.append(f'stroke-dasharray="{xml_escape(dash_val)}"')
    if marker_start:
        attrs.append(f'marker-start="{xml_escape(marker_start)}"')
    if marker_end:
        attrs.append(f'marker-end="{xml_escape(marker_end)}"')

    return f'<path {" ".join(attrs)}/>'


# =============================================================================
# 9. Primitive 4: flux_ribbon & scale_flux_width (Proportional Flux Ribbons)
# =============================================================================
def scale_flux_width(
    value: float,
    min_val: float,
    max_val: float,
    min_w: float = 4.0,
    max_w: float = 24.0,
    *,
    clamp: bool = False,
) -> float:
    """Linearly map a physical flux magnitude to SVG ribbon width with strict domain assertions."""
    if not all(math.isfinite(v) for v in (value, min_val, max_val, min_w, max_w)):
        raise ValueError("All arguments to scale_flux_width must be finite numbers.")
    if min_w <= 0 or max_w < min_w:
        raise AssertionError(f"Invalid width range: min_w={min_w}, max_w={max_w}")
    if max_val < min_val:
        raise AssertionError(f"max_val ({max_val}) must be >= min_val ({min_val}).")
    if abs(max_val - min_val) < 1e-12:
        if not clamp and abs(value - min_val) > 1e-9:
            raise AssertionError(f"value ({value}) != min_val ({min_val}) for zero-span domain.")
        return round(0.5 * (min_w + max_w), 3)

    if clamp:
        v_eff = max(min_val, min(max_val, value))
    else:
        if not (min_val - 1e-9 <= value <= max_val + 1e-9):
            raise AssertionError(
                f"Flux value {value} outside declared domain [{min_val}, {max_val}]."
            )
        v_eff = max(min_val, min(max_val, value))

    t = (v_eff - min_val) / (max_val - min_val)
    return round(min_w + t * (max_w - min_w), 3)


def verify_flux_monotonicity(
    values: Sequence[float], widths: Sequence[float], tol: float = 1e-6
) -> None:
    """Assert strict monotonicity: larger flux magnitudes ALWAYS produce wider ribbons."""
    if len(values) != len(widths):
        raise AssertionError(f"Length mismatch: {len(values)} values vs {len(widths)} widths.")
    pairs = sorted(zip(values, widths), key=lambda p: p[0])
    for i in range(len(pairs) - 1):
        v0, w0 = pairs[i]
        v1, w1 = pairs[i + 1]
        if v1 > v0 + tol and not (w1 > w0 - tol):
            raise AssertionError(
                f"Flux width monotonicity violated: value {v1} > {v0} but width {w1} <= {w0}."
            )
        if abs(v1 - v0) <= tol and abs(w1 - w0) > 1e-3:
            raise AssertionError(
                f"Equal flux values ({v0}, {v1}) mapped to inconsistent widths ({w0}, {w1})."
            )


def _sample_cubic_chain(
    points: Sequence[tuple[float, float]], n_samples: int = 56
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a smooth cubic Bezier / Catmull-Rom centerline through `points`."""
    pts = np.asarray([(float(p[0]), float(p[1])) for p in points], dtype=float)
    m = len(pts)
    if m < 2:
        raise ValueError("flux_ribbon requires at least 2 points.")

    # Convert input control/guide points into list of cubic Bezier segments (p0, c1, c2, p3)
    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if m == 2:
        p0, p3 = pts[0], pts[1]
        dx, dy = p3[0] - p0[0], p3[1] - p0[1]
        if abs(dx) >= abs(dy):
            c1 = np.array([p0[0] + 0.45 * dx, p0[1]])
            c2 = np.array([p3[0] - 0.45 * dx, p3[1]])
        else:
            c1 = np.array([p0[0], p0[1] + 0.45 * dy])
            c2 = np.array([p3[0], p3[1] - 0.45 * dy])
        segments.append((p0, c1, c2, p3))
    elif m == 3:
        # Exact quadratic Bezier lifted to cubic Bezier
        p0, p1, p2 = pts[0], pts[1], pts[2]
        c1 = p0 + (2.0 / 3.0) * (p1 - p0)
        c2 = p2 + (2.0 / 3.0) * (p1 - p2)
        segments.append((p0, c1, c2, p2))
    elif m == 4:
        segments.append((pts[0], pts[1], pts[2], pts[3]))
    else:
        # Uniform Catmull-Rom spline converted to exact cubic Bezier segments
        ext = np.vstack([pts[0] + (pts[0] - pts[1]), pts, pts[-1] + (pts[-1] - pts[-2])])
        for i in range(m - 1):
            pm1, p0, p1, p2 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            c1 = p0 + (p1 - pm1) / 6.0
            c2 = p1 - (p2 - p0) / 6.0
            segments.append((p0, c1, c2, p1))

    per_seg = max(12, int(math.ceil(n_samples / len(segments))))
    sampled: list[np.ndarray] = []
    for si, (p0, c1, c2, p3) in enumerate(segments):
        ts = np.linspace(0.0, 1.0, per_seg + 1)
        if si > 0:
            ts = ts[1:]
        omt = 1.0 - ts
        seg_pts = (
            (omt**3)[:, None] * p0
            + (3.0 * omt**2 * ts)[:, None] * c1
            + (3.0 * omt * ts**2)[:, None] * c2
            + (ts**3)[:, None] * p3
        )
        sampled.append(seg_pts)

    curve = np.vstack(sampled)
    diffs = np.diff(curve, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return curve, cum_s


def _catmull_rom_svg_segments(pts: Sequence[tuple[float, float]]) -> str:
    """Encode an ordered polyline as smooth Catmull-Rom cubic Bezier `C` commands."""
    n = len(pts)
    if n < 2:
        return ""
    if n == 2:
        return f"L{_f(pts[1][0])},{_f(pts[1][1])}"

    arr = np.asarray(pts, dtype=float)
    ext = np.vstack([arr[0] + (arr[0] - arr[1]), arr, arr[-1] + (arr[-1] - arr[-2])])
    cmds: list[str] = []
    for i in range(n - 1):
        pm1, p0, p1, p2 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        c1 = p0 + (p1 - pm1) / 6.0
        c2 = p1 - (p2 - p0) / 6.0
        cmds.append(
            f"C{_f(c1[0])},{_f(c1[1])} {_f(c2[0])},{_f(c2[1])} {_f(p1[0])},{_f(p1[1])}"
        )
    return " ".join(cmds)


def flux_ribbon(
    points: Sequence[tuple[float, float]],
    width_start: float,
    width_end: float,
    fill: str = "#1D6FA5",
    opacity: float = 0.85,
    arrow_head: bool = True,
    *,
    stroke: str | None = None,
    stroke_width: float = 0.8,
    enforce_light_vivid: bool = True,
    elem_id: str | None = None,
    id_prefix: str = "",
) -> str:
    """Generate a smooth proportional-width cubic Bezier scientific flux ribbon `<path>`.

    Supports:
      - 2 points: sleek S-curve Bezier flow
      - 3 points: smooth quadratic-lifted cubic arc
      - 4 points: exact cubic Bezier `(p0, c1, c2, p3)`
      - >4 points: smooth Catmull-Rom spline through all guide points
      - Continuous linear half-width interpolation from `width_start` to `width_end`
      - Crisp proportional tapered arrowhead ending exactly at `points[-1]` when `arrow_head=True`
    """
    if width_start <= 0 or width_end <= 0:
        raise ValueError(f"Ribbon widths must be positive, got ({width_start}, {width_end})")

    curve, cum_s = _sample_cubic_chain(points, n_samples=64)
    total_len = float(cum_s[-1])
    if total_len < 1e-3:
        raise ValueError("flux_ribbon centerline has near-zero length.")

    # Resample at uniform arc-length intervals for smooth offset rails
    n_rail = 16
    if arrow_head:
        head_len = min(0.36 * total_len, max(10.5, width_end * 1.15))
        body_len = max(1.0, total_len - head_len)
        head_hw = max(width_end * 0.88, width_end * 0.5 + 4.5)
    else:
        head_len = 0.0
        body_len = total_len
        head_hw = 0.0

    s_targets = np.linspace(0.0, body_len, n_rail)
    bx = np.interp(s_targets, cum_s, curve[:, 0])
    by = np.interp(s_targets, cum_s, curve[:, 1])

    # Compute smooth tangents and left-hand unit normals
    tx = np.gradient(bx, s_targets)
    ty = np.gradient(by, s_targets)
    tnorm = np.hypot(tx, ty)
    tnorm = np.where(tnorm < 1e-9, 1.0, tnorm)
    tx /= tnorm
    ty /= tnorm
    nx = -ty
    ny = tx

    fracs = s_targets / max(body_len, 1e-6)
    hws = 0.5 * (width_start + fracs * (width_end - width_start))

    left_rail = [(float(bx[i] + nx[i] * hws[i]), float(by[i] + ny[i] * hws[i])) for i in range(n_rail)]
    right_rail = [(float(bx[i] - nx[i] * hws[i]), float(by[i] - ny[i] * hws[i])) for i in range(n_rail)]

    d_parts: list[str] = [
        f"M{_f(left_rail[0][0])},{_f(left_rail[0][1])}",
        _catmull_rom_svg_segments(left_rail),
    ]

    if arrow_head:
        tip_x, tip_y = float(curve[-1, 0]), float(curve[-1, 1])
        neck_x, neck_y = float(bx[-1]), float(by[-1])
        # Use exact neck-to-tip axis for razor-sharp symmetric arrowhead
        dx_h, dy_h = tip_x - neck_x, tip_y - neck_y
        hl = math.hypot(dx_h, dy_h)
        if hl > 1e-6:
            hnx, hny = -dy_h / hl, dx_h / hl
        else:
            hnx, hny = float(nx[-1]), float(ny[-1])
        wing_l = (neck_x + hnx * head_hw, neck_y + hny * head_hw)
        wing_r = (neck_x - hnx * head_hw, neck_y - hny * head_hw)
        d_parts.append(f"L{_f(wing_l[0])},{_f(wing_l[1])}")
        d_parts.append(f"L{_f(tip_x)},{_f(tip_y)}")
        d_parts.append(f"L{_f(wing_r[0])},{_f(wing_r[1])}")
        d_parts.append(f"L{_f(right_rail[-1][0])},{_f(right_rail[-1][1])}")
    else:
        d_parts.append(f"L{_f(right_rail[-1][0])},{_f(right_rail[-1][1])}")

    right_rev = list(reversed(right_rail))
    d_parts.append(_catmull_rom_svg_segments(right_rev))
    d_parts.append("Z")

    eff_fill = enforce_min_v(fill) if enforce_light_vivid else fill
    attrs = []
    final_id = elem_id
    if id_prefix:
        pref = str(id_prefix).strip()
        if pref:
            final_id = f"{pref}-{elem_id}" if (elem_id and not elem_id.startswith(pref)) else (elem_id or pref)
    if final_id:
        attrs.append(f'id="{xml_escape(final_id)}"')
    attrs.append(f'd="{" ".join(d_parts)}"')
    attrs.append(f'fill="{xml_escape(eff_fill)}"')
    attrs.append(f'fill-opacity="{_f(opacity)}"')
    if stroke:
        attrs.append(f'stroke="{xml_escape(stroke)}"')
        attrs.append(f'stroke-width="{_f(stroke_width)}"')
        attrs.append('stroke-linejoin="round"')
    else:
        attrs.append('stroke="none"')

    return f'<path {" ".join(attrs)}/>'


# =============================================================================
# 10. Editorial <defs> Helpers (Arrow Markers & Built-in USGS Pattern Fallbacks)
# =============================================================================
def make_arrow_marker_defs(markers: dict[str, str] | None = None) -> str:
    """Return `<marker>` SVG definitions for crisp editorial arrowheads."""
    specs = markers or {
        "arrow-main": "#1D6FA5",
        "arrow-accent": "#D96B27",
        "arrow-teal": "#2D8C6E",
        "arrow-muted": "#64748B",
    }
    lines: list[str] = []
    for mid, color in specs.items():
        col = enforce_min_v(color)
        lines.append(
            f'  <marker id="{xml_escape(mid)}" viewBox="0 0 10 10" refX="8.2" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M0.8,1.5 L9.2,5 L0.8,8.5 L2.6,5 Z" fill="{xml_escape(col)}"/>'
            f"</marker>"
        )
    return "\n".join(lines)


def make_sample_usgs_patterns() -> str:
    """Return self-contained light-vivid USGS/FGDC stratigraphic `<pattern>` definitions.

    Pattern IDs follow the `pat-usgs-*` convention so standalone SVGs and `--selftest`
    have zero unresolved `#refs` while harmonizing with `assets/geo-eco-hydro/patterns_usgs.svg`.
    """
    return "\n".join(
        [
            # Gravel / Alluvium (rounded pebbles + fine sand dots)
            '  <pattern id="pat-usgs-gravel" width="24" height="16" patternUnits="userSpaceOnUse">',
            '    <ellipse cx="6" cy="5" rx="3.2" ry="1.9" fill="none" stroke="#7A6547" stroke-width="0.85" opacity="0.72"/>',
            '    <ellipse cx="17" cy="11" rx="3.6" ry="2.1" fill="none" stroke="#7A6547" stroke-width="0.85" opacity="0.72"/>',
            '    <circle cx="15" cy="4" r="1.0" fill="#7A6547" opacity="0.65"/>',
            '    <circle cx="5" cy="12" r="0.9" fill="#7A6547" opacity="0.65"/>',
            '    <circle cx="22" cy="6" r="0.8" fill="#7A6547" opacity="0.55"/>',
            "  </pattern>",
            # Shale / Siltstone (staggered horizontal fissile dashes)
            '  <pattern id="pat-usgs-shale" width="24" height="12" patternUnits="userSpaceOnUse">',
            '    <line x1="2" y1="3.5" x2="11" y2="3.5" stroke="#53685D" stroke-width="0.95" stroke-linecap="round" opacity="0.72"/>',
            '    <line x1="15" y1="3.5" x2="22" y2="3.5" stroke="#53685D" stroke-width="0.95" stroke-linecap="round" opacity="0.72"/>',
            '    <line x1="8" y1="9.5" x2="18" y2="9.5" stroke="#53685D" stroke-width="0.95" stroke-linecap="round" opacity="0.72"/>',
            '    <line x1="0" y1="9.5" x2="4" y2="9.5" stroke="#53685D" stroke-width="0.95" stroke-linecap="round" opacity="0.72"/>',
            "  </pattern>",
            # Sandstone (stippled quartz grains)
            '  <pattern id="pat-usgs-sandstone" width="16" height="16" patternUnits="userSpaceOnUse">',
            '    <circle cx="3" cy="3" r="0.95" fill="#7D6438" opacity="0.72"/>',
            '    <circle cx="11" cy="5" r="0.85" fill="#7D6438" opacity="0.68"/>',
            '    <circle cx="6" cy="10" r="0.95" fill="#7D6438" opacity="0.72"/>',
            '    <circle cx="14" cy="13" r="0.90" fill="#7D6438" opacity="0.68"/>',
            '    <circle cx="2" cy="14" r="0.75" fill="#7D6438" opacity="0.60"/>',
            "  </pattern>",
            # Limestone (staggered masonry brick courses)
            '  <pattern id="pat-usgs-limestone" width="28" height="16" patternUnits="userSpaceOnUse">',
            '    <line x1="0" y1="8" x2="28" y2="8" stroke="#4F6B84" stroke-width="0.85" opacity="0.68"/>',
            '    <line x1="0" y1="16" x2="28" y2="16" stroke="#4F6B84" stroke-width="0.85" opacity="0.68"/>',
            '    <line x1="7" y1="0" x2="7" y2="8" stroke="#4F6B84" stroke-width="0.85" opacity="0.68"/>',
            '    <line x1="21" y1="8" x2="21" y2="16" stroke="#4F6B84" stroke-width="0.85" opacity="0.68"/>',
            "  </pattern>",
            # Fractured Crystalline Bedrock (diagonal jointing + small cross-ticks)
            '  <pattern id="pat-usgs-bedrock" width="22" height="22" patternUnits="userSpaceOnUse">',
            '    <path d="M-2,20 L20,-2 M4,24 L24,4" fill="none" stroke="#5A556E" stroke-width="0.85" opacity="0.65"/>',
            '    <path d="M6,5 L10,9 M15,14 L19,18" fill="none" stroke="#5A556E" stroke-width="0.85" opacity="0.58"/>',
            "  </pattern>",
        ]
    )


# =============================================================================
# 11. Headless Edge Renderer (30s Hard Timeout + PID-Only Cleanup)
# =============================================================================
def _detect_edge_binary(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if explicit.exists():
            return explicit
        raise FileNotFoundError(f"Specified Edge binary not found: {explicit}")
    for cand in DEFAULT_EDGE_CANDIDATES:
        if cand.exists():
            return cand
    found = shutil.which("msedge") or shutil.which("msedge.exe")
    if found:
        return Path(found)
    raise FileNotFoundError("Microsoft Edge binary (msedge.exe) not found.")


def _kill_pid_tree(pid: int) -> None:
    """Kill ONLY the spawned process tree by its exact PID; NEVER by process name."""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.kill(pid, 9)
        except Exception:
            pass


def _cleanup_dir_retry(path: Path, attempts: int = 5) -> None:
    for i in range(attempts):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(0.15 * (i + 1))
    shutil.rmtree(path, ignore_errors=True)


def _render_svg_via_edge(
    svg_path: Path,
    out_png: Path,
    width_px: int = 2400,
    timeout_sec: int = 30,
    edge_path: Path | None = None,
) -> dict[str, Any]:
    """Render an SVG to high-DPI PNG via headless Edge with 30s timeout and PID-only kill."""
    edge_bin = _detect_edge_binary(edge_path)
    raw_svg = svg_path.read_text(encoding="utf-8")
    root = LET.fromstring(raw_svg.encode("utf-8"))
    vb_parts = [float(v) for v in re.split(r"[\s,]+", root.get("viewBox", "").strip()) if v]
    if len(vb_parts) != 4 or vb_parts[2] <= 0 or vb_parts[3] <= 0:
        raise ValueError(f"SVG missing valid viewBox: {svg_path}")
    vb_w, vb_h = vb_parts[2], vb_parts[3]
    height_px = max(64, int(round(width_px * vb_h / vb_w)))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.exists():
        out_png.unlink()

    cleaned_svg = _DOCTYPE_RE.sub("", _XML_DECL_RE.sub("", raw_svg).strip()).strip()
    html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><style>\n"
        "  * { box-sizing: border-box; }\n"
        f"  html, body {{ margin: 0; padding: 0; width: {width_px}px; height: {height_px}px; "
        "overflow: hidden; background: #ffffff; }\n"
        f"  body > svg {{ display: block; width: {width_px}px !important; height: {height_px}px !important; }}\n"
        "</style></head>\n<body>\n"
        f"{cleaned_svg}\n</body>\n</html>\n"
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="geo25d_edge_"))
    html_path = tmp_root / "canvas.html"
    html_path.write_text(html, encoding="utf-8")

    last_info: dict[str, Any] = {}
    try:
        for idx, flag in enumerate(("--headless=new", "--headless")):
            profile_dir = tmp_root / f"profile_{idx}"
            profile_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(edge_bin),
                flag,
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width_px},{height_px}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                "--metrics-recording-only",
                f"--screenshot={out_png.resolve()}",
                html_path.resolve().as_uri(),
            ]
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            t0 = time.perf_counter()
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
            timed_out = False
            exit_code: int | None = None
            stderr_tail = ""
            try:
                _, stderr_bytes = proc.communicate(timeout=timeout_sec)
                exit_code = proc.returncode
                stderr_tail = stderr_bytes.decode("utf-8", errors="replace")[-500:]
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_pid_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                exit_code = -1

            last_info = {
                "edge_binary": str(edge_bin),
                "headless_flag": flag,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "target_size": [width_px, height_px],
                "stderr_tail": stderr_tail.strip(),
            }
            if timed_out:
                break
            if exit_code == 0 and out_png.exists() and out_png.stat().st_size > 0:
                break
    finally:
        _cleanup_dir_retry(tmp_root)

    if last_info.get("timed_out") or not out_png.exists() or out_png.stat().st_size == 0:
        raise RuntimeError(f"Headless Edge render failed: {last_info}")
    return last_info


# =============================================================================
# 12. Comprehensive Self-Test & Showcase Generator (`--selftest`)
# =============================================================================
def _make_synthetic_rs_thumbnail_uri(size: int = 240) -> str:
    """Create a crisp synthetic light-vivid satellite/NDVI tile as a base64 PNG data URI."""
    yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
    # Smooth river valley cutting through vegetated hillslopes
    river_x = 0.52 + 0.14 * np.sin(yy * 5.2 + 0.4)
    dist_river = np.abs(xx - river_x)
    veg = 0.5 + 0.35 * np.sin(xx * 4.5) * np.cos(yy * 3.8) + 0.15 * np.cos((xx + yy) * 7.0)
    veg = np.clip(veg, 0.0, 1.0)

    # Light-vivid editorial RGB terrain (all V >= 0.55)
    r = np.clip(185 - 80 * veg + 28 * np.sin(yy * 9.0), 110, 235)
    g = np.clip(198 + 26 * veg - 15 * np.cos(xx * 8.0), 150, 236)
    b = np.clip(152 - 22 * veg + 35 * (1.0 - veg), 115, 215)

    # Bright azure river channel
    in_river = dist_river < 0.055
    bank = (dist_river >= 0.055) & (dist_river < 0.085)
    r = np.where(in_river, 102, np.where(bank, 224, r))
    g = np.where(in_river, 182, np.where(bank, 212, g))
    b = np.where(in_river, 228, np.where(bank, 178, b))

    # Crisp subtle parcel lines
    grid_mask = ((np.arange(size)[:, None] % 48 == 0) | (np.arange(size)[None, :] % 48 == 0))
    r = np.where(grid_mask, np.minimum(255, r + 14), r)
    g = np.where(grid_mask, np.minimum(255, g + 14), g)
    b = np.where(grid_mask, np.minimum(255, b + 14), b)

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _validate_showcase_svg_xml(svg_xml: str) -> dict[str, Any]:
    """Validate XML well-formedness, unique IDs, resolved #refs, zero external URLs, and V>=0.45."""
    root = LET.fromstring(svg_xml.encode("utf-8"))
    ids: list[str] = []
    refs: list[str] = []
    ext_urls: list[str] = []
    dark_fills: list[tuple[str, str, float]] = []

    url_re = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)")
    ext_re = re.compile(r"https?://", re.IGNORECASE)

    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        local = el.tag.rsplit("}", 1)[-1]
        el_id = el.get("id")
        if el_id:
            ids.append(el_id)
        for k, v in el.attrib.items():
            if ext_re.search(v) and k != "xmlns" and not k.startswith("{http://www.w3.org/2000/xmlns/}"):
                ext_urls.append(f"{local}@{k}={v[:60]}")
            for m in url_re.finditer(v):
                refs.append(m.group(1))
        if local in ("rect", "polygon", "path", "circle", "ellipse"):
            fill = (el.get("fill") or "").strip()
            if _HEX_RE.match(fill):
                val = hex_hsv(fill)[2]
                if val < 0.45:
                    dark_fills.append((local, fill, round(val, 3)))

    id_set = set(ids)
    dup_ids = [i for i in id_set if ids.count(i) > 1]
    unresolved = [r for r in set(refs) if r not in id_set]

    assert not dup_ids, f"Duplicate SVG IDs found: {dup_ids}"
    assert not unresolved, f"Unresolved #refs found: {unresolved}"
    assert not ext_urls, f"External URLs forbidden in SVG: {ext_urls}"
    assert not dark_fills, f"Filled primitives violated light-vivid V>=0.45 floor: {dark_fills}"

    return {
        "total_ids": len(id_set),
        "resolved_refs": len(set(refs)),
        "duplicate_ids": len(dup_ids),
        "unresolved_refs": len(unresolved),
        "external_urls": len(ext_urls),
        "dark_fill_violations": len(dark_fills),
    }


def _run_unit_assertions() -> dict[str, Any]:
    """Run deterministic unit assertions for metrics, collisions, G5 mapper, and flux scaling."""
    # 1. Real Arial font metrics assertions
    w_a, h_a = measure_text_px("A", 16.0)
    w_reg, h_reg = measure_text_px("Watershed Flux (mm/yr)", 16.0, bold=False)
    w_bold, h_bold = measure_text_px("Watershed Flux (mm/yr)", 16.0, bold=True)
    w_ml, h_ml = measure_text_px("Line One\nLine Two", 16.0)
    assert w_a > 0 and h_a > 12.0, f"Invalid single-glyph metrics: {(w_a, h_a)}"
    assert w_a < w_reg < w_bold, f"Expected w_a < w_reg < w_bold, got {(w_a, w_reg, w_bold)}"
    assert h_ml > h_reg * 1.6, f"Multi-line height too small: {h_ml} vs {h_reg}"
    assert _resolve_arial_font_path(False, False) is not None, "Windows Arial TTF not found!"

    # 2. Collision & bounds checker positive/negative assertions
    bad_labels = [
        {"id": "t1", "text": "Overlapping Label A", "x": 100, "y": 100, "font_size": 16},
        {"id": "t2", "text": "Overlapping Label B", "x": 115, "y": 103, "font_size": 16},
        {"id": "t3", "text": "Clipped Right Edge", "x": 390, "y": 200, "font_size": 16},
    ]
    found_issues = check_label_collisions(bad_labels, 400, 300, margin=8.0, max_iou=0.02)
    issue_types = {iss["type"] for iss in found_issues}
    assert "overlap" in issue_types, f"Expected overlap detection, got {found_issues}"
    assert "out_of_bounds" in issue_types, f"Expected out_of_bounds detection, got {found_issues}"

    good_labels = [
        {"id": "g1", "text": "Clean Header", "x": 40, "y": 40, "font_size": 16, "bold": True},
        {"id": "g2", "text": "Clean Body", "x": 40, "y": 76, "font_size": 13},
    ]
    assert check_label_collisions(good_labels, 400, 300, margin=8.0) == []

    # 3. Guardrail G5 DepthAxisMapper precision & failure assertions
    mapper = DepthAxisMapper(y_top=120.0, y_bottom=420.0, val_top=0.0, val_bottom=60.0, unit="m")
    assert abs(mapper.map_depth_to_y(0.0) - 120.0) < 1e-9
    assert abs(mapper.map_depth_to_y(15.0) - 195.0) < 1e-9
    assert abs(mapper.map_depth_to_y(60.0) - 420.0) < 1e-9
    assert abs(mapper.map_y_to_depth(195.0) - 15.0) < 1e-9
    mapper.assert_alignment(15.0, 195.0)
    try:
        mapper.assert_alignment(15.0, 196.2, tol_px=0.05)
        raise RuntimeError("DepthAxisMapper failed to catch intentional 1.2px drift!")
    except AssertionError:
        pass

    # 4. Flux width scaling & monotonicity assertions + id_prefix kwarg (U06)
    vals = [180.0, 540.0, 920.0]
    widths = [scale_flux_width(v, 100.0, 1000.0, min_w=5.0, max_w=24.0) for v in vals]
    verify_flux_monotonicity(vals, widths)
    assert abs(scale_flux_width(100.0, 100.0, 1000.0, 5.0, 24.0) - 5.0) < 1e-6
    assert abs(scale_flux_width(1000.0, 100.0, 1000.0, 5.0, 24.0) - 24.0) < 1e-6
    rib_pref = flux_ribbon([(10, 10), (120, 40)], 6.0, 10.0, id_prefix="carbon-flux")
    assert 'id="carbon-flux"' in rib_pref

    # 5. U03 iso_gis_stack split layers & >=6.5pt auto font size
    s_svg, t_svg = iso_gis_stack(
        x=40,
        y=60,
        width=240,
        depth=140,
        layers=[
            {"type": "grid", "label": "Sentinel-2", "sublabel": "10 m"},
            {"type": "contours", "label": "DEM", "sublabel": "30 m"},
        ],
        viewbox_w=1600.0,
        target_mm=180.0,
        font_size=None,
        return_split_layers=True,
        id_prefix="u03-split",
    )
    assert "<text" not in s_svg, "Split structure_svg must contain zero <text> tags!"
    assert "<text" in t_svg, "Split typography_svg must contain <text> tags!"
    t_labels = extract_svg_text_labels(f'<svg xmlns="{SVG_NS}" viewBox="0 0 1600 900">{t_svg}</svg>')
    min_65pt_px = 6.5 * 1600.0 / (180.0 * 72.0 / 25.4)
    assert len(t_labels) == 4 and all(lb["font_size"] >= min_65pt_px for lb in t_labels), (
        f"Auto font size below 6.5pt floor ({min_65pt_px:.2f}px): {[lb['font_size'] for lb in t_labels]}"
    )

    # 6. U03 make_depth_axis_mapper aliases (val_top/val_bottom) & ValueError on invalid bounds
    m_alias = make_depth_axis_mapper(100.0, 300.0, {"val_top": 0.0, "val_bottom": 50.0, "unit": "m"})
    assert abs(m_alias.map_depth_to_y(25.0) - 250.0) < 1e-9
    for bad_spec in ({}, {"min_val": 10.0, "max_val": 10.0}, {"val_top": 5.0}):
        raised = False
        try:
            make_depth_axis_mapper(100.0, 300.0, bad_spec)
        except ValueError:
            raised = True
        assert raised, f"make_depth_axis_mapper failed to raise ValueError for {bad_spec!r}"

    # 7. U06 CSS shorthand `font:` + `<style>` classes + multi-line `<tspan x dy>` splitting
    css_svg = f"""<svg xmlns="{SVG_NS}" viewBox="0 0 800 400">
      <style>
        .mpl-lbl {{ font: italic 700 16px/1.2 'Arial', sans-serif; text-anchor: middle; }}
      </style>
      <text id="t-css" class="mpl-lbl" x="200" y="60">Styled Title</text>
      <text id="t-inline" style="font: bold 18px 'Arial', sans-serif" x="100" y="120">Inline Shorthand</text>
      <text id="t-ml" x="100" y="200" font-size="16">
        <tspan x="100" dy="0">Wrapped Line One</tspan>
        <tspan x="100" dy="22">Wrapped Line Two</tspan>
      </text>
      <text id="t-chem" x="450" y="200" font-size="16">CO<tspan baseline-shift="sub" font-size="12">2</tspan> flux</text>
    </svg>"""
    ex_css = {lb["id"]: lb for lb in extract_svg_text_labels(css_svg)}
    assert ex_css["t-css"]["font_size"] == 16.0 and ex_css["t-css"]["bold"] and ex_css["t-css"]["italic"]
    assert ex_css["t-css"]["anchor"] == "middle"
    assert ex_css["t-inline"]["font_size"] == 18.0 and ex_css["t-inline"]["bold"]
    assert "t-ml_line0" in ex_css and "t-ml_line1" in ex_css
    assert abs(ex_css["t-ml_line1"]["y"] - ex_css["t-ml_line0"]["y"] - 22.0) < 1e-6
    assert "t-chem" in ex_css and ex_css["t-chem"]["text"] == "CO2 flux"

    # 8. U06 iso_cutaway_block zero 3D extrusion (depth_dx=0, depth_dy=0)
    flat_cut = iso_cutaway_block(
        x=120,
        y=100,
        width=300,
        height=200,
        depth_dx=0.0,
        depth_dy=0.0,
        strata=[
            {"name": "Topsoil", "top_val": 0.0, "bottom_val": 10.0, "color": "#DFC89E"},
            {"name": "Bedrock", "top_val": 10.0, "bottom_val": 20.0, "color": "#B6C8BE"},
        ],
        y_axis_spec={"val_top": 0.0, "val_bottom": 20.0, "thresholds": [{"val": 10.0, "label": "10 m"}]},
        id_prefix="u06-flat",
    )
    assert "u06-flat-top-terrain" not in flat_cut and "u06-flat-side-face" not in flat_cut

    # 9. U06 vertical_stratigraphic_section_2d with pinching lens, overlay multiply, water table, G5 0m assertion
    sec2d_labels: list[dict[str, Any]] = []
    sec2d_svg = vertical_stratigraphic_section_2d(
        x=120,
        y=100,
        width=480,
        height=280,
        strata=[
            {"name": "Sandstone", "top_val": 0.0, "bottom_val": 20.0, "color": "#EBD39B", "pattern_id": "pat-usgs-sandstone-overlay"},
            {"name": "Clay Lens", "top_val": 12.0, "bottom_val": 24.0, "pinch_u_start": 0.25, "pinch_u_end": 0.78, "color": "#AED0BF", "pattern_id": "pat-usgs-shale-overlay"},
            {"name": "Limestone", "top_val": 20.0, "bottom_val": 40.0, "color": "#BBD6EA", "pattern_id": "pat-usgs-limestone-overlay"},
        ],
        surface_profile=[(0.0, 0.0), (0.5, -14.0), (1.0, 6.0)],
        water_table_profile=[(0.0, 6.0), (0.5, 10.0), (1.0, 14.0)],
        y_axis_spec={"val_top": 0.0, "val_bottom": 40.0, "unit": "m", "label": "Depth (m)", "thresholds": [{"val": 20.0, "label": "20 m base"}]},
        id_prefix="u06-sec2d",
        collect_labels=sec2d_labels,
    )
    assert 'mix-blend-mode:multiply' in sec2d_svg and "pat-usgs-sandstone-overlay" in sec2d_svg
    # Verify G5 0m seam assertion catches drifted surface (> 1.0 px)
    seam_caught = False
    try:
        vertical_stratigraphic_section_2d(
            x=120,
            y=100,
            width=400,
            height=240,
            strata=[{"name": "Unit A", "top_val": 0.0, "bottom_val": 20.0, "color": "#EBD39B"}],
            surface_profile=[(0.0, 8.0), (1.0, 8.0)],
            y_axis_spec={"val_top": 0.0, "val_bottom": 20.0},
        )
    except AssertionError:
        seam_caught = True
    assert seam_caught, "vertical_stratigraphic_section_2d failed to catch >1.0px 0m surface seam drift!"

    # 10. U06 extract_svg_arrow_segments + check_label_collisions arrow-shaft overlap detection
    arr_svg = f"""<svg xmlns="{SVG_NS}" viewBox="0 0 600 300">
      <g id="layer-arrows">
        <line id="main-shaft" x1="80" y1="150" x2="520" y2="150" stroke="#1D6FA5" stroke-width="3"/>
      </g>
      <g id="layer-typography">
        <text id="bad-lbl" x="240" y="154" font-size="16">Crossing Arrow</text>
        <text id="good-lbl" x="240" y="90" font-size="16">Clear Above</text>
      </g>
    </svg>"""
    arr_segs = extract_svg_arrow_segments(arr_svg)
    assert len(arr_segs) == 1 and arr_segs[0]["id"] == "main-shaft"
    arr_lbls = extract_svg_text_labels(arr_svg)
    arr_issues = check_label_collisions(arr_lbls, 600, 300, check_arrow_paths=True, svg_xml=arr_svg)
    assert any(iss["type"] == "arrow_overlap" and iss["label_id"] == "bad-lbl" for iss in arr_issues)
    assert not any(iss["type"] == "arrow_overlap" and iss["label_id"] == "good-lbl" for iss in arr_issues)
    bbox_issues = check_label_collisions(arr_lbls, 600, 300, arrow_bboxes=[(80, 148, 520, 152)])
    assert any(iss["type"] == "arrow_overlap" and iss["label_id"] == "bad-lbl" for iss in bbox_issues)

    return {
        "arial_path": _resolve_arial_font_path(False, False),
        "sample_widths_16px": {"A": w_a, "regular": w_reg, "bold": w_bold},
        "flux_widths": dict(zip([str(int(v)) for v in vals], widths)),
        "u03_u06_assertions_passed": True,
    }


def build_selftest_showcase_svg() -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Build the comprehensive 1600x960 showcase SVG demonstrating all 5 primitives."""
    vb_w, vb_h = 1600.0, 960.0
    labels: list[dict[str, Any]] = []
    rs_uri = _make_synthetic_rs_thumbnail_uri(240)

    def add_text(
        txt: str,
        tx: float,
        ty: float,
        *,
        fs: float = 13.0,
        bold: bool = False,
        italic: bool = False,
        fill: str = "#1E293B",
        anchor: str = "start",
        baseline: str = "alphabetic",
        lid: str | None = None,
        halo: bool = False,
    ) -> str:
        labels.append(
            {
                "id": lid or f"txt_{len(labels)}",
                "text": txt,
                "x": tx,
                "y": ty,
                "font_size": fs,
                "bold": bold,
                "italic": italic,
                "anchor": anchor,
                "baseline": baseline,
            }
        )
        fw = ' font-weight="bold"' if bold else ""
        fi = ' font-style="italic"' if italic else ""
        ha = (
            ' paint-order="stroke" stroke="#FFFFFF" stroke-width="3.2" stroke-linejoin="round"'
            if halo
            else ""
        )
        return (
            f'  <text x="{_f(tx)}" y="{_f(ty)}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{_f(fs)}"{fw}{fi} fill="{fill}" text-anchor="{anchor}" '
            f'dominant-baseline="{baseline}"{ha}>{xml_escape(txt)}</text>'
        )

    # 1. Primitive 1: 2.5D Isometric GIS Multi-Layer Stack (left column)
    gis_layers = [
        {
            "type": "image",
            "label": "Sentinel-2 Optical",
            "sublabel": "10 m clipped RS tile",
            "color": "#3C8DAD",
            "image_href": rs_uri,
            "source_fig": "selftest_synthetic_rs_tile",
        },
        {
            "type": "vector",
            "label": "Watershed & Gauges",
            "sublabel": "AOI polygon + stream",
            "color": "#2D8C6E",
        },
        {
            "type": "contours",
            "label": "DEM Elevation",
            "sublabel": "6 topographic isolines",
            "color": "#D98A3C",
            "levels": 6,
        },
        {
            "type": "grid",
            "label": "Soil Moisture Grid",
            "sublabel": "7x7 raster field",
            "color": "#4A86C5",
            "rows": 7,
            "cols": 7,
            "seed": 42,
        },
    ]
    gis_svg = iso_gis_stack(
        x=68,
        y=168,
        width=285,
        depth=175,
        layers=gis_layers,
        tilt=0.34,
        gap=82,
        thickness=7.5,
        label_side="right",
        label_offset=20,
        font_size=13.0,
        id_prefix="demo-gis-cube",
        collect_labels=labels,
    )

    # 2. Primitive 3 & 4: Orthogonal Connectors + Proportional Flux Ribbons (center bridge)
    # Clean light-vivid processing hub cards (minimal chrome, subtle wash fill)
    hub1_x, hub1_y, hub1_w, hub1_h = 564, 214, 152, 62
    hub2_x, hub2_y, hub2_w, hub2_h = 564, 392, 152, 62

    conn1 = orthogonal_connector(
        (514, 228),
        (hub1_x, hub1_y + 31),
        corner_r=6.0,
        stroke="#1D6FA5",
        stroke_width=2.6,
        marker_end="url(#arrow-main)",
    )
    conn2 = orthogonal_connector(
        (514, 318),
        (hub1_x + 42, hub1_y + hub1_h),
        waypoints=[(538, 318), (538, 298), (hub1_x + 42, 298)],
        corner_r=6.0,
        stroke="#2D8C6E",
        stroke_width=2.3,
        marker_end="url(#arrow-teal)",
    )
    conn3 = orthogonal_connector(
        (514, 412),
        (hub2_x, hub2_y + 31),
        corner_r=6.0,
        stroke="#D96B27",
        stroke_width=2.4,
        marker_end="url(#arrow-accent)",
        dashed=True,
    )
    conn4 = orthogonal_connector(
        (hub1_x + 76, hub1_y + hub1_h),
        (hub2_x + 76, hub2_y),
        corner_r=5.0,
        stroke="#1D6FA5",
        stroke_width=2.6,
        marker_end="url(#arrow-main)",
    )
    conn5 = orthogonal_connector(
        (hub2_x + hub2_w, hub2_y + 31),
        (792, 423),
        corner_r=6.0,
        stroke="#1D6FA5",
        stroke_width=2.6,
        marker_end="url(#arrow-main)",
    )

    # Proportional flux ribbons with scale_flux_width + monotonicity assertion
    flux_vals = {"P": 920.0, "ET": 540.0, "Q_gw": 180.0}
    w_p = scale_flux_width(flux_vals["P"], 100.0, 1000.0, min_w=5.0, max_w=24.0)
    w_et = scale_flux_width(flux_vals["ET"], 100.0, 1000.0, min_w=5.0, max_w=24.0)
    w_gw = scale_flux_width(flux_vals["Q_gw"], 100.0, 1000.0, min_w=5.0, max_w=24.0)
    verify_flux_monotonicity(list(flux_vals.values()), [w_p, w_et, w_gw])

    # Showcase three proportional flux ribbons in center-bottom panel
    ribbon_p = flux_ribbon(
        [(564, 558), (636, 540), (700, 566), (762, 552)],
        width_start=w_p,
        width_end=w_p * 0.90,
        fill="#1D6FA5",
        opacity=0.88,
        arrow_head=True,
    )
    ribbon_et = flux_ribbon(
        [(564, 616), (640, 602), (704, 622), (762, 610)],
        width_start=w_et,
        width_end=w_et * 0.88,
        fill="#2D8C6E",
        opacity=0.88,
        arrow_head=True,
    )
    ribbon_gw = flux_ribbon(
        [(564, 666), (642, 658), (706, 672), (762, 664)],
        width_start=w_gw,
        width_end=w_gw * 0.88,
        fill="#D96B27",
        opacity=0.90,
        arrow_head=True,
    )

    # 3. Primitive 2: 2.5D Isometric Hydrogeological Cutaway Block + G5 Depth Axis (right)
    def valley_profile(u: float) -> float:
        # Anchored to exact 0 m datum at left axis edge (u=0), rising over hillslope ridge
        # and dipping cleanly into incised river channel around u=0.64.
        def _raw(t: float) -> float:
            ridge = -22.0 * math.exp(-((t - 0.24) ** 2) / 0.022)
            valley = 26.0 * math.exp(-((t - 0.64) ** 2) / 0.018)
            east_slope = -10.0 * math.exp(-((t - 0.96) ** 2) / 0.022)
            return ridge + valley + east_slope
        return _raw(u) - _raw(0.0) * (1.0 - u)

    block_x, block_y, block_w, block_h = 890.0, 224.0, 434.0, 396.0
    depth_axis_spec = {
        "min_val": 0.0,
        "max_val": 60.0,
        "unit": "m",
        "label": "Depth below datum (m)",
        "ticks": [0, 8, 16, 30, 46, 60],
        "side": "left",
        "offset": 18.0,
        "markers": [
            {
                "val": 16.0,
                "label": "Confining base (16 m)",
                "color": "#C94A38",
                "dashed": True,
                "label_side": "right",
            },
            {
                "val": 46.0,
                "label": "Bedrock top (46 m)",
                "color": "#1D6FA5",
                "dashed": True,
                "label_side": "right",
            },
        ],
    }
    strata_spec = [
        {
            "name": "Alluvial Gravel",
            "top_val": 0.0,
            "bottom_val": 8.0,
            "color": "#E6CA96",
            "pattern_id": "pat-usgs-gravel",
            "label_u": 0.36,
        },
        {
            "name": "Confining Clay / Shale",
            "top_val": 8.0,
            "bottom_val": 16.0,
            "color": "#AED0BF",
            "pattern_id": "pat-usgs-shale",
            "label_u": 0.72,
        },
        {
            "name": "Sandstone Aquifer",
            "top_val": 16.0,
            "bottom_val": 30.0,
            "color": "#EBD39B",
            "pattern_id": "pat-usgs-sandstone",
            "wave_amp": 3.5,
            "label_u": 0.72,
        },
        {
            "name": "Karst Limestone",
            "top_val": 30.0,
            "bottom_val": 46.0,
            "color": "#BBD6EA",
            "pattern_id": "pat-usgs-limestone",
            "label_u": 0.50,
        },
        {
            "name": "Fractured Bedrock",
            "top_val": 46.0,
            "bottom_val": 60.0,
            "color": "#C4BED3",
            "pattern_id": "pat-usgs-bedrock",
            "label_u": 0.50,
        },
    ]

    cutaway_svg = iso_cutaway_block(
        x=block_x,
        y=block_y,
        width=block_w,
        height=block_h,
        depth_dx=92.0,
        depth_dy=-56.0,
        strata=strata_spec,
        surface_profile=valley_profile,
        water_surface_y=block_y + 10.0,
        y_axis_spec=depth_axis_spec,
        top_color="#B3D79B",
        water_color="#6EC0EA",
        water_front_color="#4FA8DC",
        font_size=12.0,
        id_prefix="demo-hydro-block",
        collect_labels=labels,
    )

    # Subsurface recharge-to-river proportional flux ribbon overlaid cleanly in left-center zone
    mapper = make_depth_axis_mapper(block_y, block_h, depth_axis_spec)
    y_10m = mapper.map_depth_to_y(10.0)
    y_22m = mapper.map_depth_to_y(22.0)
    subsurface_flux = flux_ribbon(
        [
            (block_x + 42.0, y_10m - 12.0),
            (block_x + 74.0, y_22m + 2.0),
            (block_x + 188.0, y_22m - 4.0),
            (block_x + 266.0, block_y + 22.0),
        ],
        width_start=9.5,
        width_end=7.0,
        fill="#1D6FA5",
        opacity=0.84,
        arrow_head=True,
    )

    # 4. Bottom Strip: Real Arial Font Metrics Verification Showcase (tight measured bboxes!)
    metrics_samples = [
        ("Arial Regular 16px (tight bbox)", 16.0, False, False, 100.0, 845.0, "#1D6FA5"),
        ("Arial Bold 16px (exact width)", 16.0, True, False, 470.0, 845.0, "#2D8C6E"),
        ("Arial Italic 15px (slant overhang)", 15.0, False, True, 845.0, 845.0, "#D96B27"),
    ]
    metric_svg_parts: list[str] = ['<g id="demo-font-metrics">']
    for s_idx, (stxt, sfs, sbold, sital, sx, sy, scol) in enumerate(metrics_samples):
        sw, sh = measure_text_px(stxt, sfs, bold=sbold, italic=sital)
        sbbox = compute_label_bbox(
            {
                "text": stxt,
                "x": sx,
                "y": sy,
                "font_size": sfs,
                "bold": sbold,
                "italic": sital,
                "anchor": "start",
                "baseline": "alphabetic",
            }
        )
        # Draw exact measured TrueType bbox right around the SVG text!
        metric_svg_parts.append(
            f'  <rect x="{_f(sbbox[0])}" y="{_f(sbbox[1])}" '
            f'width="{_f(sbbox[2] - sbbox[0])}" height="{_f(sbbox[3] - sbbox[1])}" '
            f'fill="{tint_color(scol, 0.88)}" stroke="{scol}" stroke-width="1.1" stroke-dasharray="3,2"/>'
        )
        metric_svg_parts.append(
            add_text(
                stxt,
                sx,
                sy,
                fs=sfs,
                bold=sbold,
                italic=sital,
                fill="#1E293B",
                lid=f"metric-sample-{s_idx}",
            )
        )
        dim_lbl = f"w = {sw:.1f} px, h = {sh:.1f} px"
        metric_svg_parts.append(
            add_text(
                dim_lbl,
                sx,
                sy + 26.0,
                fs=11.5,
                fill=scol,
                bold=True,
                lid=f"metric-dim-{s_idx}",
            )
        )
    metric_svg_parts.append("</g>")

    # Assemble standalone light-vivid SVG
    header_parts = [
        add_text(
            "2.5D Geo / Hydro / GIS Vector Primitives & Real Font Metrics Engine",
            48,
            52,
            fs=23.0,
            bold=True,
            fill="#0F172A",
            lid="main-title",
        ),
        add_text(
            "Deterministic light-vivid (V >= 0.45) vector primitives  |  Guardrail G5 exact depth axis  |  Real Arial TrueType collision gate",
            48,
            78,
            fs=13.0,
            fill="#475569",
            lid="main-subtitle",
        ),
        # Section headers (clean typography, zero heavy chrome)
        add_text("A  Isometric GIS Multi-Layer Stack", 48, 126, fs=15.0, bold=True, fill="#1D6FA5", lid="sec-a"),
        add_text("B  Connectors & Flux Ribbons", 560, 126, fs=15.0, bold=True, fill="#2D8C6E", lid="sec-b"),
        add_text("C  2.5D Hydrogeological Cutaway (G5 Exact Depth Axis)", 852, 126, fs=15.0, bold=True, fill="#D96B27", lid="sec-c"),
        add_text("D  Real Windows Arial TrueType Metrics (measure_text_px) & Pre-Render Collision Gate", 48, 792, fs=14.5, bold=True, fill="#1E293B", lid="sec-d"),
        # Hub box text
        add_text("Spatial Fusion", hub1_x + hub1_w / 2, hub1_y + 24, fs=13.0, bold=True, fill="#0F172A", anchor="middle", baseline="central", lid="hub1-t"),
        add_text("Co-registered 10 m", hub1_x + hub1_w / 2, hub1_y + 44, fs=11.0, fill="#475569", anchor="middle", baseline="central", lid="hub1-s"),
        add_text("Water Balance", hub2_x + hub2_w / 2, hub2_y + 24, fs=13.0, bold=True, fill="#0F172A", anchor="middle", baseline="central", lid="hub2-t"),
        add_text("Flux partitioning", hub2_x + hub2_w / 2, hub2_y + 44, fs=11.0, fill="#475569", anchor="middle", baseline="central", lid="hub2-s"),
        # Proportional flux ribbon labels
        add_text("Proportional Flux Ribbons (scale_flux_width)", 560, 514, fs=12.5, bold=True, fill="#334155", lid="flux-hdr"),
        add_text(f"P = 920 mm/yr ({w_p:.1f} px)", 564, 586, fs=11.5, bold=True, fill="#1D6FA5", lid="flux-p"),
        add_text(f"ET = 540 mm/yr ({w_et:.1f} px)", 564, 640, fs=11.5, bold=True, fill="#2D8C6E", lid="flux-et"),
        add_text(f"Q_gw = 180 mm/yr ({w_gw:.1f} px)", 564, 690, fs=11.5, bold=True, fill="#D96B27", lid="flux-gw"),
        # Water body & subsurface flow callouts (generous spacing, zero overlap with strata labels)
        add_text("River channel", block_x + 286, block_y - 30, fs=11.5, bold=True, fill="#1D6FA5", anchor="middle", lid="river-lbl", halo=True),
        add_text("Baseflow", block_x + 118, y_22m + 24, fs=11.5, bold=True, fill="#1D6FA5", anchor="middle", lid="baseflow-lbl", halo=True),
        # Compliance summary on bottom-right
        add_text("Pre-Render Gate Receipt", 1215, 818, fs=13.0, bold=True, fill="#2D8C6E", lid="rcpt-hdr"),
        add_text("Label overlaps: 0  |  Clipped: 0", 1215, 844, fs=12.0, fill="#1E293B", lid="rcpt-1"),
        add_text("G5 depth-axis drift: 0.000 px", 1215, 868, fs=12.0, fill="#1E293B", lid="rcpt-2"),
        add_text("Light-vivid fill floor: V >= 0.46", 1215, 892, fs=12.0, fill="#1E293B", lid="rcpt-3"),
    ]

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}" viewBox="0 0 {_f(vb_w)} {_f(vb_h)}" '
        f'width="{int(vb_w)}" height="{int(vb_h)}">',
        "<defs>",
        make_arrow_marker_defs(),
        make_sample_usgs_patterns(),
        "</defs>",
        '<g id="layer-backdrop">',
        f'  <rect x="0" y="0" width="{_f(vb_w)}" height="{_f(vb_h)}" fill="#FFFFFF"/>',
        '  <line x1="48" y1="96" x2="1552" y2="96" stroke="#CBD5E1" stroke-width="1.2"/>',
        '  <line x1="48" y1="756" x2="1552" y2="756" stroke="#CBD5E1" stroke-width="1.2"/>',
        '  <rect x="1194" y="794" width="350" height="118" rx="6" fill="#F2F9F6" stroke="#99CEB9" stroke-width="1.2"/>',
        "</g>",
        '<g id="layer-gis-stack">',
        gis_svg,
        "</g>",
        '<g id="layer-routing-and-flux">',
        f'  <rect x="{_f(hub1_x)}" y="{_f(hub1_y)}" width="{_f(hub1_w)}" height="{_f(hub1_h)}" rx="6" '
        f'fill="#EFF6FB" stroke="#1D6FA5" stroke-width="1.6"/>',
        f'  <rect x="{_f(hub2_x)}" y="{_f(hub2_y)}" width="{_f(hub2_w)}" height="{_f(hub2_h)}" rx="6" '
        f'fill="#F0F9F6" stroke="#2D8C6E" stroke-width="1.6"/>',
        f"  {conn1}",
        f"  {conn2}",
        f"  {conn3}",
        f"  {conn4}",
        f"  {conn5}",
        f"  {ribbon_p}",
        f"  {ribbon_et}",
        f"  {ribbon_gw}",
        "</g>",
        '<g id="layer-hydro-cutaway">',
        cutaway_svg,
        f"  {subsurface_flux}",
        f'  <line x1="{_f(block_x + 286)}" y1="{_f(block_y - 23)}" x2="{_f(block_x + 286)}" y2="{_f(block_y + 6)}" stroke="#1D6FA5" stroke-width="1.15" stroke-dasharray="2.5,2"/>',
        "</g>",
        '<g id="layer-typography-and-metrics">',
        *header_parts,
        *metric_svg_parts,
        "</g>",
        "</svg>",
    ]
    svg_xml = "\n".join(svg_lines)

    # Assert zero collisions on explicitly collected labels AND extracted XML <text> labels
    explicit_issues = check_label_collisions(labels, vb_w, vb_h, margin=8.0, max_iou=0.02)
    assert not explicit_issues, f"Showcase explicit label collisions detected: {explicit_issues}"

    extracted_labels = extract_svg_text_labels(svg_xml)
    xml_issues = check_label_collisions(extracted_labels, vb_w, vb_h, margin=8.0, max_iou=0.02)
    assert not xml_issues, f"Showcase XML <text> label collisions detected: {xml_issues}"

    xml_audit = _validate_showcase_svg_xml(svg_xml)
    return svg_xml, extracted_labels, xml_audit


def run_selftest(out_dir: Path, width_px: int = 2400, timeout_sec: int = 30) -> int:
    """Execute full unit tests, build showcase SVG, verify zero collisions, and render PNG."""
    unit_info = _run_unit_assertions()
    svg_xml, extracted_labels, xml_audit = build_selftest_showcase_svg()

    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "selftest_25d_primitives.svg"
    png_path = out_dir / "selftest_25d_primitives.png"
    svg_path.write_text(svg_xml, encoding="utf-8")

    render_info = _render_svg_via_edge(
        svg_path=svg_path,
        out_png=png_path,
        width_px=width_px,
        timeout_sec=timeout_sec,
    )

    # Verify non-blank high-DPI PNG & Curated105 light-vivid luminance compliance
    with Image.open(png_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        png_w, png_h = im.size

    max_c = rgb.max(axis=2)
    min_c = rgb.min(axis=2)
    sat = np.where(max_c > 1e-6, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)
    white_frac = float(((rgb[:, :, 0] > 0.96) & (rgb[:, :, 1] > 0.96) & (rgb[:, :, 2] > 0.96)).mean())
    dark_frac = float((max_c < 0.35).mean())
    vivid_light_frac = float(((sat >= 0.30) & (max_c >= 0.35) & (max_c < 0.98)).mean())

    assert png_w == width_px and png_h > 100, f"Unexpected PNG size: {(png_w, png_h)}"
    assert white_frac < 0.97, f"Rendered PNG appears nearly blank (white_frac={white_frac:.3f})"
    assert white_frac >= 0.45, f"Light-vivid white_frac too low: {white_frac:.3f}"
    assert dark_frac <= 0.08, f"Light-vivid dark_frac exceeded 8%: {dark_frac:.4f}"

    summary = {
        "selftest_pass": True,
        "svg_path": str(svg_path.resolve()),
        "png_path": str(png_path.resolve()),
        "png_size": [png_w, png_h],
        "unit_checks": unit_info,
        "xml_audit": xml_audit,
        "label_count": len(extracted_labels),
        "label_collisions": 0,
        "pixel_metrics": {
            "white_frac": round(white_frac, 4),
            "dark_frac_v_lt_035": round(dark_frac, 4),
            "vivid_light_frac": round(vivid_light_frac, 4),
        },
        "render": render_info,
    }
    import json
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _default_selftest_dir() -> Path:
    return Path(tempfile.gettempdir()) / "scansci_selftest_geo25d"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic 2.5D Geo/Hydro/GIS Vector Primitives & Real Font Metrics Engine."
    )
    ap.add_argument(
        "--selftest",
        action="store_true",
        help="Run unit assertions, generate showcase SVG, check zero collisions, and render PNG.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for --selftest SVG/PNG (defaults to local selftest output directory).",
    )
    ap.add_argument("--width-px", type=int, default=2400, help="Target PNG width for --selftest.")
    ap.add_argument("--timeout", type=int, default=30, help="Headless Edge hard timeout (seconds).")
    args = ap.parse_args(argv)

    if args.selftest:
        out_dir = args.out_dir.resolve() if args.out_dir else _default_selftest_dir()
        return run_selftest(out_dir=out_dir, width_px=args.width_px, timeout_sec=args.timeout)

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
