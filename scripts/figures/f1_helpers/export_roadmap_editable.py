#!/usr/bin/env python3
"""
export_roadmap_editable.py — Pool A Technical Roadmap Editable Exporter (.drawio & .pptx)
=========================================================================================

Converts either:
  1. A structured `roadmap_ir.json` (preferred high-fidelity Intermediate Representation
     defining canvas, zones, nodes, images, edges, and rich labels), OR
  2. A layered Pool A `final.svg` (parsed via lxml with computed 2D affine transforms,
     <defs> markers/gradients, shapes, routed arrow paths, base64 rasters, and rich
     <text>/<tspan> typography)

into TWO native editable deliverables:
  - Uncompressed standard diagrams.net / mxGraph XML (`.drawio`)
  - Native 16:9 DrawingML PowerPoint slide (`.pptx`) via `python-pptx`

CLI usage:
  python export_roadmap_editable.py --svg <final.svg> [--ir <roadmap_ir.json>] \\
      --out-drawio <editable.drawio> --out-pptx <editable.pptx> [--verify] [--dump-ir <ir.json>]
  python export_roadmap_editable.py --selftest

Dependencies: system Python 3.12+ with stdlib, lxml, python-pptx, Pillow (PIL).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import html
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt


IR_SCHEMA_VERSION = "1.0"

# Standard 16:9 widescreen PowerPoint slide (13.333333 in x 7.5 in = 12192000 x 6858000 EMU)
SLIDE_WIDTH_IN = 13.333333
SLIDE_HEIGHT_IN = 7.5
SLIDE_MARGIN_X_IN = 0.25
SLIDE_MARGIN_Y_IN = 0.20

XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
SVG_NS = "http://www.w3.org/2000/svg"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

# Common named SVG/CSS colors
NAMED_COLORS: dict[str, str] = {
    "white": "#FFFFFF",
    "black": "#000000",
    "red": "#FF0000",
    "green": "#008000",
    "blue": "#0000FF",
    "yellow": "#FFFF00",
    "cyan": "#00FFFF",
    "magenta": "#FF00FF",
    "gray": "#808080",
    "grey": "#808080",
    "lightgray": "#D3D3D3",
    "lightgrey": "#D3D3D3",
    "darkgray": "#A9A9A9",
    "darkgrey": "#A9A9A9",
    "silver": "#C0C0C0",
    "navy": "#000080",
    "teal": "#008080",
    "orange": "#FFA500",
    "purple": "#800080",
    "brown": "#A52A2A",
    "pink": "#FFC0CB",
    "gold": "#FFD700",
    "coral": "#FF7F50",
    "steelblue": "#4682B4",
    "slategray": "#708090",
    "slategrey": "#708090",
}

INHERITABLE_ATTRS = (
    "fill",
    "fill-opacity",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-dasharray",
    "stroke-linecap",
    "stroke-linejoin",
    "opacity",
    "font-family",
    "font-size",
    "font-weight",
    "font-style",
    "text-anchor",
    "dominant-baseline",
    "marker-start",
    "marker-end",
    "visibility",
)

SKIP_CONTAINERS = {
    "defs",
    "clipPath",
    "mask",
    "pattern",
    "symbol",
    "metadata",
    "title",
    "desc",
    "style",
    "script",
    "filter",
    "marker",
    "linearGradient",
    "radialGradient",
}

_FONT_CACHE: dict[tuple[bool, bool, int], ImageFont.FreeTypeFont | None] = {}


# =============================================================================
# 1. Color, Typography & Affine Geometry Utilities
# =============================================================================


def parse_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return default
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(px|pt|mm|cm|in|%)?$", s)
    if not m:
        return default
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "pt":
        return num * (96.0 / 72.0)
    if unit == "mm":
        return num * (96.0 / 25.4)
    if unit == "cm":
        return num * (96.0 / 2.54)
    if unit == "in":
        return num * 96.0
    return num


def normalize_color(val: str | None) -> tuple[str | None, float | None]:
    """Return (hex_color_or_None, extracted_alpha_or_None)."""
    if val is None:
        return None, None
    s = str(val).strip()
    if not s or s.lower() in ("none", "transparent"):
        return None, 0.0 if s.lower() == "transparent" else None
    if s.startswith("url("):
        return s, None
    low = s.lower()
    if low in NAMED_COLORS:
        return NAMED_COLORS[low], None
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3 and re.fullmatch(r"[0-9a-fA-F]{3}", h):
            return "#" + "".join(c * 2 for c in h).upper(), None
        if len(h) == 6 and re.fullmatch(r"[0-9a-fA-F]{6}", h):
            return "#" + h.upper(), None
        if len(h) == 8 and re.fullmatch(r"[0-9a-fA-F]{8}", h):
            alpha = int(h[6:8], 16) / 255.0
            return "#" + h[:6].upper(), alpha
    m_rgb = re.match(
        r"^rgba?\(\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)(?:\s*,\s*([0-9.]+))?\s*\)$",
        s,
        re.I,
    )
    if m_rgb:
        def _chan(tok: str) -> int:
            if tok.endswith("%"):
                return max(0, min(255, int(round(float(tok[:-1]) * 2.55))))
            return max(0, min(255, int(round(float(tok)))))

        r, g, b = _chan(m_rgb.group(1)), _chan(m_rgb.group(2)), _chan(m_rgb.group(3))
        a = float(m_rgb.group(4)) if m_rgb.group(4) is not None else None
        return f"#{r:02X}{g:02X}{b:02X}", a
    return None, None


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def hex_to_rgbcolor(hex_color: str) -> RGBColor:
    r, g, b = hex_to_rgb(hex_color)
    return RGBColor(r, g, b)


def is_bold_weight(weight: str | None) -> bool:
    if not weight:
        return False
    w = str(weight).strip().lower()
    if w in ("bold", "bolder"):
        return True
    try:
        return float(w) >= 600.0
    except ValueError:
        return False


def _load_arial_font(bold: bool, italic: bool, px_size: int) -> ImageFont.FreeTypeFont | None:
    key = (bold, italic, max(6, px_size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    if bold and italic:
        candidates = ["arialbi.ttf", "DejaVuSans-BoldOblique.ttf"]
    elif bold:
        candidates = ["arialbd.ttf", "DejaVuSans-Bold.ttf"]
    elif italic:
        candidates = ["ariali.ttf", "DejaVuSans-Oblique.ttf"]
    else:
        candidates = ["arial.ttf", "DejaVuSans.ttf"]
    font_dirs = [os.path.join(os.environ.get("WINDIR", ""), "Fonts"), "/usr/share/fonts/truetype/dejavu", "/System/Library/Fonts"]
    loaded: ImageFont.FreeTypeFont | None = None
    for d in font_dirs:
        for fn in candidates:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                try:
                    loaded = ImageFont.truetype(p, key[2])
                    break
                except Exception:
                    loaded = None
        if loaded is not None:
            break
    _FONT_CACHE[key] = loaded
    return loaded


def measure_text_px(
    text: str, font_size: float, bold: bool = False, italic: bool = False
) -> tuple[float, float, float]:
    """Measure (width_px, height_px, ascent_px) using real Windows Arial TrueType fonts."""
    if not text:
        return 0.0, font_size * 1.15, font_size * 0.78
    # Measure at 2x resolution for fractional-size fidelity
    scale = 2.0
    px_int = max(8, int(round(font_size * scale)))
    font = _load_arial_font(bold, italic, px_int)
    if font is not None:
        try:
            adv = font.getlength(text) / scale
            ascent, descent = font.getmetrics()
            h = (ascent + descent) / scale
            asc = ascent / scale
            return float(adv), max(float(h), font_size * 1.12), float(asc)
        except Exception:
            pass
    # Clean heuristic fallback
    factor = 0.58 if bold else 0.54
    w = sum(font_size * (0.95 if ord(ch) > 127 else factor) for ch in text)
    return float(w), float(font_size * 1.18), float(font_size * 0.80)


def measure_spans_px(spans: list[dict[str, Any]], default_fs: float) -> tuple[float, float, float]:
    total_w = 0.0
    max_h = default_fs * 1.15
    max_asc = default_fs * 0.80
    for sp in spans:
        fs = float(sp.get("font_size") or default_fs)
        bold = bool(sp.get("bold", False))
        italic = bool(sp.get("italic", False))
        w, h, asc = measure_text_px(str(sp.get("text", "")), fs, bold=bold, italic=italic)
        dx = float(sp.get("dx", 0.0) or 0.0)
        total_w += w + max(0.0, dx)
        if h > max_h:
            max_h = h
        if asc > max_asc:
            max_asc = asc
    return total_w, max_h, max_asc


class Affine2D:
    """2D homogeneous affine matrix [a c e; b d f; 0 0 1] following SVG spec."""

    __slots__ = ("a", "b", "c", "d", "e", "f")

    def __init__(
        self,
        a: float = 1.0,
        b: float = 0.0,
        c: float = 0.0,
        d: float = 1.0,
        e: float = 0.0,
        f: float = 0.0,
    ) -> None:
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)
        self.e = float(e)
        self.f = float(f)

    def __matmul__(self, other: "Affine2D") -> "Affine2D":
        return Affine2D(
            self.a * other.a + self.c * other.b,
            self.b * other.a + self.d * other.b,
            self.a * other.c + self.c * other.d,
            self.b * other.c + self.d * other.d,
            self.a * other.e + self.c * other.f + self.e,
            self.b * other.e + self.d * other.f + self.f,
        )

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return (self.a * x + self.c * y + self.e, self.b * x + self.d * y + self.f)

    def is_axis_aligned(self, eps: float = 1e-6) -> bool:
        return abs(self.b) < eps and abs(self.c) < eps and self.a > 0 and self.d > 0

    def mean_scale(self) -> float:
        sx = math.hypot(self.a, self.b)
        sy = math.hypot(self.c, self.d)
        return 0.5 * (sx + sy) if (sx > 0 or sy > 0) else 1.0

    def rotation_deg(self) -> float:
        return math.degrees(math.atan2(self.b, self.a))

    @classmethod
    def parse(cls, transform_str: str | None) -> "Affine2D":
        m = cls()
        if not transform_str:
            return m
        for name, args_str in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", transform_str):
            nums = [
                float(x)
                for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", args_str)
            ]
            op = name.strip()
            if op == "translate" and len(nums) >= 1:
                tx = nums[0]
                ty = nums[1] if len(nums) >= 2 else 0.0
                m = m @ cls(1, 0, 0, 1, tx, ty)
            elif op == "scale" and len(nums) >= 1:
                sx = nums[0]
                sy = nums[1] if len(nums) >= 2 else sx
                m = m @ cls(sx, 0, 0, sy, 0, 0)
            elif op == "rotate" and len(nums) >= 1:
                rad = math.radians(nums[0])
                co, si = math.cos(rad), math.sin(rad)
                if len(nums) >= 3:
                    cx, cy = nums[1], nums[2]
                    m = (
                        m
                        @ cls(1, 0, 0, 1, cx, cy)
                        @ cls(co, si, -si, co, 0, 0)
                        @ cls(1, 0, 0, 1, -cx, -cy)
                    )
                else:
                    m = m @ cls(co, si, -si, co, 0, 0)
            elif op == "skewX" and len(nums) >= 1:
                m = m @ cls(1, 0, math.tan(math.radians(nums[0])), 1, 0, 0)
            elif op == "skewY" and len(nums) >= 1:
                m = m @ cls(1, math.tan(math.radians(nums[0])), 0, 1, 0, 0)
            elif op == "matrix" and len(nums) >= 6:
                m = m @ cls(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        return m


# =============================================================================
# 2. SVG Path Parser (Full M/L/H/V/C/S/Q/T/A/Z Support)
# =============================================================================

_PATH_TOKEN_RE = re.compile(
    r"([MmZzLlHhVvCcSsQqTtAa])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 12,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (mt**2) * p0[0] + 2 * mt * t * p1[0] + (t**2) * p2[0]
        y = (mt**2) * p0[1] + 2 * mt * t * p1[1] + (t**2) * p2[1]
        pts.append((x, y))
    return pts


def _sample_arc(
    p0: tuple[float, float],
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    p1: tuple[float, float],
    steps: int = 14,
) -> list[tuple[float, float]]:
    x1, y1 = p0
    x2, y2 = p1
    if math.hypot(x2 - x1, y2 - y1) < 1e-9:
        return [p1]
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return [p1]

    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2 = (x1 - x2) * 0.5
    dy2 = (y1 - y2) * 0.5
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(num / den) if den > 1e-12 else 0.0
    if bool(large_arc) == bool(sweep):
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) * 0.5
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) * 0.5

    def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        val = max(-1.0, min(1.0, dot / mag if mag > 1e-12 else 1.0))
        ang = math.acos(val)
        return -ang if (ux * vy - uy * vx) < 0 else ang

    vx1, vy1 = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx2, vy2 = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _angle(1.0, 0.0, vx1, vy1)
    dtheta = _angle(vx1, vy1, vx2, vy2)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        ang = theta1 + dtheta * (i / steps)
        ca, sa = math.cos(ang), math.sin(ang)
        x = cx + cos_p * rx * ca - sin_p * ry * sa
        y = cy + sin_p * rx * ca + cos_p * ry * sa
        pts.append((x, y))
    return pts


def parse_svg_path_d(d: str) -> list[tuple[list[tuple[float, float]], bool, bool]]:
    """Parse SVG path `d` into list of (points, is_closed, has_curves) subpaths."""
    tokens = [m.group(1) or m.group(2) for m in _PATH_TOKEN_RE.finditer(d or "")]
    idx = 0
    n = len(tokens)
    subpaths: list[tuple[list[tuple[float, float]], bool, bool]] = []
    cur_pts: list[tuple[float, float]] = []
    cur_curves = False
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl: tuple[float, float] | None = None
    last_cmd = ""
    cmd = ""

    def _is_num(pos: int) -> bool:
        return pos < n and not tokens[pos].isalpha()

    def _next_f() -> float:
        nonlocal idx
        v = float(tokens[idx])
        idx += 1
        return v

    def _flush(closed: bool) -> None:
        nonlocal cur_pts, cur_curves
        if len(cur_pts) >= 2:
            subpaths.append((cur_pts, closed, cur_curves))
        cur_pts = []
        cur_curves = False

    while idx < n:
        if tokens[idx].isalpha():
            cmd = tokens[idx]
            idx += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            _flush(False)
            x, y = _next_f(), _next_f()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cur_pts = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
            continue

        if cmd in ("Z", "z"):
            _flush(True)
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
            continue

        if cmd in ("L", "l"):
            while _is_num(idx):
                x, y = _next_f(), _next_f()
                if cmd == "l":
                    x += cx
                    y += cy
                cx, cy = x, y
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            while _is_num(idx):
                x = _next_f()
                cx = cx + x if cmd == "h" else x
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            while _is_num(idx):
                y = _next_f()
                cy = cy + y if cmd == "v" else y
                cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("C", "c"):
            while _is_num(idx):
                x1, y1 = _next_f(), _next_f()
                x2, y2 = _next_f(), _next_f()
                x, y = _next_f(), _next_f()
                if cmd == "c":
                    x1, y1 = cx + x1, cy + y1
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
                last_ctrl = (x2, y2)
                cx, cy = x, y
                cur_curves = True
            last_cmd = cmd
        elif cmd in ("S", "s"):
            while _is_num(idx):
                if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                x2, y2 = _next_f(), _next_f()
                x, y = _next_f(), _next_f()
                if cmd == "s":
                    x2, y2 = cx + x2, cy + y2
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (x, y)))
                last_ctrl = (x2, y2)
                cx, cy = x, y
                cur_curves = True
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            while _is_num(idx):
                x1, y1 = _next_f(), _next_f()
                x, y = _next_f(), _next_f()
                if cmd == "q":
                    x1, y1 = cx + x1, cy + y1
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_quad((cx, cy), (x1, y1), (x, y)))
                last_ctrl = (x1, y1)
                cx, cy = x, y
                cur_curves = True
            last_cmd = cmd
        elif cmd in ("T", "t"):
            while _is_num(idx):
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                    x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
                else:
                    x1, y1 = cx, cy
                x, y = _next_f(), _next_f()
                if cmd == "t":
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_quad((cx, cy), (x1, y1), (x, y)))
                last_ctrl = (x1, y1)
                cx, cy = x, y
                cur_curves = True
            last_cmd = cmd
        elif cmd in ("A", "a"):
            while _is_num(idx):
                rx, ry = _next_f(), _next_f()
                x_rot = _next_f()
                large_arc = int(round(_next_f()))
                sweep = int(round(_next_f()))
                x, y = _next_f(), _next_f()
                if cmd == "a":
                    x, y = cx + x, cy + y
                cur_pts.extend(_sample_arc((cx, cy), rx, ry, x_rot, large_arc, sweep, (x, y)))
                cx, cy = x, y
                last_ctrl = None
                cur_curves = True
            last_cmd = cmd
        else:
            break

    _flush(False)
    return subpaths


def simplify_collinear_points(
    points: list[tuple[float, float]], eps: float = 0.25
) -> list[tuple[float, float]]:
    """Remove duplicate consecutive points and redundant collinear intermediates."""
    if len(points) <= 2:
        return list(points)
    dedup: list[tuple[float, float]] = [points[0]]
    for pt in points[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-4:
            dedup.append(pt)
    if len(dedup) <= 2:
        return dedup
    out: list[tuple[float, float]] = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        p0 = out[-1]
        p1 = dedup[i]
        p2 = dedup[i + 1]
        vx1, vy1 = p1[0] - p0[0], p1[1] - p0[1]
        vx2, vy2 = p2[0] - p1[0], p2[1] - p1[1]
        l1 = math.hypot(vx1, vy1)
        l2 = math.hypot(vx2, vy2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cross = abs(vx1 * vy2 - vy1 * vx2) / max(l1, l2)
        dot = vx1 * vx2 + vy1 * vy2
        if cross < eps and dot > 0:
            continue
        out.append(p1)
    out.append(dedup[-1])
    return out


# =============================================================================
# 3. Raster Image Normalization & Aspect-Ratio Fitting
# =============================================================================


def normalize_raster_to_png(
    data_uri_or_b64: str | None = None,
    source_path: str | Path | None = None,
    base_dir: Path | None = None,
) -> tuple[bytes, int, int, str]:
    """
    Load raster bytes from data URI, raw base64, or file path, verify with PIL,
    and normalize to lossless PNG bytes + whitespace-free base64 string.
    Rejects raw SVG payloads (must never embed raw SVG into PPTX without PNG fallback).
    """
    raw: bytes | None = None
    if data_uri_or_b64:
        s = data_uri_or_b64.strip()
        if s.lower().startswith("data:"):
            m = re.match(r"^data:([^;,]+)(;base64)?,(.*)$", s, re.S | re.I)
            if not m:
                raise ValueError("Malformed image data URI")
            mime = m.group(1).strip().lower()
            if "svg" in mime:
                raise ValueError(f"Unsupported raw SVG image payload ({mime}); raster PNG required")
            payload = re.sub(r"\s+", "", m.group(3))
            raw = base64.b64decode(payload)
        else:
            payload = re.sub(r"\s+", "", s)
            raw = base64.b64decode(payload)
    elif source_path:
        p = Path(source_path)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if p.suffix.lower() == ".svg":
            raise ValueError(f"Refusing to embed raw SVG file without PNG rasterization: {p}")
        raw = p.read_bytes()
    else:
        raise ValueError("Image item must provide either data_base64 or source_path")

    if raw[:5].lstrip().startswith((b"<svg", b"<?xml")):
        raise ValueError("Image bytes appear to be raw SVG XML; raster PNG required")

    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        w, h = im.size
        if im.format == "PNG":
            png_bytes = raw
        else:
            buf = io.BytesIO()
            out_im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
            out_im.save(buf, format="PNG")
            png_bytes = buf.getvalue()

    b64_clean = base64.b64encode(png_bytes).decode("ascii")
    return png_bytes, w, h, b64_clean


def fit_image_placement(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    preserve_aspect: str = "xMidYMid meet",
    png_bytes: bytes | None = None,
) -> tuple[float, float, float, float, bytes | None]:
    """
    Compute exact aspect-preserving (draw_x, draw_y, draw_w, draw_h, final_png_bytes)
    matching SVG preserveAspectRatio semantics (`meet`, `slice`, `none`).
    """
    pa = (preserve_aspect or "xMidYMid meet").strip()
    if pa == "none" or img_w <= 0 or img_h <= 0 or w <= 0 or h <= 0:
        return x, y, w, h, png_bytes

    parts = pa.split()
    align = parts[0] if parts else "xMidYMid"
    mode = parts[1] if len(parts) > 1 else "meet"

    img_ratio = img_w / img_h
    box_ratio = w / h

    if mode == "slice" and png_bytes is not None:
        # Center/align crop image to match target box aspect ratio cleanly
        with Image.open(io.BytesIO(png_bytes)) as im:
            im.load()
            if img_ratio > box_ratio:
                new_w = max(1, int(round(img_h * box_ratio)))
                excess = img_w - new_w
                if align.startswith("xMin"):
                    x0 = 0
                elif align.startswith("xMax"):
                    x0 = excess
                else:
                    x0 = excess // 2
                cropped = im.crop((x0, 0, x0 + new_w, img_h))
            else:
                new_h = max(1, int(round(img_w / box_ratio)))
                excess = img_h - new_h
                if align.endswith("YMin"):
                    y0 = 0
                elif align.endswith("YMax"):
                    y0 = excess
                else:
                    y0 = excess // 2
                cropped = im.crop((0, y0, img_w, y0 + new_h))
            buf = io.BytesIO()
            cropped.save(buf, format="PNG")
            return x, y, w, h, buf.getvalue()

    # Default: "meet" — letterbox inside (x, y, w, h) with zero distortion
    if img_ratio > box_ratio:
        draw_w = w
        draw_h = w / img_ratio
    else:
        draw_h = h
        draw_w = h * img_ratio

    dx = w - draw_w
    dy = h - draw_h
    if align.startswith("xMin"):
        draw_x = x
    elif align.startswith("xMax"):
        draw_x = x + dx
    else:
        draw_x = x + dx * 0.5

    if align.endswith("YMin"):
        draw_y = y
    elif align.endswith("YMax"):
        draw_y = y + dy
    else:
        draw_y = y + dy * 0.5

    return draw_x, draw_y, draw_w, draw_h, png_bytes


# =============================================================================
# 4. Canonical Roadmap IR Validation & I/O
# =============================================================================


def validate_ir(ir: dict[str, Any]) -> list[str]:
    """Validate structured roadmap_ir.json schema. Returns list of error strings."""
    errors: list[str] = []
    if not isinstance(ir, dict):
        return ["IR root must be a JSON object"]

    canvas = ir.get("canvas")
    if not isinstance(canvas, dict):
        errors.append("Missing or invalid 'canvas' object")
    else:
        if parse_float(canvas.get("width"), 0.0) <= 0:
            errors.append("canvas.width must be > 0")
        if parse_float(canvas.get("height"), 0.0) <= 0:
            errors.append("canvas.height must be > 0")

    seen_ids: set[str] = set()
    node_ids: set[str] = set()
    for section in ("zones", "nodes", "images", "edges", "labels"):
        items = ir.get(section, [])
        if not isinstance(items, list):
            errors.append(f"'{section}' must be a list")
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{section}[{idx}] must be an object")
                continue
            item_id = item.get("id")
            if not item_id or not isinstance(item_id, str):
                errors.append(f"{section}[{idx}] missing string 'id'")
            elif item_id in seen_ids:
                errors.append(f"Duplicate IR element id: {item_id}")
            else:
                seen_ids.add(item_id)
                if section in ("zones", "nodes", "images"):
                    node_ids.add(item_id)

    for idx, edge in enumerate(ir.get("edges", [])):
        if not isinstance(edge, dict):
            continue
        src = edge.get("source_id")
        tgt = edge.get("target_id")
        pts = edge.get("points") or []
        if src and src not in node_ids:
            errors.append(f"edges[{idx}] broken source_id: {src}")
        if tgt and tgt not in node_ids:
            errors.append(f"edges[{idx}] broken target_id: {tgt}")
        if not src and not tgt and len(pts) < 2:
            errors.append(f"edges[{idx}] requires >= 2 points when source_id/target_id unset")

    return errors


def load_ir(ir_path: str | Path) -> dict[str, Any]:
    p = Path(ir_path)
    with p.open("r", encoding="utf-8") as f:
        ir = json.load(f)
    errs = validate_ir(ir)
    if errs:
        raise ValueError("Invalid roadmap_ir.json: " + "; ".join(errs))
    # Record base directory internally for relative image paths
    ir.setdefault("_meta", {})["base_dir"] = str(p.parent)
    return ir


def save_ir(ir: dict[str, Any], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in ir.items() if not k.startswith("_")}
    with p.open("w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)


# =============================================================================
# 5. SVG-to-IR Extractor (lxml + Transforms + Rich Typography)
# =============================================================================


def _local_tag(el: etree._Element) -> str:
    if not isinstance(el.tag, str):
        return ""
    return etree.QName(el).localname


_CSS_FONT_UNIT_SIZE_RE = re.compile(
    r"(?<![\w.-])(\d+(?:\.\d+)?|\.\d+)(px|pt|mm|cm|in|em|rem|%)(?:\s*/\s*[\d.%a-zA-Z-]+)?(?=\s|$)",
    re.IGNORECASE,
)
_CSS_FONT_SIZE_RE = re.compile(
    r"(?<![\w.-])(\d+(?:\.\d+)?|\.\d+)(px|pt|mm|cm|in|em|rem|%)?(?:\s*/\s*[\d.%a-zA-Z-]+)?(?=\s|$)",
    re.IGNORECASE,
)


def _parse_font_size_px(val: Any, default: float = 14.0, parent_fs: float = 14.0) -> float:
    """Parse an SVG/CSS font-size token into CSS px (96 dpi; converts pt/mm/cm/in/em/rem/%)."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return default
    m = re.match(
        r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(px|pt|mm|cm|in|em|rem|%)?$",
        s,
        re.IGNORECASE,
    )
    if not m:
        return default
    num = float(m.group(1))
    unit = (m.group(2) or "px").lower()
    if unit == "pt":
        return num * (96.0 / 72.0)
    if unit == "mm":
        return num * (96.0 / 25.4)
    if unit == "cm":
        return num * (96.0 / 2.54)
    if unit == "in":
        return num * 96.0
    if unit == "em":
        return num * parent_fs
    if unit == "rem":
        return num * 16.0
    if unit == "%":
        return (num / 100.0) * parent_fs
    return num


def _parse_css_font_shorthand(font_val: str | None) -> dict[str, str]:
    """Parse CSS `font: [italic|oblique] [bold|100..900] <size>[px|pt][/lh] <family>` shorthand.

    Returns expanded longhand declarations (`font-size`, `font-weight`, `font-style`, and
    optional `font-family`). Unspecified weight/style reset to `'normal'` per CSS spec.
    """
    out: dict[str, str] = {}
    if not font_val:
        return out
    s = str(font_val).strip()
    if not s:
        return out

    # Prefer explicit CSS unit size (`7.4px`, `9pt/1.2`, `1.1em`) so weights like `700`
    # are never misread as font-size.
    m_sz = _CSS_FONT_UNIT_SIZE_RE.search(s)
    if m_sz:
        prefix = s[: m_sz.start()].lower()
        out["font-size"] = f"{m_sz.group(1)}{m_sz.group(2).lower()}"
        suffix = s[m_sz.end() :].strip()
    else:
        # Fallback: strip known leading style/variant/weight keywords then read unitless size.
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
        unit = (m_fb.group(2) or "px").lower()
        out["font-size"] = f"{m_fb.group(1)}{unit}"
        suffix = stripped[m_fb.end() :].strip()

    if "italic" in prefix:
        out["font-style"] = "italic"
    elif "oblique" in prefix:
        out["font-style"] = "oblique"
    else:
        out["font-style"] = "normal"

    # Match explicit weight keywords/numbers first so leading `normal` (for font-style)
    # does not shadow a following `bold` or `700`.
    m_w = re.search(r"\b(bolder|bold|lighter|1000|[1-9]\d{2})\b", prefix)
    if m_w:
        out["font-weight"] = m_w.group(1)
    else:
        out["font-weight"] = "normal"

    if suffix:
        out["font-family"] = suffix
    return out


def _resolve_font_style(st: dict[str, str]) -> dict[str, str]:
    """Expand any raw CSS `font` shorthand key without overwriting explicit longhands."""
    if "font" not in st:
        return st
    resolved = dict(_parse_css_font_shorthand(st.get("font")))
    for k, v in st.items():
        if k != "font":
            resolved[k] = v
    return resolved


def _parse_style_attr(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    raw_pairs: list[tuple[str, str]] = []
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip().lower()
            v = re.sub(r"\s*!important\s*$", "", v.strip(), flags=re.IGNORECASE)
            if k:
                raw_pairs.append((k, v))
    # Expand CSS `font:` shorthand first so explicit font-size/weight/style can override it.
    for k, v in raw_pairs:
        if k == "font":
            out.update(_parse_css_font_shorthand(v))
    for k, v in raw_pairs:
        if k != "font":
            out[k] = v
    return out


def _parse_css_rules(root: etree._Element) -> dict[str, dict[str, str]]:
    """Parse lightweight CSS selector rules from <style> tags (tag, .class, #id)."""
    rules: dict[str, dict[str, str]] = {}
    for el in root.iter():
        if _local_tag(el) == "style" and el.text:
            css = re.sub(r"/\*.*?\*/", "", el.text, flags=re.S)
            for sel_block, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
                props = _parse_style_attr(body)
                for sel in sel_block.split(","):
                    sel_clean = sel.strip()
                    if sel_clean:
                        rules.setdefault(sel_clean, {}).update(props)
    return rules


def _resolve_url_id(val: str | None) -> str | None:
    if not val:
        return None
    m = re.search(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)", str(val))
    return m.group(1) if m else None


def _parse_defs(
    root: etree._Element,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    markers: dict[str, dict[str, Any]] = {}
    gradients: dict[str, dict[str, Any]] = {}

    for el in root.iter():
        tag = _local_tag(el)
        el_id = el.get("id")
        if not el_id:
            continue
        if tag == "marker":
            color = None
            for child in el.iter():
                c_fill, _ = normalize_color(child.get("fill"))
                if c_fill and not c_fill.startswith("url("):
                    color = c_fill
                    break
            markers[el_id] = {"id": el_id, "color": color, "arrow": "classic"}
        elif tag in ("linearGradient", "radialGradient"):
            x1 = parse_float(el.get("x1", "0%").replace("%", ""), 0.0)
            y1 = parse_float(el.get("y1", "0%").replace("%", ""), 0.0)
            x2 = parse_float(el.get("x2", "100%").replace("%", ""), 100.0)
            y2 = parse_float(el.get("y2", "0%").replace("%", ""), 0.0)
            angle_deg = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 360.0
            stops: list[dict[str, Any]] = []
            for st in el:
                if _local_tag(st) != "stop":
                    continue
                st_style = _parse_style_attr(st.get("style"))
                off_s = (st.get("offset") or "0").strip()
                off = float(off_s[:-1]) / 100.0 if off_s.endswith("%") else parse_float(off_s, 0.0)
                col_raw = st_style.get("stop-color") or st.get("stop-color") or "#888888"
                col, col_a = normalize_color(col_raw)
                op_raw = st_style.get("stop-opacity") or st.get("stop-opacity")
                op = parse_float(op_raw, 1.0) if op_raw is not None else (col_a if col_a is not None else 1.0)
                stops.append({"offset": max(0.0, min(1.0, off)), "color": col or "#888888", "opacity": op})
            gradients[el_id] = {
                "id": el_id,
                "kind": tag,
                "angle_deg": angle_deg,
                "stops": stops,
                "href": (el.get("href") or el.get(XLINK_HREF) or "").lstrip("#"),
            }

    # Resolve gradient href stop inheritance
    for g in gradients.values():
        if not g["stops"] and g.get("href") in gradients:
            g["stops"] = list(gradients[g["href"]]["stops"])

    return markers, gradients


def _compute_style(
    el: etree._Element,
    parent_style: dict[str, str],
    css_rules: dict[str, dict[str, str]],
) -> dict[str, str]:
    st = dict(parent_style)
    tag = _local_tag(el)
    if tag in css_rules:
        st.update(css_rules[tag])
    cls_attr = el.get("class")
    if cls_attr:
        for cls_name in cls_attr.split():
            if f".{cls_name}" in css_rules:
                st.update(css_rules[f".{cls_name}"])
            if f"{tag}.{cls_name}" in css_rules:
                st.update(css_rules[f"{tag}.{cls_name}"])
    el_id = el.get("id")
    if el_id and f"#{el_id}" in css_rules:
        st.update(css_rules[f"#{el_id}"])
    font_attr = el.get("font")
    if font_attr is not None:
        st.update(_parse_css_font_shorthand(font_attr))
    for attr in INHERITABLE_ATTRS:
        v = el.get(attr)
        if v is not None:
            st[attr] = v
    inline = _parse_style_attr(el.get("style"))
    st.update(inline)
    return st


def _parse_points_attr(points_str: str | None) -> list[tuple[float, float]]:
    nums = [
        float(x)
        for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", points_str or "")
    ]
    pts: list[tuple[float, float]] = []
    for i in range(0, len(nums) - 1, 2):
        pts.append((nums[i], nums[i + 1]))
    return pts


def _parse_dash_pattern(dash_str: str | None) -> tuple[bool, list[float] | None]:
    if not dash_str or dash_str.strip().lower() in ("none", "0"):
        return False, None
    nums = [float(x) for x in re.findall(r"[0-9.]+", dash_str)]
    if not nums or all(v <= 0 for v in nums):
        return False, None
    return True, nums


def _extract_text_lines(
    text_el: etree._Element,
    base_style: dict[str, str],
    css_rules: dict[str, dict[str, str]],
    tf: Affine2D,
) -> list[dict[str, Any]]:
    """
    Extract one or more label dicts from an SVG <text> element (including nested <tspan>
    superscripts, subscripts, inline color changes, dx offsets, and multi-line x/dy splits).
    """
    base_style = _resolve_font_style(base_style)
    base_x = parse_float(text_el.get("x"), 0.0)
    base_y = parse_float(text_el.get("y"), 0.0)
    scale = tf.mean_scale()
    base_fs_local = _parse_font_size_px(base_style.get("font-size"), default=14.0, parent_fs=14.0)
    base_fs = base_fs_local * scale
    base_color, _ = normalize_color(base_style.get("fill", "#1E293B"))
    base_color = base_color or "#1E293B"
    base_bold = is_bold_weight(base_style.get("font-weight"))
    base_italic = str(base_style.get("font-style", "")).strip().lower() in ("italic", "oblique")
    anchor = base_style.get("text-anchor", "start").strip().lower()
    if anchor not in ("start", "middle", "end"):
        anchor = "start"
    baseline = base_style.get("dominant-baseline", "alphabetic").strip().lower()
    if baseline in ("central", "middle"):
        baseline = "middle"
    elif baseline in ("hanging", "text-before-edge"):
        baseline = "hanging"
    else:
        baseline = "alphabetic"

    # Build line groups: each line has (local_x, local_y, spans)
    lines: list[dict[str, Any]] = [{"x": base_x, "y": base_y, "spans": []}]
    cur_y = base_y

    def _append_span(
        line_obj: dict[str, Any],
        txt: str,
        st: dict[str, str],
        script: str = "normal",
        dx: float = 0.0,
        dy: float = 0.0,
    ) -> None:
        if not txt:
            return
        # Normalize XML formatting newlines inside single text runs
        txt_norm = re.sub(r"[\r\n\t]+", " ", txt)
        if not txt_norm.strip() and not line_obj["spans"]:
            return
        # Honor SVG horizontal dx spacer cleanly without gluing adjacent words
        # (avoid inserting a space before closing punctuation like `)` or `,`)
        if dx >= 2.0 and line_obj["spans"]:
            prev_t = line_obj["spans"][-1]["text"]
            if (
                prev_t
                and not prev_t.endswith(" ")
                and not txt_norm.startswith((" ", ")", "]", "}", ",", ".", ";", ":"))
            ):
                txt_norm = " " + txt_norm
        st_res = _resolve_font_style(st)
        col, _ = normalize_color(st_res.get("fill", base_color))
        fs = _parse_font_size_px(st_res.get("font-size"), default=base_fs_local, parent_fs=base_fs_local) * scale
        line_obj["spans"].append(
            {
                "text": txt_norm,
                "font_size": round(fs, 2),
                "bold": is_bold_weight(st_res.get("font-weight")),
                "italic": str(st_res.get("font-style", "")).strip().lower() in ("italic", "oblique"),
                "color": col or base_color,
                "script": script,
                "dx": round(dx * scale, 2),
                "dy": round(dy * scale, 2),
            }
        )

    if text_el.text:
        _append_span(lines[-1], text_el.text, base_style)

    for child in text_el:
        ctag = _local_tag(child)
        if ctag != "tspan":
            if child.tail:
                _append_span(lines[-1], child.tail, base_style)
            continue
        cst = _compute_style(child, base_style, css_rules)
        cx_attr = child.get("x")
        cy_attr = child.get("y")
        dx_val = parse_float(child.get("dx"), 0.0)
        dy_val = parse_float(child.get("dy"), 0.0)
        bshift = (child.get("baseline-shift") or cst.get("baseline-shift") or "").strip().lower()

        # Detect explicit multi-line <tspan x="..." dy="..."> break
        is_line_break = False
        if cy_attr is not None:
            new_y = parse_float(cy_attr, cur_y)
            if abs(new_y - cur_y) >= 0.65 * (base_fs / max(scale, 1e-6)):
                is_line_break = True
                cur_y = new_y
        elif cx_attr is not None and dy_val >= 0.65 * (base_fs / max(scale, 1e-6)):
            is_line_break = True
            cur_y = cur_y + dy_val

        if is_line_break and lines[-1]["spans"]:
            new_x = parse_float(cx_attr, base_x) if cx_attr is not None else base_x
            lines.append({"x": new_x, "y": cur_y, "spans": []})
        elif is_line_break and not lines[-1]["spans"]:
            if cx_attr is not None:
                lines[-1]["x"] = parse_float(cx_attr, base_x)
            lines[-1]["y"] = cur_y

        script = "normal"
        if bshift in ("super", "sup") or (not is_line_break and dy_val < -1.5):
            script = "super"
        elif bshift in ("sub",) or (not is_line_break and dy_val > 1.5 and cx_attr is None):
            script = "sub"

        span_txt = "".join(child.itertext())
        _append_span(lines[-1], span_txt, cst, script=script, dx=dx_val, dy=0.0 if is_line_break else dy_val)

        if child.tail:
            _append_span(lines[-1], child.tail, base_style)

    results: list[dict[str, Any]] = []
    rot = round(tf.rotation_deg(), 2)
    for ln in lines:
        spans = ln["spans"]
        if not spans:
            continue
        plain = "".join(s["text"] for s in spans).strip()
        if not plain:
            continue
        # Trim leading/trailing whitespace on outer spans cleanly
        spans[0]["text"] = spans[0]["text"].lstrip()
        spans[-1]["text"] = spans[-1]["text"].rstrip()
        gx, gy = tf.apply(ln["x"], ln["y"])
        results.append(
            {
                "x": round(gx, 2),
                "y": round(gy, 2),
                "width": None,
                "height": None,
                "text": plain,
                "spans": spans,
                "font_family": "Arial",
                "font_size": round(base_fs, 2),
                "bold": base_bold,
                "italic": base_italic,
                "color": base_color,
                "anchor": anchor,
                "baseline": baseline,
                "rotation_deg": rot,
            }
        )
    return results


def parse_svg_to_ir(svg_path: str | Path) -> dict[str, Any]:
    """Parse a layered Pool A SVG file into canonical RoadmapIR dict."""
    p = Path(svg_path)
    parser = etree.XMLParser(recover=False, huge_tree=True, remove_comments=True)
    tree = etree.parse(str(p), parser)
    root = tree.getroot()

    # ViewBox & canvas dimensions
    vb = root.get("viewBox")
    if vb:
        vb_nums = [float(x) for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)", vb)]
        if len(vb_nums) >= 4:
            vb_x, vb_y, vb_w, vb_h = vb_nums[:4]
        else:
            vb_x, vb_y = 0.0, 0.0
            vb_w = parse_float(root.get("width"), 1280.0)
            vb_h = parse_float(root.get("height"), 840.0)
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w = parse_float(root.get("width"), 1280.0)
        vb_h = parse_float(root.get("height"), 840.0)

    css_rules = _parse_css_rules(root)
    markers, gradients = _parse_defs(root)

    ir: dict[str, Any] = {
        "schema_version": IR_SCHEMA_VERSION,
        "title": p.stem,
        "canvas": {
            "x": round(vb_x, 2),
            "y": round(vb_y, 2),
            "width": round(vb_w, 2),
            "height": round(vb_h, 2),
            "background": "#FFFFFF",
        },
        "zones": [],
        "nodes": [],
        "images": [],
        "edges": [],
        "labels": [],
        "_meta": {"source_svg": str(p), "base_dir": str(p.parent)},
    }

    counters = {"zone": 0, "node": 0, "img": 0, "edge": 0, "lbl": 0, "z": 0}

    def _next_id(prefix: str) -> str:
        counters[prefix] += 1
        return f"{prefix}_{counters[prefix]}"

    def _next_z() -> int:
        counters["z"] += 1
        return counters["z"]

    def _extract_paint(
        st: dict[str, str], default_fill: str | None = "#000000"
    ) -> tuple[str | None, dict[str, Any] | None, float, str | None, float, float]:
        elem_op = parse_float(st.get("opacity"), 1.0)
        raw_fill = st.get("fill", default_fill)
        grad = None
        fill_hex = None
        fill_a = None
        if raw_fill and str(raw_fill).strip().startswith("url("):
            gid = _resolve_url_id(raw_fill)
            if gid and gid in gradients and gradients[gid]["stops"]:
                grad = {
                    "angle_deg": gradients[gid]["angle_deg"],
                    "stops": gradients[gid]["stops"],
                }
                stops = gradients[gid]["stops"]
                fill_hex = stops[len(stops) // 2]["color"]
        else:
            fill_hex, fill_a = normalize_color(raw_fill)

        fill_op = parse_float(st.get("fill-opacity"), 1.0) * elem_op
        if fill_a is not None:
            fill_op *= fill_a

        raw_stroke = st.get("stroke")
        stroke_hex, stroke_a = normalize_color(raw_stroke)
        if stroke_hex and stroke_hex.startswith("url("):
            gid = _resolve_url_id(stroke_hex)
            if gid and gid in gradients and gradients[gid]["stops"]:
                stroke_hex = gradients[gid]["stops"][0]["color"]
            else:
                stroke_hex = "#1E293B"
        stroke_w = parse_float(st.get("stroke-width"), 1.0) if stroke_hex else 0.0
        stroke_op = parse_float(st.get("stroke-opacity"), 1.0) * elem_op
        if stroke_a is not None:
            stroke_op *= stroke_a

        return fill_hex, grad, max(0.0, min(1.0, fill_op)), stroke_hex, stroke_w, max(0.0, min(1.0, stroke_op))

    def _resolve_marker(attr_val: str | None, fallback_color: str | None) -> str:
        mid = _resolve_url_id(attr_val)
        if not mid:
            return "none"
        info = markers.get(mid)
        return info.get("arrow", "classic") if info else "classic"

    def _walk(
        el: etree._Element,
        parent_style: dict[str, str],
        parent_tf: Affine2D,
        layer_id: str,
    ) -> None:
        tag = _local_tag(el)
        if not tag or tag in SKIP_CONTAINERS:
            return

        st = _compute_style(el, parent_style, css_rules)
        if st.get("display", "").strip().lower() == "none":
            return
        if st.get("visibility", "").strip().lower() == "hidden":
            return
        if parse_float(st.get("opacity"), 1.0) <= 0.0:
            return

        tf = parent_tf @ Affine2D.parse(el.get("transform"))
        el_layer = el.get("id") if (tag == "g" and not layer_id and el.get("id")) else layer_id

        if tag in ("svg", "g", "a"):
            for child in el:
                _walk(child, st, tf, el_layer)
            return

        scale = tf.mean_scale()
        dashed, dash_pat = _parse_dash_pattern(st.get("stroke-dasharray"))

        if tag == "rect":
            x = parse_float(el.get("x"), 0.0)
            y = parse_float(el.get("y"), 0.0)
            w = parse_float(el.get("width"), 0.0)
            h = parse_float(el.get("height"), 0.0)
            if w <= 0 or h <= 0:
                return
            rx = parse_float(el.get("rx"), parse_float(el.get("ry"), 0.0))
            fill_hex, grad, fill_op, stroke_hex, stroke_w, stroke_op = _extract_paint(st)
            if not fill_hex and not stroke_hex and not grad:
                return

            if tf.is_axis_aligned():
                gx, gy = tf.apply(x, y)
                gx2, gy2 = tf.apply(x + w, y + h)
                gw, gh = abs(gx2 - gx), abs(gy2 - gy)
                gx, gy = min(gx, gx2), min(gy, gy2)

                # Detect full-canvas background backdrop rect
                if (
                    el_layer in ("layer-backdrop", "backdrop", "")
                    and not stroke_hex
                    and not grad
                    and gw >= vb_w * 0.98
                    and gh >= vb_h * 0.98
                    and abs(gx - vb_x) <= vb_w * 0.02
                    and abs(gy - vb_y) <= vb_h * 0.02
                ):
                    if fill_hex:
                        ir["canvas"]["background"] = fill_hex
                    return

                # Functional breathing zones in layer-backdrop
                if el_layer in ("layer-backdrop", "backdrop"):
                    ir["zones"].append(
                        {
                            "id": _next_id("zone"),
                            "layer": el_layer,
                            "x": round(gx, 2),
                            "y": round(gy, 2),
                            "width": round(gw, 2),
                            "height": round(gh, 2),
                            "rx": round(rx * scale, 2),
                            "fill": fill_hex,
                            "fill_opacity": round(fill_op, 3),
                            "gradient": grad,
                            "stroke": stroke_hex,
                            "stroke_width": round(stroke_w * scale, 2),
                            "stroke_opacity": round(stroke_op, 3),
                            "dashed": dashed,
                            "dash_pattern": dash_pat,
                            "accent_top": None,
                            "title": None,
                            "z_order": _next_z(),
                        }
                    )
                    return

                ir["nodes"].append(
                    {
                        "id": _next_id("node"),
                        "kind": "rounded_rect" if rx > 0.01 else "rect",
                        "layer": el_layer or "layer-structure",
                        "parent_zone": None,
                        "x": round(gx, 2),
                        "y": round(gy, 2),
                        "width": round(gw, 2),
                        "height": round(gh, 2),
                        "rx": round(rx * scale, 2),
                        "points": None,
                        "fill": fill_hex,
                        "fill_opacity": round(fill_op, 3),
                        "gradient": grad,
                        "stroke": stroke_hex,
                        "stroke_width": round(stroke_w * scale, 2),
                        "stroke_opacity": round(stroke_op, 3),
                        "dashed": dashed,
                        "dash_pattern": dash_pat,
                        "label": None,
                        "label_style": None,
                        "z_order": _next_z(),
                    }
                )
            else:
                corners = [
                    tf.apply(x, y),
                    tf.apply(x + w, y),
                    tf.apply(x + w, y + h),
                    tf.apply(x, y + h),
                ]
                xs = [pt[0] for pt in corners]
                ys = [pt[1] for pt in corners]
                ir["nodes"].append(
                    {
                        "id": _next_id("node"),
                        "kind": "polygon",
                        "layer": el_layer or "layer-structure",
                        "parent_zone": None,
                        "x": round(min(xs), 2),
                        "y": round(min(ys), 2),
                        "width": round(max(xs) - min(xs), 2),
                        "height": round(max(ys) - min(ys), 2),
                        "rx": 0.0,
                        "points": [[round(px, 2), round(py, 2)] for px, py in corners],
                        "fill": fill_hex,
                        "fill_opacity": round(fill_op, 3),
                        "gradient": grad,
                        "stroke": stroke_hex,
                        "stroke_width": round(stroke_w * scale, 2),
                        "stroke_opacity": round(stroke_op, 3),
                        "dashed": dashed,
                        "dash_pattern": dash_pat,
                        "label": None,
                        "label_style": None,
                        "z_order": _next_z(),
                    }
                )
            return

        if tag in ("circle", "ellipse"):
            cx = parse_float(el.get("cx"), 0.0)
            cy = parse_float(el.get("cy"), 0.0)
            if tag == "circle":
                rx = ry = parse_float(el.get("r"), 0.0)
            else:
                rx = parse_float(el.get("rx"), 0.0)
                ry = parse_float(el.get("ry"), 0.0)
            if rx <= 0 or ry <= 0:
                return
            fill_hex, grad, fill_op, stroke_hex, stroke_w, stroke_op = _extract_paint(st)
            if not fill_hex and not stroke_hex and not grad:
                return
            gx, gy = tf.apply(cx - rx, cy - ry)
            gx2, gy2 = tf.apply(cx + rx, cy + ry)
            gw, gh = abs(gx2 - gx), abs(gy2 - gy)
            ir["nodes"].append(
                {
                    "id": _next_id("node"),
                    "kind": "ellipse",
                    "layer": el_layer or "layer-structure",
                    "parent_zone": None,
                    "x": round(min(gx, gx2), 2),
                    "y": round(min(gy, gy2), 2),
                    "width": round(gw, 2),
                    "height": round(gh, 2),
                    "rx": 0.0,
                    "points": None,
                    "fill": fill_hex,
                    "fill_opacity": round(fill_op, 3),
                    "gradient": grad,
                    "stroke": stroke_hex,
                    "stroke_width": round(stroke_w * scale, 2),
                    "stroke_opacity": round(stroke_op, 3),
                    "dashed": dashed,
                    "dash_pattern": dash_pat,
                    "label": None,
                    "label_style": None,
                    "z_order": _next_z(),
                }
            )
            return

        if tag == "polygon":
            raw_pts = _parse_points_attr(el.get("points"))
            if len(raw_pts) < 3:
                return
            pts = [tf.apply(px, py) for px, py in raw_pts]
            fill_hex, grad, fill_op, stroke_hex, stroke_w, stroke_op = _extract_paint(st)
            if not fill_hex and not stroke_hex and not grad:
                return
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            ir["nodes"].append(
                {
                    "id": _next_id("node"),
                    "kind": "polygon",
                    "layer": el_layer or "layer-structure",
                    "parent_zone": None,
                    "x": round(min(xs), 2),
                    "y": round(min(ys), 2),
                    "width": round(max(xs) - min(xs), 2),
                    "height": round(max(ys) - min(ys), 2),
                    "rx": 0.0,
                    "points": [[round(px, 2), round(py, 2)] for px, py in pts],
                    "fill": fill_hex,
                    "fill_opacity": round(fill_op, 3),
                    "gradient": grad,
                    "stroke": stroke_hex,
                    "stroke_width": round(stroke_w * scale, 2),
                    "stroke_opacity": round(stroke_op, 3),
                    "dashed": dashed,
                    "dash_pattern": dash_pat,
                    "label": None,
                    "label_style": None,
                    "z_order": _next_z(),
                }
            )
            return

        if tag == "line":
            x1 = parse_float(el.get("x1"), 0.0)
            y1 = parse_float(el.get("y1"), 0.0)
            x2 = parse_float(el.get("x2"), 0.0)
            y2 = parse_float(el.get("y2"), 0.0)
            p1 = tf.apply(x1, y1)
            p2 = tf.apply(x2, y2)
            _, _, _, stroke_hex, stroke_w, stroke_op = _extract_paint(st, default_fill="none")
            if not stroke_hex or stroke_w <= 0:
                return
            start_arr = _resolve_marker(st.get("marker-start"), stroke_hex)
            end_arr = _resolve_marker(st.get("marker-end"), stroke_hex)
            ir["edges"].append(
                {
                    "id": _next_id("edge"),
                    "layer": el_layer or "layer-arrows",
                    "points": [[round(p1[0], 2), round(p1[1], 2)], [round(p2[0], 2), round(p2[1], 2)]],
                    "source_id": None,
                    "target_id": None,
                    "stroke": stroke_hex,
                    "stroke_width": round(stroke_w * scale, 2),
                    "stroke_opacity": round(stroke_op, 3),
                    "dashed": dashed,
                    "dash_pattern": dash_pat,
                    "start_arrow": start_arr,
                    "end_arrow": end_arr,
                    "curved": False,
                    "label": None,
                    "z_order": _next_z(),
                }
            )
            return

        if tag == "polyline":
            raw_pts = _parse_points_attr(el.get("points"))
            if len(raw_pts) < 2:
                return
            pts = simplify_collinear_points([tf.apply(px, py) for px, py in raw_pts])
            _, _, _, stroke_hex, stroke_w, stroke_op = _extract_paint(st, default_fill="none")
            if not stroke_hex or stroke_w <= 0:
                return
            ir["edges"].append(
                {
                    "id": _next_id("edge"),
                    "layer": el_layer or "layer-arrows",
                    "points": [[round(px, 2), round(py, 2)] for px, py in pts],
                    "source_id": None,
                    "target_id": None,
                    "stroke": stroke_hex,
                    "stroke_width": round(stroke_w * scale, 2),
                    "stroke_opacity": round(stroke_op, 3),
                    "dashed": dashed,
                    "dash_pattern": dash_pat,
                    "start_arrow": _resolve_marker(st.get("marker-start"), stroke_hex),
                    "end_arrow": _resolve_marker(st.get("marker-end"), stroke_hex),
                    "curved": False,
                    "label": None,
                    "z_order": _next_z(),
                }
            )
            return

        if tag == "path":
            d_str = el.get("d")
            if not d_str:
                return
            subpaths = parse_svg_path_d(d_str)
            if not subpaths:
                return
            fill_hex, grad, fill_op, stroke_hex, stroke_w, stroke_op = _extract_paint(st)
            start_arr = _resolve_marker(st.get("marker-start"), stroke_hex)
            end_arr = _resolve_marker(st.get("marker-end"), stroke_hex)

            for raw_pts, closed, has_curves in subpaths:
                pts = [tf.apply(px, py) for px, py in raw_pts]
                if not has_curves:
                    pts = simplify_collinear_points(pts)
                if len(pts) < 2:
                    continue
                is_filled_shape = (
                    (closed or (fill_hex is not None or grad is not None))
                    and start_arr == "none"
                    and end_arr == "none"
                    and len(pts) >= 3
                    and (fill_hex is not None or grad is not None)
                )
                if is_filled_shape:
                    xs = [pt[0] for pt in pts]
                    ys = [pt[1] for pt in pts]
                    if max(xs) - min(xs) > 0.1 and max(ys) - min(ys) > 0.1:
                        ir["nodes"].append(
                            {
                                "id": _next_id("node"),
                                "kind": "polygon",
                                "layer": el_layer or "layer-structure",
                                "parent_zone": None,
                                "x": round(min(xs), 2),
                                "y": round(min(ys), 2),
                                "width": round(max(xs) - min(xs), 2),
                                "height": round(max(ys) - min(ys), 2),
                                "rx": 0.0,
                                "points": [[round(px, 2), round(py, 2)] for px, py in pts],
                                "fill": fill_hex,
                                "fill_opacity": round(fill_op, 3),
                                "gradient": grad,
                                "stroke": stroke_hex,
                                "stroke_width": round(stroke_w * scale, 2),
                                "stroke_opacity": round(stroke_op, 3),
                                "dashed": dashed,
                                "dash_pattern": dash_pat,
                                "label": None,
                                "label_style": None,
                                "z_order": _next_z(),
                            }
                        )
                elif stroke_hex and stroke_w > 0:
                    ir["edges"].append(
                        {
                            "id": _next_id("edge"),
                            "layer": el_layer or "layer-arrows",
                            "points": [[round(px, 2), round(py, 2)] for px, py in pts],
                            "source_id": None,
                            "target_id": None,
                            "stroke": stroke_hex,
                            "stroke_width": round(stroke_w * scale, 2),
                            "stroke_opacity": round(stroke_op, 3),
                            "dashed": dashed,
                            "dash_pattern": dash_pat,
                            "start_arrow": start_arr,
                            "end_arrow": end_arr,
                            "curved": has_curves,
                            "label": None,
                            "z_order": _next_z(),
                        }
                    )
            return

        if tag == "image":
            href = el.get("href") or el.get(XLINK_HREF) or ""
            if not href:
                return
            x = parse_float(el.get("x"), 0.0)
            y = parse_float(el.get("y"), 0.0)
            w = parse_float(el.get("width"), 0.0)
            h = parse_float(el.get("height"), 0.0)
            if w <= 0 or h <= 0:
                return
            gx, gy = tf.apply(x, y)
            gx2, gy2 = tf.apply(x + w, y + h)
            gw, gh = abs(gx2 - gx), abs(gy2 - gy)
            gx, gy = min(gx, gx2), min(gy, gy2)

            if href.lower().startswith("data:"):
                _, img_w, img_h, b64_clean = normalize_raster_to_png(data_uri_or_b64=href)
            elif not href.lower().startswith(("http://", "https://")):
                _, img_w, img_h, b64_clean = normalize_raster_to_png(
                    source_path=href, base_dir=p.parent
                )
            else:
                raise ValueError(f"External HTTP image URL forbidden in Pool A SVG: {href}")

            ir["images"].append(
                {
                    "id": _next_id("img"),
                    "layer": el_layer or "layer-media-or-data",
                    "x": round(gx, 2),
                    "y": round(gy, 2),
                    "width": round(gw, 2),
                    "height": round(gh, 2),
                    "pixel_width": img_w,
                    "pixel_height": img_h,
                    "mime_type": "image/png",
                    "data_base64": b64_clean,
                    "source_path": None,
                    "source_fig": el.get("data-source-fig") or el.get("data-art-mode"),
                    "preserve_aspect": el.get("preserveAspectRatio", "xMidYMid meet"),
                    "z_order": _next_z(),
                }
            )
            return

        if tag == "text":
            extracted = _extract_text_lines(el, st, css_rules, tf)
            for lbl in extracted:
                lbl["id"] = _next_id("lbl")
                lbl["layer"] = el_layer or "layer-annotations"
                lbl["z_order"] = _next_z()
                ir["labels"].append(lbl)
            return

    _walk(root, {}, Affine2D(), "")
    return ir


# =============================================================================
# 6. Shared Render-Order Preparation Helpers
# =============================================================================


def _collect_ordered_items(ir: dict[str, Any]) -> list[tuple[int, str, dict[str, Any]]]:
    """Flatten zones/nodes/images/edges/labels in deterministic z-order."""
    default_base = {"zone": 1000, "node": 2000, "image": 3000, "edge": 4000, "label": 5000}
    mapping = [
        ("zone", ir.get("zones", [])),
        ("node", ir.get("nodes", [])),
        ("image", ir.get("images", [])),
        ("edge", ir.get("edges", [])),
        ("label", ir.get("labels", [])),
    ]
    items: list[tuple[int, int, str, dict[str, Any]]] = []
    seq = 0
    for kind, lst in mapping:
        for obj in lst:
            seq += 1
            z = obj.get("z_order")
            z_key = int(z) if isinstance(z, (int, float)) else (default_base[kind] + seq)
            items.append((z_key, seq, kind, obj))
    items.sort(key=lambda t: (t[0], t[1]))
    return [(z_key, kind, obj) for z_key, _, kind, obj in items]


_UNICODE_SCRIPT_CHARS = frozenset(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ"
)
PPTX_SUPERSCRIPT_WIDTH_PAD_FRAC = 0.14


def _label_has_script_runs(lbl: dict[str, Any], spans: list[dict[str, Any]]) -> bool:
    """Detect superscript/subscript runs (`baseline-shift`, `dy`, or Unicode `²³⁻¹` etc.)."""
    raw_text = str(lbl.get("text") or "")
    if any(ch in _UNICODE_SCRIPT_CHARS for ch in raw_text):
        return True
    for sp in spans:
        script = str(sp.get("script") or "normal").strip().lower()
        if script in ("super", "sup", "sub"):
            return True
        bshift = str(sp.get("baseline-shift") or sp.get("baseline_shift") or "").strip().lower()
        if bshift in ("super", "sup", "sub"):
            return True
        if abs(float(sp.get("dy") or 0.0)) >= 1.5:
            return True
        stxt = str(sp.get("text") or "")
        if any(ch in _UNICODE_SCRIPT_CHARS for ch in stxt):
            return True
    return False


def _compute_label_box(lbl: dict[str, Any]) -> tuple[float, float, float, float, list[dict[str, Any]]]:
    """Compute top-left (left_x, top_y, box_w, box_h) and normalized spans for a label."""
    base_fs = float(lbl.get("font_size") or 14.0)
    spans = lbl.get("spans")
    if not spans:
        spans = [
            {
                "text": str(lbl.get("text") or ""),
                "font_size": base_fs,
                "bold": bool(lbl.get("bold", False)),
                "italic": bool(lbl.get("italic", False)),
                "color": lbl.get("color") or "#1E293B",
                "script": "normal",
                "dx": 0.0,
                "dy": 0.0,
            }
        ]
    meas_w, meas_h, meas_asc = measure_spans_px(spans, base_fs)
    pad_w = max(8.0, meas_w * 0.12 + 4.0)
    box_w = float(lbl["width"]) if lbl.get("width") else (meas_w + pad_w)
    box_h = float(lbl["height"]) if lbl.get("height") else max(meas_h * 1.18, base_fs * 1.32)

    x = float(lbl["x"])
    y = float(lbl["y"])
    anchor = str(lbl.get("anchor") or "start").lower()
    baseline = str(lbl.get("baseline") or "alphabetic").lower()

    if anchor == "middle":
        left_x = x - box_w * 0.5
    elif anchor == "end":
        left_x = x - box_w
    else:
        left_x = x

    if baseline == "middle":
        top_y = y - box_h * 0.5
    elif baseline == "hanging":
        top_y = y
    else:
        # Alphabetic baseline sits ~meas_asc below top of glyph box
        pad_top = max(0.0, (box_h - meas_h) * 0.5)
        top_y = y - meas_asc - pad_top

    return left_x, top_y, box_w, box_h, spans


def _build_node_centers(ir: dict[str, Any]) -> dict[str, tuple[float, float, float, float]]:
    """Map node/zone/image ID -> (x, y, w, h) for IR edges specifying source_id/target_id."""
    boxes: dict[str, tuple[float, float, float, float]] = {}
    for sec in ("zones", "nodes", "images"):
        for item in ir.get(sec, []):
            boxes[item["id"]] = (
                float(item.get("x", 0.0)),
                float(item.get("y", 0.0)),
                float(item.get("width", 0.0)),
                float(item.get("height", 0.0)),
            )
    return boxes


def _resolve_edge_points(
    edge: dict[str, Any], node_boxes: dict[str, tuple[float, float, float, float]]
) -> list[tuple[float, float]]:
    """Resolve explicit edge points, or anchor to source_id/target_id boundary centers."""
    raw = edge.get("points") or []
    pts = [(float(p[0]), float(p[1])) for p in raw]
    src_id = edge.get("source_id")
    tgt_id = edge.get("target_id")
    if len(pts) >= 2:
        return pts
    if src_id in node_boxes and tgt_id in node_boxes:
        sx, sy, sw, sh = node_boxes[src_id]
        tx, ty, tw, th = node_boxes[tgt_id]
        scx, scy = sx + sw * 0.5, sy + sh * 0.5
        tcx, tcy = tx + tw * 0.5, ty + th * 0.5
        dx, dy = tcx - scx, tcy - scy
        if abs(dx) >= abs(dy):
            p1 = (sx + sw if dx >= 0 else sx, scy)
            p2 = (tx if dx >= 0 else tx + tw, tcy)
        else:
            p1 = (scx, sy + sh if dy >= 0 else sy)
            p2 = (tcx, ty if dy >= 0 else ty + th)
        return [p1, *pts, p2]
    return pts


# =============================================================================
# 7. Native `.drawio` Exporter (Uncompressed Standard mxGraph XML)
# =============================================================================


def _spans_to_drawio_html(spans: list[dict[str, Any]], base_color: str, base_bold: bool, base_italic: bool) -> str:
    parts: list[str] = []
    for sp in spans:
        txt = html.escape(str(sp.get("text", "")), quote=False)
        if not txt:
            continue
        script = str(sp.get("script") or "normal")
        col = sp.get("color") or base_color
        bold = bool(sp.get("bold", base_bold))
        italic = bool(sp.get("italic", base_italic))
        frag = txt
        if script == "super":
            frag = f"<sup>{frag}</sup>"
        elif script == "sub":
            frag = f"<sub>{frag}</sub>"
        if bold and not base_bold:
            frag = f"<b>{frag}</b>"
        elif not bold and base_bold:
            frag = f"<span style=\"font-weight:normal\">{frag}</span>"
        if italic and not base_italic:
            frag = f"<i>{frag}</i>"
        if col and col.upper() != (base_color or "").upper():
            frag = f"<font color=\"{col}\">{frag}</font>"
        parts.append(frag)
    return "".join(parts)


def _gradient_direction_drawio(angle_deg: float) -> str:
    a = angle_deg % 360.0
    if 45.0 <= a < 135.0:
        return "south"
    if 135.0 <= a < 225.0:
        return "west"
    if 225.0 <= a < 315.0:
        return "north"
    return "east"


def _drawio_fill_stroke_style(obj: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    grad = obj.get("gradient")
    fill = obj.get("fill")
    if grad and grad.get("stops"):
        stops = grad["stops"]
        tokens.append(f"fillColor={stops[0]['color']}")
        tokens.append(f"gradientColor={stops[-1]['color']}")
        tokens.append(f"gradientDirection={_gradient_direction_drawio(float(grad.get('angle_deg', 0.0)))}")
    elif fill:
        tokens.append(f"fillColor={fill}")
    else:
        tokens.append("fillColor=none")

    fill_op = float(obj.get("fill_opacity", 1.0))
    if fill_op < 0.995:
        tokens.append(f"fillOpacity={int(round(fill_op * 100))}")

    stroke = obj.get("stroke")
    stroke_w = float(obj.get("stroke_width", 0.0))
    if stroke and stroke_w > 0:
        tokens.append(f"strokeColor={stroke}")
        tokens.append(f"strokeWidth={round(stroke_w, 2)}")
        stroke_op = float(obj.get("stroke_opacity", 1.0))
        if stroke_op < 0.995:
            tokens.append(f"strokeOpacity={int(round(stroke_op * 100))}")
        if obj.get("dashed"):
            tokens.append("dashed=1")
            dp = obj.get("dash_pattern")
            if dp:
                tokens.append("dashPattern=" + " ".join(str(round(v, 1)) for v in dp[:4]))
    else:
        tokens.append("strokeColor=none")

    return tokens


def export_ir_to_drawio(ir: dict[str, Any], out_drawio_path: str | Path) -> dict[str, Any]:
    """Export canonical RoadmapIR to uncompressed standard diagrams.net / mxGraph XML."""
    canvas = ir["canvas"]
    vb_x = float(canvas.get("x", 0.0))
    vb_y = float(canvas.get("y", 0.0))
    vb_w = float(canvas["width"])
    vb_h = float(canvas["height"])
    bg = canvas.get("background") or "#FFFFFF"
    base_dir = Path(ir.get("_meta", {}).get("base_dir", "."))

    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mxfile = etree.Element(
        "mxfile",
        host="scansci-svg",
        modified=now_iso,
        agent="export_roadmap_editable.py/1.0",
        version="24.0.0",
        type="device",
    )
    diagram = etree.SubElement(
        mxfile,
        "diagram",
        id="roadmap-diagram-1",
        name=str(ir.get("title") or "Technical Roadmap"),
    )
    model = etree.SubElement(
        diagram,
        "mxGraphModel",
        dx=str(int(round(vb_w + 140))),
        dy=str(int(round(vb_h + 100))),
        grid="1",
        gridSize="10",
        guides="1",
        tooltips="1",
        connect="1",
        arrows="1",
        fold="1",
        page="1",
        pageScale="1",
        pageWidth=str(int(round(vb_w))),
        pageHeight=str(int(round(vb_h))),
        background=bg,
        math="0",
        shadow="0",
    )
    root_el = etree.SubElement(model, "root")
    etree.SubElement(root_el, "mxCell", id="0")
    etree.SubElement(root_el, "mxCell", id="1", parent="0")

    # Track IR id -> mxCell id for connected edges
    ir_to_cell_id: dict[str, str] = {}
    used_cell_ids: set[str] = {"0", "1"}
    extra_counter = 0

    def _alloc_id(preferred: str | None = None) -> str:
        nonlocal extra_counter
        if preferred:
            cand = re.sub(r"[^a-zA-Z0-9_-]", "_", preferred)
            if cand and cand not in used_cell_ids:
                used_cell_ids.add(cand)
                return cand
        while True:
            extra_counter += 1
            cand = f"cell_{extra_counter}"
            if cand not in used_cell_ids:
                used_cell_ids.add(cand)
                return cand

    def _cx(x: float) -> str:
        return f"{round(x - vb_x, 2)}"

    def _cy(y: float) -> str:
        return f"{round(y - vb_y, 2)}"

    node_boxes = _build_node_centers(ir)
    counts = {"zones": 0, "nodes": 0, "images": 0, "edges": 0, "labels": 0}

    for _, kind, obj in _collect_ordered_items(ir):
        if kind == "zone":
            cid = _alloc_id(obj.get("id"))
            ir_to_cell_id[obj["id"]] = cid
            rx = float(obj.get("rx", 0.0))
            style_parts = ["whiteSpace=wrap", "html=1"]
            if rx > 0.01:
                style_parts.extend(["rounded=1", "absoluteArcSize=1", f"arcSize={int(round(rx * 2))}"])
            else:
                style_parts.append("rounded=0")
            style_parts.extend(_drawio_fill_stroke_style(obj))
            if obj.get("title"):
                style_parts.extend(
                    ["verticalAlign=top", "align=left", "spacingLeft=10", "spacingTop=8",
                     "fontFamily=Arial", "fontSize=16", "fontStyle=1", "fontColor=#1E293B"]
                )
            cell = etree.SubElement(
                root_el,
                "mxCell",
                id=cid,
                value=html.escape(str(obj["title"])) if obj.get("title") else "",
                style=";".join(style_parts) + ";",
                vertex="1",
                parent="1",
            )
            etree.SubElement(
                cell,
                "mxGeometry",
                x=_cx(float(obj["x"])),
                y=_cy(float(obj["y"])),
                width=str(round(float(obj["width"]), 2)),
                height=str(round(float(obj["height"]), 2)),
                **{"as": "geometry"},
            )
            counts["zones"] += 1

            # Optional IR top accent bar
            acc = obj.get("accent_top")
            if isinstance(acc, dict) and acc.get("color"):
                acid = _alloc_id(f"{obj['id']}_accent")
                acw = float(acc.get("width", 4.0))
                ac_style = (
                    f"endArrow=none;startArrow=none;html=1;strokeColor={acc['color']};"
                    f"strokeWidth={round(acw, 2)};rounded=0;"
                )
                acell = etree.SubElement(
                    root_el, "mxCell", id=acid, value="", style=ac_style, edge="1", parent="1"
                )
                ageom = etree.SubElement(acell, "mxGeometry", relative="1", **{"as": "geometry"})
                etree.SubElement(
                    ageom, "mxPoint", x=_cx(float(obj["x"])), y=_cy(float(obj["y"])), **{"as": "sourcePoint"}
                )
                etree.SubElement(
                    ageom,
                    "mxPoint",
                    x=_cx(float(obj["x"]) + float(obj["width"])),
                    y=_cy(float(obj["y"])),
                    **{"as": "targetPoint"},
                )
                counts["edges"] += 1

        elif kind == "node":
            cid = _alloc_id(obj.get("id"))
            ir_to_cell_id[obj["id"]] = cid
            nkind = str(obj.get("kind", "rect"))
            x = float(obj["x"])
            y = float(obj["y"])
            w = max(0.5, float(obj["width"]))
            h = max(0.5, float(obj["height"]))
            style_parts = ["whiteSpace=wrap", "html=1"]

            if nkind == "ellipse":
                style_parts.insert(0, "ellipse")
            elif nkind == "polygon" and obj.get("points"):
                pts = obj["points"]
                rel_coords = []
                for px, py in pts:
                    nx = max(0.0, min(1.0, (float(px) - x) / w))
                    ny = max(0.0, min(1.0, (float(py) - y) / h))
                    rel_coords.append(f"[{round(nx, 4)},{round(ny, 4)}]")
                style_parts.insert(0, "shape=mxgraph.basic.polygon")
                style_parts.insert(1, f"polyCoords=[{','.join(rel_coords)}]")
                style_parts.insert(2, "polyline=0")
            else:
                rx = float(obj.get("rx", 0.0))
                if nkind == "rounded_rect" or rx > 0.01:
                    style_parts.extend(["rounded=1", "absoluteArcSize=1", f"arcSize={int(round(max(2.0, rx * 2)))}"])
                else:
                    style_parts.append("rounded=0")

            style_parts.extend(_drawio_fill_stroke_style(obj))

            val_html = ""
            if obj.get("label"):
                lstyle = obj.get("label_style") or {}
                l_fs = float(lstyle.get("font_size", 15.0))
                l_col = lstyle.get("color", "#1E293B")
                l_bold = bool(lstyle.get("bold", False))
                l_italic = bool(lstyle.get("italic", False))
                l_align = lstyle.get("align", "center")
                fstyle_bits = (1 if l_bold else 0) | (2 if l_italic else 0)
                style_parts.extend(
                    [
                        "fontFamily=Arial",
                        f"fontSize={round(l_fs, 1)}",
                        f"fontColor={l_col}",
                        f"fontStyle={fstyle_bits}",
                        f"align={l_align}",
                        "verticalAlign=middle",
                    ]
                )
                val_html = html.escape(str(obj["label"])).replace("\n", "<br>")

            cell = etree.SubElement(
                root_el,
                "mxCell",
                id=cid,
                value=val_html,
                style=";".join(style_parts) + ";",
                vertex="1",
                parent="1",
            )
            etree.SubElement(
                cell,
                "mxGeometry",
                x=_cx(x),
                y=_cy(y),
                width=str(round(w, 2)),
                height=str(round(h, 2)),
                **{"as": "geometry"},
            )
            counts["nodes"] += 1

        elif kind == "image":
            cid = _alloc_id(obj.get("id"))
            ir_to_cell_id[obj["id"]] = cid
            png_bytes, img_w, img_h, _ = normalize_raster_to_png(
                data_uri_or_b64=obj.get("data_base64"),
                source_path=obj.get("source_path"),
                base_dir=base_dir,
            )
            draw_x, draw_y, draw_w, draw_h, final_png = fit_image_placement(
                float(obj["x"]),
                float(obj["y"]),
                float(obj["width"]),
                float(obj["height"]),
                img_w,
                img_h,
                preserve_aspect=str(obj.get("preserve_aspect") or "xMidYMid meet"),
                png_bytes=png_bytes,
            )
            assert final_png is not None
            b64_clean = base64.b64encode(final_png).decode("ascii")
            # CRITICAL diagrams.net syntax: OMIT `;base64` inside mxGraph style string!
            style_str = (
                "shape=image;verticalLabelPosition=bottom;labelBackgroundColor=default;"
                f"verticalAlign=top;aspect=fixed;imageAspect=0;image=data:image/png,{b64_clean};"
            )
            cell = etree.SubElement(
                root_el,
                "mxCell",
                id=cid,
                value="",
                style=style_str,
                vertex="1",
                parent="1",
            )
            etree.SubElement(
                cell,
                "mxGeometry",
                x=_cx(draw_x),
                y=_cy(draw_y),
                width=str(round(draw_w, 2)),
                height=str(round(draw_h, 2)),
                **{"as": "geometry"},
            )
            counts["images"] += 1

        elif kind == "edge":
            cid = _alloc_id(obj.get("id"))
            pts = _resolve_edge_points(obj, node_boxes)
            if len(pts) < 2:
                continue
            stroke = obj.get("stroke") or "#1D6FA5"
            stroke_w = float(obj.get("stroke_width", 2.0))
            end_arr = str(obj.get("end_arrow") or "none")
            start_arr = str(obj.get("start_arrow") or "none")
            curved = bool(obj.get("curved", False))

            style_parts = [
                "edgeStyle=none",
                "html=1",
                f"strokeColor={stroke}",
                f"strokeWidth={round(stroke_w, 2)}",
                f"endArrow={end_arr}",
                f"endFill={'1' if end_arr != 'none' else '0'}",
                f"startArrow={start_arr}",
                f"startFill={'1' if start_arr != 'none' else '0'}",
            ]
            if curved:
                style_parts.append("curved=1")
            elif len(pts) > 2:
                style_parts.append("rounded=1")
            else:
                style_parts.append("rounded=0")

            stroke_op = float(obj.get("stroke_opacity", 1.0))
            if stroke_op < 0.995:
                style_parts.append(f"strokeOpacity={int(round(stroke_op * 100))}")
            if obj.get("dashed"):
                style_parts.append("dashed=1")
                dp = obj.get("dash_pattern")
                if dp:
                    style_parts.append("dashPattern=" + " ".join(str(round(v, 1)) for v in dp[:4]))

            attrs: dict[str, str] = {
                "id": cid,
                "value": html.escape(str(obj["label"])) if obj.get("label") else "",
                "style": ";".join(style_parts) + ";",
                "edge": "1",
                "parent": "1",
            }
            src_cell = ir_to_cell_id.get(str(obj.get("source_id") or ""))
            tgt_cell = ir_to_cell_id.get(str(obj.get("target_id") or ""))
            if src_cell and tgt_cell and not obj.get("points"):
                attrs["source"] = src_cell
                attrs["target"] = tgt_cell

            cell = etree.SubElement(root_el, "mxCell", **attrs)
            geom = etree.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
            if "source" not in attrs:
                etree.SubElement(
                    geom, "mxPoint", x=_cx(pts[0][0]), y=_cy(pts[0][1]), **{"as": "sourcePoint"}
                )
            if "target" not in attrs:
                etree.SubElement(
                    geom, "mxPoint", x=_cx(pts[-1][0]), y=_cy(pts[-1][1]), **{"as": "targetPoint"}
                )
            if len(pts) > 2:
                arr = etree.SubElement(geom, "Array", **{"as": "points"})
                for wx, wy in pts[1:-1]:
                    etree.SubElement(arr, "mxPoint", x=_cx(wx), y=_cy(wy))
            counts["edges"] += 1

        elif kind == "label":
            cid = _alloc_id(obj.get("id"))
            left_x, top_y, box_w, box_h, spans = _compute_label_box(obj)
            anchor = str(obj.get("anchor") or "start").lower()
            align_map = {"start": "left", "middle": "center", "end": "right"}
            align = align_map.get(anchor, "left")
            base_fs = float(obj.get("font_size") or 14.0)
            base_col = obj.get("color") or "#1E293B"
            base_bold = bool(obj.get("bold", False))
            base_italic = bool(obj.get("italic", False))
            fstyle_bits = (1 if base_bold else 0) | (2 if base_italic else 0)

            style_parts = [
                "text",
                "html=1",
                "strokeColor=none",
                "fillColor=none",
                f"align={align}",
                "verticalAlign=middle",
                "whiteSpace=nowrap",
                "rounded=0",
                "fontFamily=Arial",
                f"fontSize={round(base_fs, 1)}",
                f"fontColor={base_col}",
                f"fontStyle={fstyle_bits}",
                "spacing=0",
                "spacingTop=0",
                "spacingBottom=0",
                "spacingLeft=0",
                "spacingRight=0",
            ]
            rot = float(obj.get("rotation_deg", 0.0) or 0.0)
            if abs(rot) > 0.1:
                style_parts.append(f"rotation={round(rot, 1)}")

            val_html = _spans_to_drawio_html(spans, base_col, base_bold, base_italic)
            cell = etree.SubElement(
                root_el,
                "mxCell",
                id=cid,
                value=val_html,
                style=";".join(style_parts) + ";",
                vertex="1",
                parent="1",
            )
            etree.SubElement(
                cell,
                "mxGeometry",
                x=_cx(left_x),
                y=_cy(top_y),
                width=str(round(box_w, 2)),
                height=str(round(box_h, 2)),
                **{"as": "geometry"},
            )
            counts["labels"] += 1

    out_p = Path(out_drawio_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = etree.tostring(mxfile, xml_declaration=True, encoding="UTF-8", pretty_print=True)
    out_p.write_bytes(xml_bytes)
    return {"path": str(out_p), "counts": counts}


# =============================================================================
# 8. Native `.pptx` Exporter (16:9 DrawingML via python-pptx)
# =============================================================================


def _set_fill_alpha(fill_obj: Any, opacity: float) -> None:
    """Attach OOXML <a:alpha val='...'/> to a solid fill's srgbClr."""
    if opacity >= 0.995:
        return
    spPr = fill_obj._xPr
    srgb = spPr.find(".//{%s}solidFill/{%s}srgbClr" % (A_NS, A_NS))
    if srgb is not None:
        for existing in list(srgb.findall("{%s}alpha" % A_NS)):
            srgb.remove(existing)
        alpha_el = etree.SubElement(srgb, qn("a:alpha"))
        alpha_el.set("val", str(max(0, min(100000, int(round(opacity * 100000))))))


def _set_line_alpha(ln_el: etree._Element, opacity: float) -> None:
    if opacity >= 0.995:
        return
    srgb = ln_el.find(".//{%s}solidFill/{%s}srgbClr" % (A_NS, A_NS))
    if srgb is not None:
        for existing in list(srgb.findall("{%s}alpha" % A_NS)):
            srgb.remove(existing)
        alpha_el = etree.SubElement(srgb, qn("a:alpha"))
        alpha_el.set("val", str(max(0, min(100000, int(round(opacity * 100000))))))


def _apply_ooxml_gradient_fill(shape: Any, grad: dict[str, Any]) -> None:
    """Replace shape fill with native multi-stop DrawingML <a:gradFill>."""
    stops = grad.get("stops") or []
    if not stops:
        return
    spPr = shape._element.spPr
    for tag_name in ("noFill", "solidFill", "gradFill", "blipFill", "pattFill", "grpFill"):
        old = spPr.find(qn(f"a:{tag_name}"))
        if old is not None:
            spPr.remove(old)

    grad_el = etree.Element(qn("a:gradFill"))
    gs_lst = etree.SubElement(grad_el, qn("a:gsLst"))
    for st in stops:
        pos = max(0, min(100000, int(round(float(st.get("offset", 0.0)) * 100000))))
        gs = etree.SubElement(gs_lst, qn("a:gs"), pos=str(pos))
        col_hex = (st.get("color") or "#888888").lstrip("#").upper()
        srgb = etree.SubElement(gs, qn("a:srgbClr"), val=col_hex)
        op = float(st.get("opacity", 1.0))
        if op < 0.995:
            etree.SubElement(srgb, qn("a:alpha"), val=str(max(0, min(100000, int(round(op * 100000))))))

    ang = int(round((float(grad.get("angle_deg", 0.0)) % 360.0) * 60000))
    etree.SubElement(grad_el, qn("a:lin"), ang=str(ang), scaled="1")

    # Insert in strict CT_ShapeProperties order: immediately before <a:ln> or <a:effectLst>
    insert_before = None
    for child in spPr:
        local = etree.QName(child).localname
        if local in ("ln", "effectLst", "effectDag", "scene3d", "sp3d", "extLst"):
            insert_before = child
            break
    if insert_before is not None:
        spPr.insert(list(spPr).index(insert_before), grad_el)
    else:
        spPr.append(grad_el)


def _apply_ooxml_line_arrows(
    ln_el: etree._Element, start_arrow: str = "none", end_arrow: str = "none"
) -> None:
    """Attach ECMA-376 ordered <a:headEnd> and <a:tailEnd> arrowheads to <a:ln>."""
    arrow_map = {
        "classic": "triangle",
        "block": "triangle",
        "open": "arrow",
        "stealth": "stealth",
        "oval": "oval",
        "diamond": "diamond",
    }
    for tag_name in ("headEnd", "tailEnd"):
        old = ln_el.find(qn(f"a:{tag_name}"))
        if old is not None:
            ln_el.remove(old)

    def _insert_before_ext(el: etree._Element) -> None:
        ext = ln_el.find(qn("a:extLst"))
        if ext is not None:
            ln_el.insert(list(ln_el).index(ext), el)
        else:
            ln_el.append(el)

    if start_arrow and start_arrow != "none":
        a_type = arrow_map.get(start_arrow, "triangle")
        _insert_before_ext(etree.Element(qn("a:headEnd"), type=a_type, w="med", len="med"))
    if end_arrow and end_arrow != "none":
        a_type = arrow_map.get(end_arrow, "triangle")
        _insert_before_ext(etree.Element(qn("a:tailEnd"), type=a_type, w="med", len="med"))


def _polyline_midpoint(pts: list[tuple[float, float]]) -> tuple[float, float]:
    """Return the exact arc-length midpoint along a polyline."""
    if not pts:
        return (0.0, 0.0)
    if len(pts) == 1:
        return pts[0]
    seg_lens = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(seg_lens)
    if total < 1e-6:
        return pts[0]
    half = total * 0.5
    acc = 0.0
    for i, sl in enumerate(seg_lens):
        if acc + sl >= half and sl > 1e-6:
            t = (half - acc) / sl
            return (
                pts[i][0] + t * (pts[i + 1][0] - pts[i][0]),
                pts[i][1] + t * (pts[i + 1][1] - pts[i][1]),
            )
        acc += sl
    return pts[-1]


def _disable_shape_shadow(shape: Any) -> None:
    """Explicitly strip theme drop-shadows in both PowerPoint and LibreOffice Impress."""
    shape.shadow.inherit = False
    el = shape._element
    spPr = el.find(qn("p:spPr"))
    if spPr is not None and spPr.find(qn("a:effectLst")) is None:
        eff = etree.Element(qn("a:effectLst"))
        ext = spPr.find(qn("a:extLst"))
        if ext is not None:
            spPr.insert(list(spPr).index(ext), eff)
        else:
            spPr.append(eff)
    style_el = el.find(qn("p:style"))
    if style_el is not None:
        eff_ref = style_el.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")


def _apply_shape_fill_and_stroke(
    shape: Any,
    obj: dict[str, Any],
    pt_scale: float,
) -> None:
    _disable_shape_shadow(shape)
    grad = obj.get("gradient")
    fill = obj.get("fill")
    if grad and grad.get("stops"):
        _apply_ooxml_gradient_fill(shape, grad)
    elif fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = hex_to_rgbcolor(fill)
        _set_fill_alpha(shape.fill, float(obj.get("fill_opacity", 1.0)))
    else:
        shape.fill.background()

    stroke = obj.get("stroke")
    stroke_w = float(obj.get("stroke_width", 0.0))
    if stroke and stroke_w > 0:
        shape.line.color.rgb = hex_to_rgbcolor(stroke)
        shape.line.width = Pt(max(0.25, stroke_w * pt_scale))
        if obj.get("dashed"):
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        _set_line_alpha(shape.line._get_or_add_ln(), float(obj.get("stroke_opacity", 1.0)))
    else:
        shape.line.fill.background()


def export_ir_to_pptx(ir: dict[str, Any], out_pptx_path: str | Path) -> dict[str, Any]:
    """Export canonical RoadmapIR to a native editable 16:9 PowerPoint (.pptx) slide."""
    canvas = ir["canvas"]
    vb_x = float(canvas.get("x", 0.0))
    vb_y = float(canvas.get("y", 0.0))
    vb_w = float(canvas["width"])
    vb_h = float(canvas["height"])
    bg = canvas.get("background") or "#FFFFFF"
    base_dir = Path(ir.get("_meta", {}).get("base_dir", "."))

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_WIDTH_IN)
    prs.slide_height = Inches(SLIDE_HEIGHT_IN)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Explicit solid slide background
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = hex_to_rgbcolor(bg)

    # Uniform scale mapping viewBox into 16:9 slide with clean margins
    avail_w = SLIDE_WIDTH_IN - 2.0 * SLIDE_MARGIN_X_IN
    avail_h = SLIDE_HEIGHT_IN - 2.0 * SLIDE_MARGIN_Y_IN
    scale_in = min(avail_w / vb_w, avail_h / vb_h)
    offset_x = (SLIDE_WIDTH_IN - vb_w * scale_in) * 0.5
    offset_y = (SLIDE_HEIGHT_IN - vb_h * scale_in) * 0.5
    pt_scale = scale_in * 72.0  # SVG user units -> typographic points

    def tx(x: float) -> int:
        return int(round(Inches(offset_x + (x - vb_x) * scale_in)))

    def ty(y: float) -> int:
        return int(round(Inches(offset_y + (y - vb_y) * scale_in)))

    def tw(w: float) -> int:
        return max(1, int(round(Inches(w * scale_in))))

    def th(h: float) -> int:
        return max(1, int(round(Inches(h * scale_in))))

    node_boxes = _build_node_centers(ir)
    counts = {"zones": 0, "nodes": 0, "images": 0, "edges": 0, "labels": 0, "script_padded_labels": 0}
    slide_w_emu = int(prs.slide_width)

    for _, kind, obj in _collect_ordered_items(ir):
        if kind == "zone":
            rx = float(obj.get("rx", 0.0))
            shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rx > 0.01 else MSO_SHAPE.RECTANGLE
            sp = slide.shapes.add_shape(
                shape_type,
                tx(float(obj["x"])),
                ty(float(obj["y"])),
                tw(float(obj["width"])),
                th(float(obj["height"])),
            )
            if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE and len(sp.adjustments) > 0:
                sp.adjustments[0] = min(
                    0.5, rx / max(min(float(obj["width"]), float(obj["height"])), 1e-3)
                )
            _apply_shape_fill_and_stroke(sp, obj, pt_scale)
            if obj.get("title"):
                tf = sp.text_frame
                tf.word_wrap = True
                tf.vertical_anchor = MSO_ANCHOR.TOP
                tf.margin_left = Inches(0.10)
                tf.margin_top = Inches(0.08)
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT
                r = p.add_run()
                r.text = str(obj["title"])
                r.font.name = "Arial"
                r.font.size = Pt(max(6.0, 16.0 * pt_scale))
                r.font.bold = True
                r.font.color.rgb = hex_to_rgbcolor("#1E293B")
            counts["zones"] += 1

            acc = obj.get("accent_top")
            if isinstance(acc, dict) and acc.get("color"):
                conn = slide.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT,
                    tx(float(obj["x"])),
                    ty(float(obj["y"])),
                    tx(float(obj["x"]) + float(obj["width"])),
                    ty(float(obj["y"])),
                )
                _disable_shape_shadow(conn)
                conn.line.color.rgb = hex_to_rgbcolor(acc["color"])
                conn.line.width = Pt(max(0.5, float(acc.get("width", 4.0)) * pt_scale))
                counts["edges"] += 1

        elif kind == "node":
            nkind = str(obj.get("kind", "rect"))
            x, y = float(obj["x"]), float(obj["y"])
            w, h = max(0.5, float(obj["width"])), max(0.5, float(obj["height"]))

            if nkind == "polygon" and obj.get("points") and len(obj["points"]) >= 3:
                pts = obj["points"]
                fb = slide.shapes.build_freeform(tx(float(pts[0][0])), ty(float(pts[0][1])))
                fb.add_line_segments(
                    [(tx(float(px)), ty(float(py))) for px, py in pts[1:]], close=True
                )
                sp = fb.convert_to_shape()
            else:
                rx = float(obj.get("rx", 0.0))
                if nkind == "ellipse":
                    shape_type = MSO_SHAPE.OVAL
                elif nkind == "rounded_rect" or rx > 0.01:
                    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE
                else:
                    shape_type = MSO_SHAPE.RECTANGLE
                sp = slide.shapes.add_shape(shape_type, tx(x), ty(y), tw(w), th(h))
                if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE and len(sp.adjustments) > 0:
                    sp.adjustments[0] = min(0.5, rx / max(min(w, h), 1e-3))

            _apply_shape_fill_and_stroke(sp, obj, pt_scale)

            if obj.get("label"):
                lstyle = obj.get("label_style") or {}
                l_fs = float(lstyle.get("font_size", 15.0))
                l_col = lstyle.get("color", "#1E293B")
                l_bold = bool(lstyle.get("bold", False))
                l_italic = bool(lstyle.get("italic", False))
                l_align = str(lstyle.get("align", "center")).lower()
                align_map = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}

                tf = sp.text_frame
                tf.word_wrap = True
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf.margin_left = Inches(0.04)
                tf.margin_right = Inches(0.04)
                tf.margin_top = Inches(0.02)
                tf.margin_bottom = Inches(0.02)
                for li, line_txt in enumerate(str(obj["label"]).splitlines()):
                    p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                    p.alignment = align_map.get(l_align, PP_ALIGN.CENTER)
                    run = p.add_run()
                    run.text = line_txt
                    run.font.name = "Arial"
                    run.font.size = Pt(max(5.5, l_fs * pt_scale))
                    run.font.bold = l_bold
                    run.font.italic = l_italic
                    run.font.color.rgb = hex_to_rgbcolor(l_col)
            counts["nodes"] += 1

        elif kind == "image":
            png_bytes, img_w, img_h, _ = normalize_raster_to_png(
                data_uri_or_b64=obj.get("data_base64"),
                source_path=obj.get("source_path"),
                base_dir=base_dir,
            )
            draw_x, draw_y, draw_w, draw_h, final_png = fit_image_placement(
                float(obj["x"]),
                float(obj["y"]),
                float(obj["width"]),
                float(obj["height"]),
                img_w,
                img_h,
                preserve_aspect=str(obj.get("preserve_aspect") or "xMidYMid meet"),
                png_bytes=png_bytes,
            )
            assert final_png is not None
            slide.shapes.add_picture(
                io.BytesIO(final_png), tx(draw_x), ty(draw_y), width=tw(draw_w), height=th(draw_h)
            )
            counts["images"] += 1

        elif kind == "edge":
            pts = _resolve_edge_points(obj, node_boxes)
            if len(pts) < 2:
                continue
            stroke = obj.get("stroke") or "#1D6FA5"
            stroke_w = float(obj.get("stroke_width", 2.0))
            start_arr = str(obj.get("start_arrow") or "none")
            end_arr = str(obj.get("end_arrow") or "none")

            if len(pts) == 2:
                shape_edge = slide.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT,
                    tx(pts[0][0]),
                    ty(pts[0][1]),
                    tx(pts[1][0]),
                    ty(pts[1][1]),
                )
            else:
                fb = slide.shapes.build_freeform(tx(pts[0][0]), ty(pts[0][1]))
                fb.add_line_segments([(tx(px), ty(py)) for px, py in pts[1:]], close=False)
                shape_edge = fb.convert_to_shape()
                shape_edge.fill.background()

            _disable_shape_shadow(shape_edge)
            shape_edge.line.color.rgb = hex_to_rgbcolor(stroke)
            shape_edge.line.width = Pt(max(0.35, stroke_w * pt_scale))
            if obj.get("dashed"):
                shape_edge.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            ln_el = shape_edge.line._get_or_add_ln()
            _set_line_alpha(ln_el, float(obj.get("stroke_opacity", 1.0)))
            _apply_ooxml_line_arrows(ln_el, start_arrow=start_arr, end_arrow=end_arr)
            counts["edges"] += 1

            # Optional edge label placed at exact arc-length midpoint
            if obj.get("label"):
                mid = _polyline_midpoint(pts)
                el_w, el_h, _ = measure_text_px(str(obj["label"]), 13.0, bold=False)
                tb = slide.shapes.add_textbox(
                    tx(mid[0] - el_w * 0.5 - 4.0),
                    ty(mid[1] - el_h - 6.0),
                    tw(el_w + 10.0),
                    th(el_h + 4.0),
                )
                _disable_shape_shadow(tb)
                tf = tb.text_frame
                tf.word_wrap = False
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER
                run = p.add_run()
                run.text = str(obj["label"])
                run.font.name = "Arial"
                run.font.size = Pt(max(6.0, 13.0 * pt_scale))
                run.font.color.rgb = hex_to_rgbcolor(stroke)

        elif kind == "label":
            left_x, top_y, box_w, box_h, spans = _compute_label_box(obj)
            anchor = str(obj.get("anchor") or "start").lower()
            align_map = {"start": PP_ALIGN.LEFT, "middle": PP_ALIGN.CENTER, "end": PP_ALIGN.RIGHT}

            # U10: Add +14% right safety width padding for superscript/subscript runs
            # (clamped inside slide bounds) so LibreOffice Impress kerning expansion
            # never wraps or brushes adjacent divider lines.
            has_script = _label_has_script_runs(obj, spans)
            if has_script:
                extra_w = box_w * PPTX_SUPERSCRIPT_WIDTH_PAD_FRAC
                box_w = box_w + extra_w
                if anchor == "middle":
                    left_x = left_x - extra_w * 0.5
                elif anchor == "end":
                    left_x = left_x - extra_w
                counts["script_padded_labels"] += 1

            tb_left = tx(left_x)
            tb_width = tw(box_w)
            if has_script:
                if tb_left < 0:
                    tb_left = 0
                if tb_left + tb_width > slide_w_emu:
                    tb_width = max(1, slide_w_emu - tb_left)

            tb = slide.shapes.add_textbox(tb_left, ty(top_y), tb_width, th(box_h))
            _disable_shape_shadow(tb)
            tb.fill.background()
            tb.line.fill.background()

            rot = float(obj.get("rotation_deg", 0.0) or 0.0)
            if abs(rot) > 0.1:
                tb.rotation = rot

            tf = tb.text_frame
            tf.word_wrap = bool(obj.get("width"))
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = 0
            tf.margin_right = 0
            tf.margin_top = 0
            tf.margin_bottom = 0

            p = tf.paragraphs[0]
            p.alignment = align_map.get(anchor, PP_ALIGN.LEFT)
            base_fs = float(obj.get("font_size") or 14.0)
            base_col = obj.get("color") or "#1E293B"
            base_bold = bool(obj.get("bold", False))
            base_italic = bool(obj.get("italic", False))

            for sp in spans:
                txt = str(sp.get("text", ""))
                if not txt:
                    continue
                run = p.add_run()
                run.text = txt
                run.font.name = "Arial"
                sp_fs = float(sp.get("font_size") or base_fs)
                run.font.size = Pt(max(5.0, sp_fs * pt_scale))
                run.font.bold = bool(sp.get("bold", base_bold))
                run.font.italic = bool(sp.get("italic", base_italic))
                run.font.color.rgb = hex_to_rgbcolor(sp.get("color") or base_col)
                script = str(sp.get("script") or "normal")
                if script == "super":
                    run._r.get_or_add_rPr().set("baseline", "30000")
                elif script == "sub":
                    run._r.get_or_add_rPr().set("baseline", "-25000")
            counts["labels"] += 1

    out_p = Path(out_pptx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_p))
    return {
        "path": str(out_p),
        "counts": counts,
        "scale_in_per_unit": round(scale_in, 6),
        "pt_per_svg_px": round(pt_scale, 4),
    }


# =============================================================================
# 9. Automated Verification (`verify_exports`)
# =============================================================================


def verify_drawio(drawio_path: str | Path) -> dict[str, Any]:
    p = Path(drawio_path)
    res: dict[str, Any] = {
        "path": str(p),
        "exists": p.exists(),
        "ok": False,
        "root_cells_ok": False,
        "total_cells": 0,
        "vertex_count": 0,
        "edge_count": 0,
        "text_count": 0,
        "image_count": 0,
        "valid_images": 0,
        "duplicate_ids": [],
        "broken_parent_refs": [],
        "broken_edge_refs": [],
        "bad_image_uris": [],
        "errors": [],
    }
    if not p.exists():
        res["errors"].append("File does not exist")
        return res

    try:
        parser = etree.XMLParser(recover=False, huge_tree=True)
        tree = etree.parse(str(p), parser)
        root = tree.getroot()
    except Exception as exc:
        res["errors"].append(f"XML parse error: {exc}")
        return res

    if root.tag != "mxfile":
        res["errors"].append(f"Expected root <mxfile>, got <{root.tag}>")
    diagram = root.find("diagram")
    if diagram is None:
        res["errors"].append("Missing <diagram> element")
        return res
    model = diagram.find("mxGraphModel")
    if model is None:
        res["errors"].append("Missing uncompressed <mxGraphModel> element")
        return res
    mx_root = model.find("root")
    if mx_root is None:
        res["errors"].append("Missing <root> inside <mxGraphModel>")
        return res

    cells = mx_root.findall("mxCell")
    res["total_cells"] = len(cells)
    seen: set[str] = set()
    dup: list[str] = []
    cell_map: dict[str, etree._Element] = {}
    for c in cells:
        cid = c.get("id")
        if cid is None:
            res["errors"].append("Found mxCell without id attribute")
            continue
        if cid in seen:
            dup.append(cid)
        else:
            seen.add(cid)
            cell_map[cid] = c

    res["duplicate_ids"] = dup
    has_0 = "0" in cell_map
    has_1 = "1" in cell_map and cell_map["1"].get("parent") == "0"
    res["root_cells_ok"] = has_0 and has_1
    if not res["root_cells_ok"]:
        res["errors"].append("Missing required root cells id='0' and id='1' (parent='0')")

    for cid, c in cell_map.items():
        if cid == "0":
            continue
        par = c.get("parent")
        if not par or par not in cell_map:
            res["broken_parent_refs"].append({"id": cid, "parent": par})

        style = c.get("style") or ""
        if c.get("vertex") == "1":
            res["vertex_count"] += 1
            if "shape=image" in style or "image=data:" in style:
                res["image_count"] += 1
                # Validate diagrams.net semicolon-free base64 image URI syntax
                if "image=data:image/png;base64," in style or ";base64," in style:
                    res["bad_image_uris"].append(f"{cid}: contains forbidden ';base64,' in mxGraph style")
                m_img = re.search(r"image=data:image/([a-zA-Z0-9+.-]+),([^;]+)", style)
                if not m_img:
                    res["bad_image_uris"].append(f"{cid}: missing valid image=data:image/<fmt>,<b64>")
                else:
                    fmt, b64 = m_img.group(1).lower(), m_img.group(2)
                    if "svg" in fmt:
                        res["bad_image_uris"].append(f"{cid}: raw SVG embedded in image style")
                    else:
                        try:
                            raw = base64.b64decode(b64)
                            with Image.open(io.BytesIO(raw)) as im:
                                im.verify()
                            res["valid_images"] += 1
                        except Exception as exc:
                            res["bad_image_uris"].append(f"{cid}: invalid raster image ({exc})")
            elif style.startswith("text;") or ";text;" in style or (c.get("value") or "").strip():
                if (c.get("value") or "").strip():
                    res["text_count"] += 1
        if c.get("edge") == "1":
            res["edge_count"] += 1
            for ref_attr in ("source", "target"):
                ref_id = c.get(ref_attr)
                if ref_id and ref_id not in cell_map:
                    res["broken_edge_refs"].append({"id": cid, ref_attr: ref_id})

    if res["vertex_count"] <= 0:
        res["errors"].append("node/vertex count must be > 0")
    if dup:
        res["errors"].append(f"Duplicate mxCell IDs: {dup[:5]}")
    if res["broken_parent_refs"]:
        res["errors"].append(f"Broken parent refs: {res['broken_parent_refs'][:5]}")
    if res["broken_edge_refs"]:
        res["errors"].append(f"Broken edge refs: {res['broken_edge_refs'][:5]}")
    if res["bad_image_uris"]:
        res["errors"].append(f"Invalid draw.io image URIs: {res['bad_image_uris'][:5]}")

    res["ok"] = len(res["errors"]) == 0
    return res


def verify_pptx(pptx_path: str | Path) -> dict[str, Any]:
    p = Path(pptx_path)
    res: dict[str, Any] = {
        "path": str(p),
        "exists": p.exists(),
        "ok": False,
        "slide_count": 0,
        "slide_size_in": [0.0, 0.0],
        "shape_count": 0,
        "non_empty_text_frames": 0,
        "text_run_count": 0,
        "connector_or_line_count": 0,
        "picture_count": 0,
        "valid_pictures": 0,
        "svg_pictures_found": 0,
        "errors": [],
    }
    if not p.exists():
        res["errors"].append("File does not exist")
        return res

    try:
        prs = Presentation(str(p))
    except Exception as exc:
        res["errors"].append(f"python-pptx open error: {exc}")
        return res

    res["slide_count"] = len(prs.slides)
    w_in = round(prs.slide_width / 914400.0, 3)
    h_in = round(prs.slide_height / 914400.0, 3)
    res["slide_size_in"] = [w_in, h_in]

    if res["slide_count"] != 1:
        res["errors"].append(f"Expected 1 slide, got {res['slide_count']}")
    if abs(w_in - 13.333) > 0.05 or abs(h_in - 7.5) > 0.05:
        res["errors"].append(f"Expected 16:9 widescreen (13.333 x 7.5 in), got {w_in} x {h_in}")

    if res["slide_count"] >= 1:
        slide = prs.slides[0]
        res["shape_count"] = len(slide.shapes)
        for sh in slide.shapes:
            if sh.has_text_frame:
                txt = sh.text_frame.text.strip()
                if txt:
                    res["non_empty_text_frames"] += 1
                    for para in sh.text_frame.paragraphs:
                        res["text_run_count"] += len(para.runs)
            # Picture check (shape_type == 13 is PICTURE)
            if int(sh.shape_type) == 13:
                res["picture_count"] += 1
                try:
                    ext = (sh.image.ext or "").lower()
                    blob = sh.image.blob
                    if ext == "svg" or blob[:5].lstrip().startswith((b"<svg", b"<?xml")):
                        res["svg_pictures_found"] += 1
                        res["errors"].append("Found raw SVG picture inside PPTX (forbidden without PNG)")
                    else:
                        with Image.open(io.BytesIO(blob)) as im:
                            im.verify()
                        res["valid_pictures"] += 1
                except Exception as exc:
                    res["errors"].append(f"Invalid picture blob in PPTX: {exc}")
            # Connector (9) or Freeform (5)
            elif int(sh.shape_type) in (9, 5):
                res["connector_or_line_count"] += 1

    if res["shape_count"] <= 0:
        res["errors"].append("shape_count must be > 0")
    if res["non_empty_text_frames"] <= 0:
        res["errors"].append("non_empty_text_frames must be > 0")
    if res["picture_count"] != res["valid_pictures"]:
        res["errors"].append(
            f"Valid pictures ({res['valid_pictures']}) != picture_count ({res['picture_count']})"
        )

    res["ok"] = len(res["errors"]) == 0
    return res


def verify_exports(
    drawio_path: str | Path | None = None,
    pptx_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify exported .drawio and/or .pptx artifacts and return structured JSON receipt."""
    receipt: dict[str, Any] = {"ok": True}
    if drawio_path is not None:
        d_res = verify_drawio(drawio_path)
        receipt["drawio"] = d_res
        if not d_res["ok"]:
            receipt["ok"] = False
    if pptx_path is not None:
        p_res = verify_pptx(pptx_path)
        receipt["pptx"] = p_res
        if not p_res["ok"]:
            receipt["ok"] = False
    return receipt


# =============================================================================
# 10. Built-in Self-Test (`--selftest`)
# =============================================================================


def _make_synthetic_sample_ir() -> dict[str, Any]:
    """Build a canonical sample roadmap_ir.json exercising every IR feature."""
    # Generate a crisp small synthetic map thumbnail (240x150 PNG)
    im = Image.new("RGB", (240, 150), (242, 248, 245))
    dr = ImageDraw.Draw(im)
    dr.rectangle([10, 10, 230, 140], outline=(29, 111, 165), width=2)
    dr.polygon([(35, 115), (90, 45), (150, 75), (205, 35), (210, 125), (30, 125)], fill=(75, 151, 200))
    dr.ellipse([125, 62, 165, 102], fill=(224, 90, 58), outline=(255, 255, 255), width=2)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "schema_version": IR_SCHEMA_VERSION,
        "title": "Sample Pool A Technical Roadmap (IR Schema v1.0)",
        "canvas": {"x": 0.0, "y": 0.0, "width": 1200.0, "height": 680.0, "background": "#FFFFFF"},
        "zones": [
            {
                "id": "zone_input",
                "layer": "layer-backdrop",
                "x": 24.0, "y": 24.0, "width": 356.0, "height": 632.0, "rx": 6.0,
                "fill": "#F3F7FB", "fill_opacity": 1.0, "stroke": None, "stroke_width": 0.0,
                "accent_top": {"color": "#1D6FA5", "width": 4.5},
                "title": None, "z_order": 1,
            },
            {
                "id": "zone_model",
                "layer": "layer-backdrop",
                "x": 420.0, "y": 24.0, "width": 360.0, "height": 632.0, "rx": 6.0,
                "fill": "#FDF5F2", "fill_opacity": 1.0, "stroke": None, "stroke_width": 0.0,
                "accent_top": {"color": "#E05A3A", "width": 4.5},
                "title": None, "z_order": 2,
            },
            {
                "id": "zone_eval",
                "layer": "layer-backdrop",
                "x": 820.0, "y": 24.0, "width": 356.0, "height": 632.0, "rx": 6.0,
                "fill": "#F2F8F5", "fill_opacity": 1.0, "stroke": None, "stroke_width": 0.0,
                "accent_top": {"color": "#2D8C6E", "width": 4.5},
                "title": None, "z_order": 3,
            },
        ],
        "nodes": [
            {
                "id": "node_iso_stack",
                "kind": "polygon",
                "layer": "layer-structure",
                "x": 54.0, "y": 310.0, "width": 296.0, "height": 72.0, "rx": 0.0,
                "points": [[54.0, 346.0], [202.0, 310.0], [350.0, 346.0], [202.0, 382.0]],
                "fill": "#1D6FA5", "fill_opacity": 0.92, "stroke": "#FFFFFF", "stroke_width": 1.8,
                "label": "Multi-Sensor Stack",
                "label_style": {"font_size": 16.0, "bold": True, "color": "#FFFFFF", "align": "center"},
                "z_order": 10,
            },
            {
                "id": "node_model_core",
                "kind": "rounded_rect",
                "layer": "layer-structure",
                "x": 460.0, "y": 260.0, "width": 280.0, "height": 110.0, "rx": 8.0,
                "fill": "#FFFFFF", "fill_opacity": 1.0, "stroke": "#E05A3A", "stroke_width": 2.5,
                "label": "Spatial-Aware RF\nvs Baseline RF",
                "label_style": {"font_size": 17.0, "bold": True, "color": "#1E293B", "align": "center"},
                "z_order": 11,
            },
            {
                "id": "node_colorbar",
                "kind": "rect",
                "layer": "layer-structure",
                "x": 460.0, "y": 430.0, "width": 280.0, "height": 18.0, "rx": 2.0,
                "fill": "#1D6FA5", "fill_opacity": 1.0,
                "gradient": {
                    "angle_deg": 0.0,
                    "stops": [
                        {"offset": 0.0, "color": "#1D6FA5", "opacity": 1.0},
                        {"offset": 0.5, "color": "#E88B28", "opacity": 1.0},
                        {"offset": 1.0, "color": "#E05A3A", "opacity": 1.0},
                    ],
                },
                "stroke": "#CBD5E1", "stroke_width": 1.0,
                "z_order": 12,
            },
            {
                "id": "node_eval_badge",
                "kind": "ellipse",
                "layer": "layer-structure",
                "x": 918.0, "y": 255.0, "width": 160.0, "height": 120.0, "rx": 0.0,
                "fill": "#FFFFFF", "fill_opacity": 1.0, "stroke": "#2D8C6E", "stroke_width": 2.5,
                "label": "Block CV\n(150 km)",
                "label_style": {"font_size": 17.0, "bold": True, "color": "#1E6B52", "align": "center"},
                "z_order": 13,
            },
        ],
        "images": [
            {
                "id": "img_aoi",
                "layer": "layer-media-or-data",
                "x": 54.0, "y": 98.0, "width": 296.0, "height": 185.0,
                "mime_type": "image/png", "data_base64": b64_png, "source_path": None,
                "source_fig": "synthetic_aoi", "preserve_aspect": "xMidYMid meet",
                "z_order": 20,
            }
        ],
        "edges": [
            {
                "id": "edge_1_to_2",
                "layer": "layer-arrows",
                "points": [[350.0, 346.0], [405.0, 346.0], [405.0, 315.0], [456.0, 315.0]],
                "source_id": "node_iso_stack", "target_id": "node_model_core",
                "stroke": "#1D6FA5", "stroke_width": 3.5, "dashed": False,
                "start_arrow": "none", "end_arrow": "classic", "curved": False,
                "label": None, "z_order": 30,
            },
            {
                "id": "edge_2_to_3",
                "layer": "layer-arrows",
                "points": [],
                "source_id": "node_model_core", "target_id": "node_eval_badge",
                "stroke": "#E05A3A", "stroke_width": 3.5, "dashed": True, "dash_pattern": [6, 3],
                "start_arrow": "none", "end_arrow": "classic", "curved": False,
                "label": "Transfer", "z_order": 31,
            },
        ],
        "labels": [
            {
                "id": "lbl_stage1",
                "layer": "layer-annotations",
                "x": 44.0, "y": 64.0,
                "text": "1. Multi-Source Geo Inputs",
                "font_family": "Arial", "font_size": 21.0, "bold": True, "italic": False,
                "color": "#1D6FA5", "anchor": "start", "baseline": "alphabetic", "z_order": 40,
            },
            {
                "id": "lbl_stage2",
                "layer": "layer-annotations",
                "x": 440.0, "y": 64.0,
                "text": "2. Model Architecture",
                "font_family": "Arial", "font_size": 21.0, "bold": True, "italic": False,
                "color": "#B83B1F", "anchor": "start", "baseline": "alphabetic", "z_order": 41,
            },
            {
                "id": "lbl_stage3",
                "layer": "layer-annotations",
                "x": 840.0, "y": 64.0,
                "text": "3. Spatial Validation",
                "font_family": "Arial", "font_size": 21.0, "bold": True, "italic": False,
                "color": "#1E6B52", "anchor": "start", "baseline": "alphabetic", "z_order": 42,
            },
            {
                "id": "lbl_metric_rich",
                "layer": "layer-annotations",
                "x": 998.0, "y": 442.0,
                "text": "R² = 0.14 (77.5 Mg ha⁻¹)",
                "spans": [
                    {"text": "R", "font_size": 20.0, "bold": True, "italic": False, "color": "#1D6FA5", "script": "normal"},
                    {"text": "2", "font_size": 15.0, "bold": True, "italic": False, "color": "#1D6FA5", "script": "super"},
                    {"text": " = 0.14  (77.5 Mg ha", "font_size": 18.0, "bold": True, "italic": False, "color": "#1E293B", "script": "normal"},
                    {"text": "−1", "font_size": 14.0, "bold": True, "italic": False, "color": "#1E293B", "script": "super"},
                    {"text": ")", "font_size": 18.0, "bold": True, "italic": False, "color": "#1E293B", "script": "normal"},
                ],
                "font_family": "Arial", "font_size": 20.0, "bold": True, "italic": False,
                "color": "#1D6FA5", "anchor": "middle", "baseline": "alphabetic", "z_order": 43,
            },
        ],
    }


def run_selftest() -> int:
    """
    Run end-to-end selftest (writes exclusively to %TEMP%, zero workspace clutter):
      1. Author & validate canonical `roadmap_ir.json`, export `.drawio` & `.pptx`, verify EXIT 0.
      2. Verify U10 +14% superscript/subscript PPTX right safety width padding & slide-bounds clamp.
      3. Parse read-only Pool A `val_b2_A_01/final.svg` if present, export `.drawio` & `.pptx`, verify EXIT 0.
    """
    out_dir = Path(tempfile.gettempdir()) / "scansci_selftest_export"
    out_dir.mkdir(parents=True, exist_ok=True)

    tests_receipt: dict[str, Any] = {}

    # --- Test 1: Canonical roadmap_ir.json -> .drawio & .pptx ---
    sample_ir = _make_synthetic_sample_ir()
    ir_errs = validate_ir(sample_ir)
    assert not ir_errs, f"Sample IR validation errors: {ir_errs}"

    ir_json_path = out_dir / "sample_roadmap_ir.json"
    ir_drawio = out_dir / "sample_roadmap_ir.drawio"
    ir_pptx = out_dir / "sample_roadmap_ir.pptx"

    save_ir(sample_ir, ir_json_path)
    reloaded_ir = load_ir(ir_json_path)
    d_meta_ir = export_ir_to_drawio(reloaded_ir, ir_drawio)
    p_meta_ir = export_ir_to_pptx(reloaded_ir, ir_pptx)
    v_ir = verify_exports(ir_drawio, ir_pptx)

    assert v_ir["ok"], f"sample_roadmap_ir verification failed: {json.dumps(v_ir, indent=2)}"
    assert v_ir["drawio"]["image_count"] == 1
    assert v_ir["pptx"]["picture_count"] == 1
    assert v_ir["pptx"]["non_empty_text_frames"] >= 7
    assert p_meta_ir["counts"]["script_padded_labels"] >= 1
    tests_receipt["sample_roadmap_ir"] = {
        "ir_json": str(ir_json_path),
        "export_drawio": d_meta_ir,
        "export_pptx": p_meta_ir,
        "verify": v_ir,
    }

    # --- Test 2 (U10): Superscript/subscript +14% right safety padding & slide-bounds clamping ---
    u10_ir = {
        "schema_version": IR_SCHEMA_VERSION,
        "title": "U10 Superscript Width Padding Check",
        "canvas": {"x": 0.0, "y": 0.0, "width": 1200.0, "height": 680.0, "background": "#FFFFFF"},
        "zones": [],
        "nodes": [
            {
                "id": "n_box",
                "kind": "rect",
                "layer": "layer-structure",
                "x": 40.0, "y": 40.0, "width": 1120.0, "height": 600.0, "rx": 4.0,
                "fill": "#FFFFFF", "fill_opacity": 1.0, "stroke": "#CBD5E1", "stroke_width": 1.0,
                "z_order": 1,
            }
        ],
        "images": [],
        "edges": [],
        "labels": [
            {
                "id": "lbl_plain",
                "layer": "layer-annotations",
                "x": 100.0, "y": 140.0,
                "text": "Flux 77.5 Mg ha-1",
                "font_family": "Arial", "font_size": 18.0, "bold": False, "italic": False,
                "color": "#1E293B", "anchor": "start", "baseline": "alphabetic", "z_order": 10,
            },
            {
                "id": "lbl_script_span",
                "layer": "layer-annotations",
                "x": 100.0, "y": 220.0,
                "text": "Flux 77.5 Mg ha-1",
                "spans": [
                    {"text": "Flux 77.5 Mg ha", "font_size": 18.0, "bold": False, "italic": False, "color": "#1E293B", "script": "normal"},
                    {"text": "-1", "font_size": 18.0, "bold": False, "italic": False, "color": "#1E293B", "script": "super"},
                ],
                "font_family": "Arial", "font_size": 18.0, "bold": False, "italic": False,
                "color": "#1E293B", "anchor": "start", "baseline": "alphabetic", "z_order": 11,
            },
            {
                "id": "lbl_script_edge",
                "layer": "layer-annotations",
                "x": 1090.0, "y": 300.0,
                "text": "CO₂ flux Mg ha⁻¹ yr⁻¹",
                "font_family": "Arial", "font_size": 20.0, "bold": True, "italic": False,
                "color": "#1E293B", "anchor": "start", "baseline": "alphabetic", "z_order": 12,
            },
        ],
    }
    u10_pptx = out_dir / "u10_superscript_pad.pptx"
    u10_meta = export_ir_to_pptx(u10_ir, u10_pptx)
    assert u10_meta["counts"]["script_padded_labels"] == 2
    prs_u10 = Presentation(str(u10_pptx))
    slide_u10 = prs_u10.slides[0]
    tb_shapes = [sh for sh in slide_u10.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    assert len(tb_shapes) == 3
    w_plain = tb_shapes[0].width
    w_script = tb_shapes[1].width
    ratio = w_script / float(max(w_plain, 1))
    assert 1.12 <= ratio <= 1.16, f"Expected ~1.14x superscript width pad, got {ratio:.4f}"
    assert tb_shapes[2].left + tb_shapes[2].width <= prs_u10.slide_width, (
        "Edge-clamped superscript textbox overflowed slide width!"
    )
    tests_receipt["u10_superscript_padding"] = {
        "plain_width_emu": int(w_plain),
        "script_width_emu": int(w_script),
        "width_ratio": round(ratio, 4),
        "edge_clamped_within_slide": True,
        "script_padded_labels": u10_meta["counts"]["script_padded_labels"],
    }

    # --- Test 2b: CSS `font:` shorthand inside scaled group (Matplotlib / EasyPlot fidelity) ---
    css_font_svg_path = out_dir / "css_font_shorthand_scale.svg"
    css_font_svg_xml = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1560" height="1020" viewBox="0 0 1560 1020">
  <g id="layer-backdrop">
    <rect x="0" y="0" width="1560" height="1020" fill="#FFFFFF"/>
  </g>
  <g id="layer-locked-data">
    <g id="scaled-slice" transform="scale(3.057)">
      <text x="120" y="40" style="fill: #1e293b; font: 700 7.4px 'DejaVu Sans', sans-serif; text-anchor: end">Activities</text>
      <text x="120" y="80" style="fill: #0f172a; font: italic bold 9pt/1.2 Arial">Metric 9pt</text>
      <g font-weight="bold" font-style="italic">
        <text x="120" y="120" style="fill: #475569; font: 7px 'Arial', 'Helvetica', sans-serif; text-anchor: middle">Tick 0</text>
      </g>
      <text x="120" y="160" style="fill: #1e293b; font: normal 600 8px/1.1 Arial">Normal 600</text>
    </g>
  </g>
</svg>
"""
    css_font_svg_path.write_text(css_font_svg_xml, encoding="utf-8")
    css_font_ir = parse_svg_to_ir(css_font_svg_path)
    css_font_ir_errs = validate_ir(css_font_ir)
    assert not css_font_ir_errs, f"CSS font shorthand IR validation errors: {css_font_ir_errs}"
    css_font_pptx = out_dir / "css_font_shorthand_scale.pptx"
    css_font_meta = export_ir_to_pptx(css_font_ir, css_font_pptx)
    v_css_font = verify_pptx(css_font_pptx)
    assert v_css_font["ok"], f"CSS font shorthand PPTX verification failed: {v_css_font}"

    ir_by_txt = {lbl["text"]: lbl for lbl in css_font_ir["labels"]}
    assert set(ir_by_txt.keys()) == {"Activities", "Metric 9pt", "Tick 0", "Normal 600"}, (
        f"Unexpected extracted labels: {list(ir_by_txt.keys())}"
    )

    scale_f = 3.057
    pt_scale_f = float(css_font_meta["pt_per_svg_px"])
    expected_specs = {
        "Activities": (7.4 * scale_f, True, False),
        "Metric 9pt": (9.0 * (96.0 / 72.0) * scale_f, True, True),
        "Tick 0": (7.0 * scale_f, False, False),
        "Normal 600": (8.0 * scale_f, True, False),
    }
    fallback_svg_fs = 14.0 * scale_f
    fallback_pptx_pt = fallback_svg_fs * pt_scale_f

    prs_css = Presentation(str(css_font_pptx))
    pptx_runs_by_txt: dict[str, tuple[float, bool, bool]] = {}
    for sh in prs_css.slides[0].shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text.strip()
            if txt in expected_specs:
                run0 = sh.text_frame.paragraphs[0].runs[0]
                pptx_runs_by_txt[txt] = (
                    float(run0.font.size.pt) if run0.font.size is not None else -1.0,
                    bool(run0.font.bold),
                    bool(run0.font.italic),
                )
    assert set(pptx_runs_by_txt.keys()) == set(expected_specs.keys()), (
        f"Missing labels in PPTX: {set(expected_specs) - set(pptx_runs_by_txt)}"
    )

    css_font_checked: dict[str, Any] = {}
    for txt, (exp_svg_fs, exp_bold, exp_italic) in expected_specs.items():
        lbl = ir_by_txt[txt]
        assert abs(lbl["font_size"] - exp_svg_fs) < 0.05, (
            f"{txt}: expected IR font_size ~{exp_svg_fs:.2f}, got {lbl['font_size']}"
        )
        assert abs(lbl["font_size"] - fallback_svg_fs) > 2.0, (
            f"{txt}: fell back to 14px*scale ({fallback_svg_fs:.2f})!"
        )
        assert lbl["bold"] is exp_bold, f"{txt}: expected IR bold={exp_bold}, got {lbl['bold']}"
        assert lbl["italic"] is exp_italic, f"{txt}: expected IR italic={exp_italic}, got {lbl['italic']}"

        got_pt, got_bold, got_italic = pptx_runs_by_txt[txt]
        exp_pt = exp_svg_fs * pt_scale_f
        assert abs(got_pt - exp_pt) < 0.15, (
            f"{txt}: expected PPTX font size ~{exp_pt:.2f}pt, got {got_pt:.2f}pt"
        )
        assert abs(got_pt - fallback_pptx_pt) > 1.5, (
            f"{txt}: PPTX font size {got_pt:.2f}pt matches 14px fallback ({fallback_pptx_pt:.2f}pt)!"
        )
        assert got_bold is exp_bold, f"{txt}: expected PPTX bold={exp_bold}, got {got_bold}"
        assert got_italic is exp_italic, f"{txt}: expected PPTX italic={exp_italic}, got {got_italic}"
        css_font_checked[txt] = {
            "ir_font_size_px": lbl["font_size"],
            "pptx_font_size_pt": round(got_pt, 2),
            "bold": got_bold,
            "italic": got_italic,
        }
    tests_receipt["css_font_shorthand_scale"] = {
        "scale": scale_f,
        "pt_per_svg_px": pt_scale_f,
        "fallback_14px_pptx_pt": round(fallback_pptx_pt, 2),
        "labels": css_font_checked,
    }

    # --- Test 3 (Optional Read-Only Live Pool A SVG): val_b2_A_01/final.svg -> IR -> .drawio & .pptx ---
    here = Path(__file__).resolve()
    ws_root = here.parents[4] if len(here.parents) >= 5 else Path.cwd()
    sample_svg = (
        ws_root
        / "20261219_005000_三池绘图Skill闭环训练与验证"
        / "2_实验产物"
        / "phase2_v22_light_check"
        / "val_b2_A_01"
        / "final.svg"
    )
    if sample_svg.exists():
        svg_ir = parse_svg_to_ir(sample_svg)
        svg_ir_errs = validate_ir(svg_ir)
        assert not svg_ir_errs, f"Parsed SVG IR validation errors: {svg_ir_errs}"

        val_ir_path = out_dir / "val_b2_A_01_ir.json"
        val_drawio = out_dir / "val_b2_A_01.drawio"
        val_pptx = out_dir / "val_b2_A_01.pptx"

        save_ir(svg_ir, val_ir_path)
        d_meta_svg = export_ir_to_drawio(svg_ir, val_drawio)
        p_meta_svg = export_ir_to_pptx(svg_ir, val_pptx)
        v_svg = verify_exports(val_drawio, val_pptx)

        assert v_svg["ok"], f"val_b2_A_01 verification failed: {json.dumps(v_svg, indent=2)}"
        assert v_svg["drawio"]["image_count"] == 3
        assert v_svg["drawio"]["valid_images"] == 3
        assert v_svg["drawio"]["edge_count"] > 20
        assert v_svg["drawio"]["text_count"] > 40
        assert v_svg["pptx"]["picture_count"] == 3
        assert v_svg["pptx"]["valid_pictures"] == 3
        assert v_svg["pptx"]["svg_pictures_found"] == 0
        assert v_svg["pptx"]["non_empty_text_frames"] > 40
        tests_receipt["val_b2_A_01_svg"] = {
            "source_svg": str(sample_svg),
            "ir_json": str(val_ir_path),
            "export_drawio": d_meta_svg,
            "export_pptx": p_meta_svg,
            "verify": v_svg,
        }

    receipt = {
        "ok": True,
        "schema_version": IR_SCHEMA_VERSION,
        "tests": tests_receipt,
    }
    receipt_path = out_dir / "selftest_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


# =============================================================================
# 11. CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pool A Technical Roadmap Editable Exporter (.drawio & .pptx)"
    )
    ap.add_argument("--svg", type=str, help="Input layered Pool A final.svg path")
    ap.add_argument("--ir", type=str, help="Preferred high-fidelity roadmap_ir.json path")
    ap.add_argument("--out-drawio", type=str, help="Output uncompressed .drawio XML path")
    ap.add_argument("--out-pptx", type=str, help="Output 16:9 native editable .pptx path")
    ap.add_argument("--dump-ir", type=str, help="Optional path to save normalized RoadmapIR JSON")
    ap.add_argument("--verify", action="store_true", help="Verify generated .drawio and .pptx files")
    ap.add_argument("--verify-out", type=str, help="Optional path to save verification JSON receipt")
    ap.add_argument("--selftest", action="store_true", help="Run built-in Pool A SVG + IR selftest")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if not args.ir and not args.svg:
        ap.error("Specify --ir <roadmap_ir.json>, --svg <final.svg>, or --selftest")
    if not args.out_drawio and not args.out_pptx and not args.dump_ir:
        ap.error("Specify at least one output: --out-drawio, --out-pptx, or --dump-ir")

    if args.ir:
        ir = load_ir(args.ir)
    else:
        ir = parse_svg_to_ir(args.svg)
        errs = validate_ir(ir)
        if errs:
            print(json.dumps({"ok": False, "ir_errors": errs}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1

    if args.dump_ir:
        save_ir(ir, args.dump_ir)

    summary: dict[str, Any] = {"ok": True, "schema_version": IR_SCHEMA_VERSION}
    if args.out_drawio:
        summary["drawio_export"] = export_ir_to_drawio(ir, args.out_drawio)
    if args.out_pptx:
        summary["pptx_export"] = export_ir_to_pptx(ir, args.out_pptx)

    if args.verify:
        v = verify_exports(
            drawio_path=args.out_drawio,
            pptx_path=args.out_pptx,
        )
        summary["verify"] = v
        summary["ok"] = v["ok"]
        if args.verify_out:
            vp = Path(args.verify_out)
            vp.parent.mkdir(parents=True, exist_ok=True)
            vp.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
