# -*- coding: utf-8 -*-
"""FS7–FS34: 28 individual study-basin configuration network atlas (Scheme A).

100% unified 1:1 with Figure 2(a) Scheme A cartographic aesthetic:
  - Soft warm-ivory multi-directional DEM hillshade (#ECEAE4 -> #FAF9F6 -> #FFFFFF) read from
    each basin's 240 m conditioned DEM via memory-safe WarpedVRT downsampling (~1000 px wide,
    <10 MB RAM per basin, immediately del + gc.collect()), masked strictly to basin polygon
    (pure white outside, zero boundary-wall artifact).
  - Receding fine gray computing-unit borders (#CBD3DA, alpha=0.55) + crisp medium-dark slate
    basin silhouette (#5E6B78).
  - Strahler-graded translucent cobalt/lake-blue HydroRIVERS (#5C9BC6 -> #216194).
  - Smooth quadratic Bezier spill arcs (#3A4B5C): refined curved arrows for <=600-edge basins,
    airy curved LineCollection for >600-edge basins (zero dark blobs).
  - Colorblind-safe two-tone nodes: deep-sea blue solid circles (#1B4965, white rim) for
    reservoirs; warm amber/terracotta solid diamonds (#C86D2D, white rim) for zone outlets.
  - Strict compliance: geographic lon/lat ticks (+90° CCW latitude, strict '0°'), 4-corner
    auto-avoiding metric scalebar, frameless compact 2-row bottom legend (zero paren counts),
    all text >= 6.5 pt, width <= 190.5 mm, sequential memory-safe rendering.

Run:
  python -I -X utf8 fig_fs7_34_basin_atlas.py            # all 28 basins (FS7-FS34)
  python -I -X utf8 fig_fs7_34_basin_atlas.py 1 6 8 28   # selected basin numbers
"""
from __future__ import annotations

import os

import csv
import gc
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fig_style_v4
from fig_style_v4 import (
    C_BASIN_EDGE,
    C_OUTLET,
    C_REF,
    C_RESERVOIR,
    C_RIV,
    C_SPILL,
    C_TXT,
    C_UNIT,
    C_UNIT_EDGE,
    DPI,
    ENTITY_LOCKS,
    FS_MIN,
    MAX_WIDTH_MM,
    OUT,
    PDF_OUT,
    PREV,
    RES_CORE12,
    RES_EXT15,
    RES_PUBLIC,
    STYLE_MODE,
    VAL_DIR,
    basin_dem_path,
    build_scheme_a_hillshade,
    draw_curved_spill_edges,
    lonlat_ticks,
    rd,
    save_fig,
    strahler_river_colors,
)

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from PIL import Image
from shapely import make_valid
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box as sbox

Image.MAX_IMAGE_PIXELS = None


class _CurvedSpillLegendHandler(HandlerBase):
    """Draw a miniature gently curved Bezier spill arc (with or without arrowhead)."""

    def __init__(self, with_arrow: bool = True):
        super().__init__()
        self._with_arrow = with_arrow

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ymid = ydescent + 0.5 * height
        arr = FancyArrowPatch(
            (xdescent + 0.5, ymid),
            (xdescent + width - 0.5, ymid),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="-|>" if self._with_arrow else "-",
            mutation_scale=5.4,
            lw=orig_handle.get_linewidth(),
            color=orig_handle.get_color(),
            transform=trans,
        )
        return [arr]


# ---------------------------------------------------------------------------
# Figure-level 1:1 Theme H Scheme A COLOR_SEMANTICS lock (unified with F2a)
# ---------------------------------------------------------------------------
ATLAS_COLORS: dict[str, str] = {
    "unit_fill": C_UNIT,            # #FAF9F6
    "unit_edge": C_UNIT_EDGE,       # #CBD3DA
    "basin_outline": C_BASIN_EDGE,  # #5E6B78
    "river": C_RIV,                 # #3E7EAD
    "spill_edge": C_SPILL,          # #3A4B5C
    "reservoir": C_RESERVOIR,       # #1B4965
    "zone_outlet": C_OUTLET,        # #C86D2D
    "other_node": C_REF,            # #7A8590
}
assert len(ATLAS_COLORS) == len(set(ATLAS_COLORS.values())), "Duplicate hex across ATLAS_COLORS"
_HYDRO_LOCK = ENTITY_LOCKS["hydrology_map"]
for _k in ("reservoir", "zone_outlet", "river", "spill_edge", "unit_fill", "unit_edge", "basin_outline"):
    assert ATLAS_COLORS[_k] == _HYDRO_LOCK[_k], f"Scheme A lock mismatch on {_k}"

C_MAP_FRAME = "#AEB7C0"

ORIG_WORK = pathlib.Path(os.environ.get("WAN_ATLAS_WORK", "./data/atlas_work"))
BASIN_INDEX_CSV = ORIG_WORK / "basin_index.csv"
BASIN_TABLE_CSV = RES_EXT15 / "results" / "basins_28_summary.csv"
COUNTS_CHECK_CSV = VAL_DIR / "atlas_28_counts_check.csv"

REGION: dict[str, list[str]] = {
    "Krishna": ["as"],
    "Indus": ["as", "si"],
    "Columbia": ["na"],
    "São Francisco": ["sa"],
    "Murray–Darling": ["au"],
    "Mississippi": ["na"],
    "Limpopo": ["af"],
    "Po": ["eu"],
    "Mekong": ["as"],
    "Chao Phraya": ["as"],
    "Colorado": ["na"],
    "Rhine": ["eu"],
    "Yenisei": ["si", "as"],
    "Danube": ["eu"],
    "Great Salt Lake": ["na"],
    "Orange": ["af"],
    "Paraná": ["sa"],
    "Godavari": ["as"],
    "Rio Grande": ["na"],
    "Rhône": ["eu"],
    "Sacramento–San Joaquin": ["na"],
    "Zambezi": ["af"],
    "Ob": ["si", "eu", "as"],
    "Syr Darya": ["si", "as", "eu"],
    "Amu Darya": ["si", "as", "eu"],
    "Awash": ["af"],
    "Kaveri": ["as"],
    "Yangtze": ["as"],
}

_PROC = psutil.Process()


def rss_mb() -> float:
    return _PROC.memory_info().rss / (1024.0 * 1024.0)


def basin_paths(row: pd.Series) -> tuple[pathlib.Path, pathlib.Path]:
    slug = str(row["basin_slug"])
    grp = str(row["group"])
    if grp == "Core":
        return RES_CORE12 / "results" / "network_main_layer" / slug, RES_CORE12 / "work" / slug / "units.gpkg"
    if grp == "Extension":
        return RES_EXT15 / "results" / "network_main_layer" / slug, RES_EXT15 / "work" / slug / "units.gpkg"
    return RES_EXT15 / "work" / "yangtze_regression" / "HR_main", RES_CORE12 / "work" / slug / "units.gpkg"


def read_hyriv(reg: str, bbox: tuple[float, float, float, float], minord: int) -> gpd.GeoDataFrame:
    shp_dir = RES_PUBLIC / "hydrorivers" / f"HydroRIVERS_v10_{reg}_shp" / f"HydroRIVERS_v10_{reg}.shp"
    if shp_dir.exists():
        src = shp_dir.as_posix()
    else:
        zpath = (RES_PUBLIC / "hydrorivers" / f"HydroRIVERS_v10_{reg}_shp.zip").as_posix()
        src = f"/vsizip/{zpath}/HydroRIVERS_v10_{reg}_shp/HydroRIVERS_v10_{reg}.shp"
    return gpd.read_file(src, bbox=bbox, where=f"ORD_STRA >= {minord}", engine="pyogrio")


def nice_scale_km(target_km: float) -> int:
    for v in (2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000):
        if v >= target_km:
            return v
    return 2000


def clean_outer_mask(geom):
    if geom.is_empty:
        return geom
    total_a = geom.area
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    cleaned: list[Polygon] = []
    for g in polys:
        if g.geom_type != "Polygon" or g.area < 1e-4 * total_a:
            continue
        big_holes = [ring for ring in g.interiors if Polygon(ring).area >= 0.005 * total_a]
        cleaned.append(Polygon(g.exterior, big_holes))
    if not cleaned:
        return geom
    return cleaned[0] if len(cleaned) == 1 else MultiPolygon(cleaned)


def adaptive_unit_lw(n_units: int) -> float:
    if n_units <= 150:
        return 0.40
    if n_units <= 600:
        return 0.28
    if n_units <= 1500:
        return 0.20
    return 0.14


def adaptive_node_style(n_nodes: int) -> tuple[int, float, float, float, float]:
    tier = 0 if n_nodes <= 150 else (1 if n_nodes <= 600 else 2)
    scale = (60.0 / max(float(n_nodes), 60.0)) ** 0.44
    s_res = float(np.clip(18.5 * scale, 4.0, 18.5))
    s_sec = float(np.clip(23.5 * scale, 5.2, 23.5))
    lw_res = float(np.clip(0.55 * (s_res / 18.5) ** 0.45, 0.24, 0.55))
    lw_sec = float(np.clip(0.60 * (s_sec / 23.5) ** 0.45, 0.28, 0.60))
    return tier, s_res, s_sec, lw_res, lw_sec


def sanitize_lonlat_ticks(
    ax: plt.Axes,
    crs: str,
    ax_w_in: float,
    ax_h_in: float,
    fs: float = FS_MIN,
) -> None:
    assert fs >= FS_MIN
    lonlat_ticks(ax, crs, fs=fs, grid=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0

    xt = list(ax.get_xticks())
    xl = [t.get_text() for t in ax.get_xticklabels()]
    if len(xt) >= 4:
        x_in = [(v - x0) / dx * ax_w_in for v in xt]
        if min(b - a for a, b in zip(x_in, x_in[1:])) < 0.50:
            xt, xl = xt[::2], xl[::2]

    yt = list(ax.get_yticks())
    yl = [t.get_text() for t in ax.get_yticklabels()]
    if len(yt) >= 4:
        y_in = [(v - y0) / dy * ax_h_in for v in yt]
        if min(b - a for a, b in zip(y_in, y_in[1:])) < 0.44:
            yt, yl = yt[::2], yl[::2]

    if len(yt) >= 3:
        kept_yt, kept_yl = [], []
        for pos, lab in zip(yt, yl):
            if (pos - y0) / dy * ax_h_in >= 0.16 and (y1 - pos) / dy * ax_h_in >= 0.16:
                kept_yt.append(pos)
                kept_yl.append(lab)
        if len(kept_yt) >= 2:
            yt, yl = kept_yt, kept_yl

    if len(xt) >= 3:
        kept_xt, kept_xl = [], []
        for pos, lab in zip(xt, xl):
            if (pos - x0) / dx * ax_w_in >= 0.20 and (x1 - pos) / dx * ax_w_in >= 0.20:
                kept_xt.append(pos)
                kept_xl.append(lab)
        if len(kept_xt) >= 2:
            xt, xl = kept_xt, kept_xl

    for lbl in xl + yl:
        assert lbl not in ("0°N", "0°S", "0°E", "0°W"), f"Illegal zero-degree label: {lbl}"

    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=fs, color=C_TXT)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=fs, color=C_TXT, rotation=90, va="center")
    ax.tick_params(axis="x", length=2.2, width=0.55, pad=1.8, colors=C_TXT)
    ax.tick_params(axis="y", length=2.2, width=0.55, pad=1.8, labelrotation=90, colors=C_TXT)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def place_scalebar(
    ax: plt.Axes,
    mask,
    node_pts: list[tuple[float, float]],
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    wid_m: float,
    ax_h_in: float,
) -> tuple[int, str]:
    x0, x1 = xlim
    y0, y1 = ylim
    dx, dy = x1 - x0, y1 - y0
    km = nice_scale_km(0.2 * wid_m / 1000.0)
    bw = km * 1000.0
    bh = max(0.055 * dy, (0.26 / ax_h_in) * dy)
    mx = 0.032 * dx
    my = max(0.025 * dy, (0.12 / ax_h_in) * dy)

    cands = [
        ("lower right", x1 - mx - bw, y0 + my),
        ("lower left", x0 + mx, y0 + my),
        ("upper right", x1 - mx - bw, y1 - my - bh),
        ("upper left", x0 + mx, y1 - my - bh),
    ]
    pts_geom = [Point(p) for p in node_pts]
    seg_lines = [LineString([p, q]) for p, q in segs]

    def corner_score(idx_c: int, c: tuple[str, float, float]) -> float:
        _, cx, cy = c
        bx = sbox(cx - 0.012 * dx, cy - 0.012 * dy, cx + bw + 0.012 * dx, cy + bh + 0.012 * dy)
        area_frac = mask.intersection(bx).area / bx.area if bx.area > 0 else 0.0
        n_pts = sum(1 for pt in pts_geom if bx.contains(pt))
        bminx, bminy, bmaxx, bmaxy = bx.bounds
        n_edges = 0
        for (p, q), ln in zip(segs, seg_lines):
            if max(p[0], q[0]) < bminx or min(p[0], q[0]) > bmaxx or max(p[1], q[1]) < bminy or min(p[1], q[1]) > bmaxy:
                continue
            if bx.intersects(ln):
                n_edges += 1
        return area_frac + 15.0 * n_pts + 2.5 * n_edges + 0.001 * idx_c

    best_idx = min(range(len(cands)), key=lambda i: corner_score(i, cands[i]))
    corner_name, sx, sy_box = cands[best_idx]
    sy = sy_box + 0.22 * bh

    ax.plot([sx, sx + bw], [sy, sy], color="white", lw=3.2, alpha=0.88, solid_capstyle="butt", zorder=5.9)
    ax.plot([sx, sx + bw], [sy, sy], color=C_TXT, lw=1.55, solid_capstyle="butt", zorder=6.1)
    ax.annotate(
        f"{km:g} km",
        xy=(sx + bw / 2.0, sy),
        xytext=(0, 3.5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=FS_MIN,
        color=C_TXT,
        zorder=6.3,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.7),
    )
    return km, corner_name


def render_basin(no: int, num_df: pd.DataFrame, bt_df: pd.DataFrame) -> dict:
    """Render one basin figure (FS{no+6} / FigureS{no+6}) in Scheme A and free all memory."""
    t0 = time.perf_counter()
    row = num_df.loc[no]
    en = str(row["en"])
    slug = str(row["basin_slug"])
    grp = str(row["group"])
    net_dir, units_file = basin_paths(row)
    dem_p = basin_dem_path(slug, grp)

    nodes = gpd.read_file(net_dir / "nodes.gpkg")
    dag = rd(net_dir / "spill_dag.csv")
    un = gpd.read_file(units_file, layer="units")

    b = bt_df.loc[slug]
    n_units = len(un)
    n_nodes = len(nodes)
    assert n_units == int(b["unit_count"]), (en, n_units, int(b["unit_count"]))
    assert n_nodes == int(b["retained_node_count"]), (en, n_nodes, int(b["retained_node_count"]))

    area_km2 = float(b["basin_area_km2"])
    minord = 4 if area_km2 < 3e5 else (5 if area_km2 < 1e6 else 6)

    lon0, lat0, lon1, lat1 = un.total_bounds
    laea = f"+proj=laea +lat_0={(lat0 + lat1) / 2:.4f} +lon_0={(lon0 + lon1) / 2:.4f} +datum=WGS84 +units=m +no_defs"

    unp = un.to_crs(laea)
    xmin, ymin, xmax, ymax = unp.total_bounds
    wid, hgt = float(xmax - xmin), float(ymax - ymin)
    tol_m = 0.0015 * wid
    raw_union = unp.geometry.buffer(0).union_all()
    mask = clean_outer_mask(make_valid(raw_union.simplify(tol_m, preserve_topology=True)))
    del raw_union
    unp["geometry"] = unp.geometry.simplify(tol_m, preserve_topology=True).make_valid()

    # Scheme A multi-directional warm-ivory DEM hillshade (~1000 px wide, <10 MB RAM)
    hs_img, hs_ext = build_scheme_a_hillshade(dem_p, mask, laea, target_px_w=1000, erode_px=2, sigma=1.0)

    rv_parts = [read_hyriv(r, (lon0 - 0.1, lat0 - 0.1, lon1 + 0.1, lat1 + 0.1), minord) for r in REGION[en]]
    rv = pd.concat(rv_parts, ignore_index=True)
    del rv_parts
    rvp = gpd.clip(rv.to_crs(laea), mask)
    rvp = rvp[~rvp.is_empty]
    del rv
    gc.collect()

    npj = nodes.to_crs(laea)
    idx = {u: (float(g.x), float(g.y)) for u, g in zip(npj["NODE_UID"], npj.geometry)}
    segs = [(idx[a], idx[c]) for a, c in zip(dag["UP_UID"], dag["DOWN_UID"]) if a in idx and c in idx]
    n_edges = len(segs)
    n_sea = int(sum(1 for c in dag["DOWN_UID"] if c not in idx))
    assert n_edges + n_sea == len(dag), (en, n_edges, n_sea, len(dag))

    node_types = npj["NODE_TYPE"]
    res = npj[node_types == "RESERVOIR"]
    sec = npj[node_types == "ARTIFICIAL_SECTION"]
    oth = npj[~node_types.isin(["RESERVOIR", "ARTIFICIAL_SECTION"])]
    n_res, n_sec, n_oth = len(res), len(sec), len(oth)
    assert n_res + n_sec + n_oth == n_nodes and n_oth == 0

    ntier, s_res, s_sec, lw_res, lw_sec = adaptive_node_style(n_nodes)
    etier = 0 if n_edges <= 150 else (1 if n_edges <= 600 else 2)
    u_lw = adaptive_unit_lw(n_units)

    pad_x = 0.045 * wid
    pad_y = 0.045 * hgt
    xlim = (xmin - pad_x, xmax + pad_x)
    ylim = (ymin - pad_y, ymax + pad_y)
    asp = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])

    ax_w_in = min(6.20, 7.35 / asp)
    ax_h_in = ax_w_in * asp
    if ax_h_in < 2.75:
        ax_h_in = 2.75
        ax_w_in = min(6.20, ax_h_in / asp)

    left_in, right_in, top_in, bot_in = 0.36, 0.10, 0.10, 0.66
    fig_w_in = max(ax_w_in + left_in + right_in, 5.05)
    fig_h_in = ax_h_in + bot_in + top_in
    assert fig_w_in * 25.4 <= MAX_WIDTH_MM

    ax_left_in = (fig_w_in - ax_w_in) / 2.0 + 0.10
    if ax_left_in + ax_w_in > fig_w_in - 0.06:
        ax_left_in = fig_w_in - ax_w_in - 0.06
    if ax_left_in < 0.32:
        ax_left_in = 0.32

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    ax = fig.add_axes([ax_left_in / fig_w_in, bot_in / fig_h_in, ax_w_in / fig_w_in, ax_h_in / fig_h_in])

    # Layer 1 (L3 basemap): Scheme A warm-ivory hillshade + receding unit outlines + crisp slate border
    ax.imshow(hs_img, extent=hs_ext, origin="upper", interpolation="bilinear", zorder=0.8)
    unp.plot(
        ax=ax,
        facecolor="none",
        edgecolor=ATLAS_COLORS["unit_edge"],
        linewidth=u_lw,
        alpha=0.55,
        zorder=1.1,
    )
    gpd.GeoSeries([mask], crs=laea).boundary.plot(
        ax=ax, color=ATLAS_COLORS["basin_outline"], linewidth=0.78, zorder=1.8
    )

    # Layer 2 (L3/L2 hydrography): Strahler-graded translucent cobalt rivers (#5C9BC6 -> #216194)
    n_riv = len(rvp)
    if n_riv > 0:
        ords = rvp["ORD_STRA"].to_numpy(dtype=float)
        riv_cols = strahler_river_colors(ords, minord)
        riv_lws = 0.36 + 0.28 * np.clip(ords - minord, 0.0, 5.0)
        rvp.plot(ax=ax, color=riv_cols, linewidth=riv_lws, alpha=0.90, zorder=2.1)

    # Layer 3 (L2 network links): smooth quadratic Bezier spill arcs
    if etier == 0:
        draw_curved_spill_edges(
            ax, segs, with_arrows=True, rad=0.16, color=ATLAS_COLORS["spill_edge"],
            lw=0.58, alpha=0.82, mutation_scale=5.0, shrink_a=2.0, shrink_b=2.4, zorder=3.0,
        )
    elif etier == 1:
        draw_curved_spill_edges(
            ax, segs, with_arrows=True, rad=0.14, color=ATLAS_COLORS["spill_edge"],
            lw=0.40, alpha=0.66, mutation_scale=3.8, shrink_a=1.5, shrink_b=1.9, zorder=3.0,
        )
    else:
        draw_curved_spill_edges(
            ax, segs, with_arrows=False, rad=0.14, color=ATLAS_COLORS["spill_edge"],
            lw=0.25, alpha=0.45, zorder=3.0,
        )

    # Layer 4 (L1 hero nodes): deep-sea blue circles (reservoirs) & warm amber diamonds (outlets)
    if n_res > 0:
        ax.scatter(
            res.geometry.x, res.geometry.y, s=s_res, marker="o",
            facecolor=ATLAS_COLORS["reservoir"], edgecolor="white", linewidth=lw_res, zorder=4.2,
        )
    if n_sec > 0:
        ax.scatter(
            sec.geometry.x, sec.geometry.y, s=s_sec, marker="D",
            facecolor=ATLAS_COLORS["zone_outlet"], edgecolor="white", linewidth=lw_sec, zorder=4.6,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C_MAP_FRAME)
        sp.set_linewidth(0.65)
    sanitize_lonlat_ticks(ax, laea, ax_w_in=ax_w_in, ax_h_in=ax_h_in, fs=FS_MIN)

    node_pts = list(zip(npj.geometry.x, npj.geometry.y))
    km, sb_corner = place_scalebar(ax, mask, node_pts, segs, xlim, ylim, wid_m=wid, ax_h_in=ax_h_in)

    # Clean 2-row centered bottom legend (zero parenthetical counts)
    h_spill = Line2D([0], [0], color=ATLAS_COLORS["spill_edge"], linewidth=0.95, label="Spill edge")
    handles_row1 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ATLAS_COLORS["reservoir"],
               markeredgecolor="white", markeredgewidth=0.55, markersize=5.8, label="Reservoir node"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=ATLAS_COLORS["zone_outlet"],
               markeredgecolor="white", markeredgewidth=0.55, markersize=5.5, label="Zone-outlet node"),
        h_spill,
    ]
    handles_row2 = [
        Patch(facecolor=ATLAS_COLORS["unit_fill"], edgecolor=ATLAS_COLORS["unit_edge"],
              linewidth=0.65, label="Computing unit"),
        Line2D([0], [0], color=ATLAS_COLORS["river"], linewidth=1.45,
               label=f"HydroRIVERS, Strahler order ≥{minord}"),
    ]
    for _h in handles_row1 + handles_row2:
        _lbl = _h.get_label()
        assert "(" not in _lbl and ")" not in _lbl

    leg_kw = dict(
        loc="upper center",
        fontsize=FS_MIN,
        columnspacing=1.45,
        handlelength=1.75,
        handletextpad=0.50,
        frameon=False,
        borderpad=0.0,
        borderaxespad=0.0,
    )
    leg1 = ax.legend(
        handles=handles_row1,
        handler_map={h_spill: _CurvedSpillLegendHandler(with_arrow=(etier < 2))},
        bbox_to_anchor=(0.5, -0.25 / ax_h_in),
        ncol=3,
        **leg_kw,
    )
    ax.add_artist(leg1)
    ax.legend(handles=handles_row2, bbox_to_anchor=(0.5, -0.44 / ax_h_in), ncol=2, **leg_kw)

    stem = f"FS{no + 6}_basin_{en.replace(' ', '_').replace('–', '-')}"
    pdf_name = f"FigureS{no + 6}"
    png_path, pdf_path = save_fig(fig, stem=stem, pdf_name=pdf_name, out_dir=OUT, pdf_dir=PDF_OUT, prev_dir=PREV)

    with Image.open(png_path) as im:
        png_w_mm = round(im.width / DPI * 25.4, 2)
        png_h_mm = round(im.height / DPI * 25.4, 2)
    assert png_w_mm <= MAX_WIDTH_MM

    # Strict memory release after every basin
    plt.close(fig)
    del hs_img, unp, rvp, npj, un, nodes, dag, mask, segs, res, sec, oth, node_pts, fig, ax
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    mem_now = round(rss_mb(), 1)
    assert mem_now < 20480.0, f"Memory ceiling exceeded: {mem_now:.1f} MB"
    rec = dict(
        no=no, fig_id=f"FS{no + 6}", pdf_name=f"{pdf_name}.pdf", stem=stem,
        basin_en=en, basin_slug=slug, group=grp, area_km2=round(area_km2, 1),
        units=n_units, nodes=n_nodes, reservoirs=n_res, zone_outlets=n_sec,
        spill_edges_node_to_node=n_edges, edges_to_sea_or_terminal_sink=n_sea,
        strahler_min=minord, river_segments=n_riv, node_tier=ntier, edge_tier=etier,
        scalebar_km=km, scalebar_corner=sb_corner, png_width_mm=png_w_mm,
        png_height_mm=png_h_mm, elapsed_s=elapsed, rss_mb=mem_now,
    )
    print(
        f"  [{no:02d}/28 {STYLE_MODE}] {rec['fig_id']:4s} {en:24s} | u={n_units:5,d} n={n_nodes:4,d} "
        f"e={n_edges:4,d} | {png_w_mm:.1f}x{png_h_mm:.1f}mm | sb={km}km@{sb_corner} | {elapsed:.1f}s | RSS={mem_now:.0f}MB"
    )
    return rec


def main() -> None:
    assert fig_style_v4.STYLE_MODE == "scheme_a_v4"
    num_df = rd(BASIN_INDEX_CSV).set_index("no")
    bt_df = rd(BASIN_TABLE_CSV).set_index("basin_slug")
    assert len(num_df) == 28

    todo = [int(a) for a in sys.argv[1:]] or list(range(1, 29))
    full_run = len(sys.argv) == 1

    existing: dict[int, dict] = {}
    if not full_run and COUNTS_CHECK_CSV.exists():
        with open(COUNTS_CHECK_CSV, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                existing[int(r["no"])] = r

    t_all = time.perf_counter()
    peak_rss = rss_mb()
    for no in todo:
        rec = render_basin(no, num_df, bt_df)
        existing[no] = rec
        peak_rss = max(peak_rss, rec["rss_mb"])

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    ordered = [existing[k] for k in sorted(existing)]
    with open(COUNTS_CHECK_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ordered[0].keys()))
        w.writeheader()
        w.writerows(ordered)
    print(
        f"[ATLAS {STYLE_MODE}] Rendered {len(todo)}/28 basins in {time.perf_counter()-t_all:.1f}s "
        f"(peak RSS={peak_rss:.1f} MB) -> {COUNTS_CHECK_CSV}"
    )


if __name__ == "__main__":
    main()
