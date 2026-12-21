# -*- coding: utf-8 -*-
"""F2: Automated water-allocation network of the Yangtze basin (Round-5 Scheme A cartography).

Three panels (W2 = 7.48 in = 190.0 mm <= 190.5 mm):
  (a) Whole Yangtze basin automated network (3,584 computing units, 1,926 nodes: 1,146 reservoirs
      + 780 zone outlets, HydroRIVERS Strahler >= 6, smooth Bezier spill DAG) over a soft Scheme A
      warm-ivory multi-directional DEM hillshade (#ECEAE4 -> #FAF9F6 -> #FFFFFF), receding fine
      gray computing units (#CBD3DA), Strahler-graded cobalt rivers (#5C9BC6 -> #216194), and
      colorblind-safe two-tone nodes (deep-sea blue #1B4965 reservoirs; warm amber #C86D2D outlets).
  (b) Zoomed upper Wujiang tributary sub-basin (Wujiangdu outlet, 31 nodes, 62 units, 27,589 km2)
      with internal warm-ivory hillshade, Strahler >= 4 cobalt rivers, 30 curved directed Bezier
      spill arrows, and two-tone nodes.
  (c) Diagonally ordered unit-node first-arrival share matrix (62 x 31).

100% public global main data layer (read-only); memory-safe del + gc.collect().
"""
from __future__ import annotations

import argparse
from collections import deque
import gc
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v4 import (
    C_BASIN_EDGE,
    C_DELTA_FOCUS,
    C_OUTLET,
    C_RESERVOIR,
    C_RIV,
    C_SPILL,
    C_TXT,
    C_UNIT,
    C_UNIT_EDGE,
    ENTITY_LOCKS,
    FS_MIN,
    OUT,
    PDF_OUT,
    PREV,
    RES_CORE12,
    RES_EXT15,
    RES_PUBLIC,
    STYLE_MODE,
    VAL_DIR,
    W2,
    basin_dem_path,
    build_scheme_a_hillshade,
    draw_curved_spill_edges,
    lonlat_ticks,
    make_hydro_matrix_cmap,
    plabel,
    rd,
    save_fig,
    strahler_river_colors,
    text_halo,
)

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, box as sbox


class _CurvedArrowLegendHandler(HandlerBase):
    """Draw a miniature gently curved Bezier spill arrow in the legend."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ymid = ydescent + 0.5 * height
        arr = FancyArrowPatch(
            (xdescent + 0.5, ymid),
            (xdescent + width - 0.5, ymid),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="-|>",
            mutation_scale=5.8,
            lw=orig_handle.get_linewidth(),
            color=orig_handle.get_color(),
            transform=trans,
        )
        return [arr]


# ---------------------------------------------------------------------------
# Figure-level 1:1 Theme H Scheme A COLOR_SEMANTICS lock
# ---------------------------------------------------------------------------
F2_COLORS = {
    "unit_fill": C_UNIT,            # #FAF9F6
    "unit_edge": C_UNIT_EDGE,       # #CBD3DA
    "basin_outline": C_BASIN_EDGE,  # #5E6B78
    "river": C_RIV,                 # #3E7EAD
    "spill_edge": C_SPILL,          # #3A4B5C
    "reservoir": C_RESERVOIR,       # #1B4965
    "zone_outlet": C_OUTLET,        # #C86D2D
    "zoom_box": C_DELTA_FOCUS,      # #9E2A2B
}
_HYDRO_LOCK = ENTITY_LOCKS["hydrology_map"]
for _k in ("reservoir", "zone_outlet", "river", "spill_edge", "unit_fill", "unit_edge", "basin_outline"):
    assert F2_COLORS[_k] == _HYDRO_LOCK[_k], f"Scheme A Theme H mismatch on {_k}"

C_MAP_FRAME = "#AEB7C0"
SUBBASIN_ROOT = "GDW_1731"
SUBBASIN_NAME = "Upper Wujiang (Wujiangdu)"
STATS_JSON = VAL_DIR / "f2_yangtze_stats.json"


def _read_hyriv_as(bbox: tuple[float, float, float, float], minord: int) -> gpd.GeoDataFrame:
    src = (
        RES_PUBLIC
        / "hydrorivers"
        / "HydroRIVERS_v10_as_shp"
        / "HydroRIVERS_v10_as.shp"
    ).as_posix()
    return gpd.read_file(src, bbox=bbox, where=f"ORD_STRA >= {minord}", engine="pyogrio")


def _clean_outer_mask(geom):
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


def _sanitize_lonlat_ticks(
    ax: plt.Axes,
    crs: str,
    ax_w_in: float,
    ax_h_in: float,
    step_lon: float | None = None,
    step_lat: float | None = None,
    fs: float = FS_MIN,
) -> None:
    assert fs >= FS_MIN
    lonlat_ticks(ax, crs, step_lon=step_lon, step_lat=step_lat, fs=fs, grid=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0

    xt = list(ax.get_xticks())
    xl = [t.get_text() for t in ax.get_xticklabels()]
    if len(xt) >= 3:
        kept_xt, kept_xl = [], []
        for pos, lab in zip(xt, xl):
            if (pos - x0) / dx * ax_w_in >= 0.22 and (x1 - pos) / dx * ax_w_in >= 0.22:
                kept_xt.append(pos)
                kept_xl.append(lab)
        if len(kept_xt) >= 2:
            xt, xl = kept_xt, kept_xl

    yt = list(ax.get_yticks())
    yl = [t.get_text() for t in ax.get_yticklabels()]
    if len(yt) >= 3:
        kept_yt, kept_yl = [], []
        for pos, lab in zip(yt, yl):
            if (pos - y0) / dy * ax_h_in >= 0.18 and (y1 - pos) / dy * ax_h_in >= 0.18:
                kept_yt.append(pos)
                kept_yl.append(lab)
        if len(kept_yt) >= 2:
            yt, yl = kept_yt, kept_yl

    for lbl in xl + yl:
        assert lbl not in ("0°N", "0°S", "0°E", "0°W"), f"Illegal zero-degree tick: {lbl}"

    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=fs, color=C_TXT)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=fs, color=C_TXT, rotation=90, va="center")
    ax.tick_params(axis="x", length=2.2, width=0.55, pad=1.8, colors=C_TXT)
    ax.tick_params(axis="y", length=2.2, width=0.55, pad=1.8, labelrotation=90, colors=C_TXT)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def _draw_metric_scalebar(
    ax: plt.Axes,
    km: int,
    loc_frac: tuple[float, float],
    ha_anchor: str = "left",
    fs: float = FS_MIN,
) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx, dy = x1 - x0, y1 - y0
    bw = km * 1000.0
    sy = y0 + loc_frac[1] * dy
    sx = (x0 + loc_frac[0] * dx - bw) if ha_anchor == "right" else (x0 + loc_frac[0] * dx)
    ax.plot([sx, sx + bw], [sy, sy], color="white", lw=3.2, alpha=0.88, solid_capstyle="butt", zorder=7.0)
    ax.plot([sx, sx + bw], [sy, sy], color=C_TXT, lw=1.55, solid_capstyle="butt", zorder=7.2)
    ax.annotate(
        f"{km:g} km",
        xy=(sx + 0.5 * bw, sy),
        xytext=(0, 3.2),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=fs,
        color=C_TXT,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6),
        zorder=7.4,
    )


def _topo_order_subbasin(sub_nodes: set[str], sub_dag_in: pd.DataFrame, nd_idx: gpd.GeoDataFrame) -> list[str]:
    up_children: dict[str, list[str]] = {u: [] for u in sub_nodes}
    for r in sub_dag_in.itertuples():
        if r.UP_UID in sub_nodes and r.DOWN_UID in sub_nodes:
            up_children[r.DOWN_UID].append(r.UP_UID)

    order: list[str] = []
    visited: set[str] = set()

    def _dfs(u: str) -> None:
        visited.add(u)
        kids = sorted(
            up_children.get(u, []),
            key=lambda k: (float(nd_idx.loc[k].geometry.x), -float(nd_idx.loc[k].geometry.y)),
        )
        for k in kids:
            if k not in visited:
                _dfs(k)
        order.append(u)

    _dfs(SUBBASIN_ROOT)
    for u in sorted(sub_nodes):
        if u not in visited:
            order.append(u)
    assert len(order) == len(sub_nodes)
    return order


def build_figure() -> tuple[plt.Figure, dict]:
    # 1. Load 100% public global main-data-layer Yangtze files
    net_dir = RES_EXT15 / "work" / "28_Yangtze" / "HR_main"
    nd = gpd.read_file(net_dir / "nodes.gpkg")
    dag = rd(net_dir / "spill_dag.csv")
    br = rd(net_dir / "unit_node_shares.csv")
    un = gpd.read_file(RES_CORE12 / "work" / "28_Yangtze" / "units.gpkg", layer="units")
    dem_p = basin_dem_path("28_Yangtze", "Yangtze")

    n_units_all = len(un)
    n_nodes_all = len(nd)
    n_res_all = int((nd["NODE_TYPE"] == "RESERVOIR").sum())
    n_sec_all = int((nd["NODE_TYPE"] == "ARTIFICIAL_SECTION").sum())
    assert n_units_all == 3584 and n_nodes_all == 1926 and (n_res_all + n_sec_all == n_nodes_all)

    # 2. Extract upstream sub-basin rooted at GDW_1731 (Wujiangdu)
    up_map: dict[str, list[str]] = {}
    for r in dag.itertuples():
        up_map.setdefault(r.DOWN_UID, []).append(r.UP_UID)

    sub_nodes_set: set[str] = set()
    q_stack = deque([SUBBASIN_ROOT])
    while q_stack:
        u = q_stack.popleft()
        if u in sub_nodes_set:
            continue
        sub_nodes_set.add(u)
        for v in up_map.get(u, []):
            q_stack.append(v)

    sub_nd = nd[nd["NODE_UID"].isin(sub_nodes_set)].copy()
    sub_res_n = int((sub_nd["NODE_TYPE"] == "RESERVOIR").sum())
    sub_sec_n = int((sub_nd["NODE_TYPE"] == "ARTIFICIAL_SECTION").sum())
    assert len(sub_nd) == 31 and sub_res_n == 16 and sub_sec_n == 15

    sub_dag_in = dag[dag["UP_UID"].isin(sub_nodes_set) & dag["DOWN_UID"].isin(sub_nodes_set)].copy()
    sub_dag_out = dag[dag["UP_UID"].isin(sub_nodes_set) & ~dag["DOWN_UID"].isin(sub_nodes_set)].copy()
    assert len(sub_dag_in) == 30 and len(sub_dag_out) == 1

    br_node = br[br["KIND"] == "NODE"].copy()
    dom = br_node.groupby(["UNIT_CODE", "REP_UID"])["SHARE"].sum().reset_index()
    dom_best = dom.sort_values(["SHARE", "REP_UID"], ascending=[False, True]).drop_duplicates("UNIT_CODE")
    sub_unit_codes = set(dom_best[dom_best["REP_UID"].isin(sub_nodes_set)]["UNIT_CODE"])
    sub_un = un[un["UNIT_CODE"].isin(sub_unit_codes)].copy()
    assert len(sub_un) == 62

    nd_idx = nd.set_index("NODE_UID")
    col_order = _topo_order_subbasin(sub_nodes_set, sub_dag_in, nd_idx)
    m_raw = (
        br_node[(br_node["UNIT_CODE"].isin(sub_unit_codes)) & (br_node["REP_UID"].isin(sub_nodes_set))]
        .pivot_table(index="UNIT_CODE", columns="REP_UID", values="SHARE", aggfunc="sum")
        .fillna(0.0)
    )
    m = m_raw.reindex(columns=col_order, fill_value=0.0)
    dom_col_idx = np.argmax(m.to_numpy(dtype=float), axis=1)
    dom_val = np.max(m.to_numpy(dtype=float), axis=1)
    row_order = [m.index[i] for i in np.lexsort((-dom_val, dom_col_idx))]
    m = m.loc[row_order]
    assert m.shape == (62, 31)
    mat_vals = m.to_numpy(dtype=float)
    row_sums = mat_vals.sum(axis=1)
    assert np.all((mat_vals >= 0.0) & (mat_vals <= 1.0 + 1e-9)) and float(row_sums.min()) > 0.85

    # 3. Projections
    lon0, lat0, lon1, lat1 = un.total_bounds
    laea_a = f"+proj=laea +lat_0={(lat0 + lat1) / 2:.4f} +lon_0={(lon0 + lon1) / 2:.4f} +datum=WGS84 +units=m +no_defs"
    slon0, slat0, slon1, slat1 = sub_un.total_bounds
    root_pt_wgs = nd_idx.loc[SUBBASIN_ROOT].geometry
    slon1 = max(slon1, float(root_pt_wgs.x))
    slat1 = max(slat1, float(root_pt_wgs.y))
    laea_b = f"+proj=laea +lat_0={(slat0 + slat1) / 2:.4f} +lon_0={(slon0 + slon1) / 2:.4f} +datum=WGS84 +units=m +no_defs"

    # Panel (a) geometries & Scheme A hillshade
    un_a = un.to_crs(laea_a)
    axmin, aymin, axmax, aymax = un_a.total_bounds
    awid, ahgt = float(axmax - axmin), float(aymax - aymin)
    tol_a = 0.0014 * awid
    mask_a = _clean_outer_mask(make_valid(un_a.geometry.buffer(0).union_all().simplify(tol_a, preserve_topology=True)))
    un_a["geometry"] = un_a.geometry.simplify(tol_a, preserve_topology=True).make_valid()

    hs_a, ext_a = build_scheme_a_hillshade(dem_p, mask_a, laea_a, target_px_w=1100, erode_px=2, sigma=1.0)

    rv_a_raw = _read_hyriv_as((lon0 - 0.1, lat0 - 0.1, lon1 + 0.1, lat1 + 0.1), minord=6)
    rv_a = gpd.clip(rv_a_raw.to_crs(laea_a), mask_a)
    rv_a = rv_a[~rv_a.is_empty]
    del rv_a_raw
    gc.collect()

    nd_a = nd.to_crs(laea_a)
    idx_a = {u: (float(g.x), float(g.y)) for u, g in zip(nd_a["NODE_UID"], nd_a.geometry)}
    segs_a = [(idx_a[u], idx_a[v]) for u, v in zip(dag["UP_UID"], dag["DOWN_UID"]) if u in idx_a and v in idx_a]
    n_edges_all = len(segs_a)
    n_sea_all = int(sum(1 for v in dag["DOWN_UID"] if v not in idx_a))
    assert n_edges_all + n_sea_all == len(dag)

    sub_un_in_a = sub_un.to_crs(laea_a)
    sub_nd_in_a = sub_nd.to_crs(laea_a)
    zx0 = min(sub_un_in_a.total_bounds[0], sub_nd_in_a.total_bounds[0]) - 22_000.0
    zy0 = min(sub_un_in_a.total_bounds[1], sub_nd_in_a.total_bounds[1]) - 22_000.0
    zx1 = max(sub_un_in_a.total_bounds[2], sub_nd_in_a.total_bounds[2]) + 22_000.0
    zy1 = max(sub_un_in_a.total_bounds[3], sub_nd_in_a.total_bounds[3]) + 22_000.0
    sub_mask_a = sub_un_in_a.geometry.buffer(0).union_all()

    # Panel (b) geometries & internal Scheme A hillshade (erode_px=0 because sub-basin is interior)
    sub_un_b = sub_un.to_crs(laea_b)
    sub_nd_b = sub_nd.to_crs(laea_b)
    sub_area_km2 = float(sub_un_b.area.sum() / 1e6)
    assert abs(sub_area_km2 - 27588.7) < 5.0
    sub_mask_b = make_valid(sub_un_b.geometry.buffer(0).union_all())
    assert sub_mask_b.geom_type == "Polygon"

    hs_b, ext_b = build_scheme_a_hillshade(dem_p, sub_mask_b, laea_b, target_px_w=900, erode_px=0, sigma=0.9)

    bxmin = min(sub_un_b.total_bounds[0], sub_nd_b.total_bounds[0])
    bymin = min(sub_un_b.total_bounds[1], sub_nd_b.total_bounds[1])
    bxmax = max(sub_un_b.total_bounds[2], sub_nd_b.total_bounds[2])
    bymax = max(sub_un_b.total_bounds[3], sub_nd_b.total_bounds[3])
    bwid, bhgt = float(bxmax - bxmin), float(bymax - bymin)
    b_xlim = (bxmin - 0.075 * bwid, bxmax + 0.165 * bwid)
    b_ylim = (bymin - 0.095 * bhgt, bymax + 0.095 * bhgt)
    b_frame_box = sbox(b_xlim[0], b_ylim[0], b_xlim[1], b_ylim[1])

    ctx_un = un.cx[slon0 - 0.8 : slon1 + 0.8, slat0 - 0.8 : slat1 + 0.8].to_crs(laea_b)
    ctx_un = gpd.clip(ctx_un, b_frame_box)

    rv_b_raw = _read_hyriv_as((slon0 - 0.6, slat0 - 0.6, slon1 + 0.6, slat1 + 0.6), minord=4)
    rv_b_proj = gpd.clip(rv_b_raw.to_crs(laea_b), b_frame_box)
    rv_b_in = gpd.clip(rv_b_proj, sub_mask_b.buffer(4500.0))
    rv_b_in = rv_b_in[~rv_b_in.is_empty]
    del rv_b_raw
    gc.collect()

    idx_b = {u: (float(g.x), float(g.y)) for u, g in zip(sub_nd_b["NODE_UID"], sub_nd_b.geometry)}
    segs_b_in = [(idx_b[u], idx_b[v]) for u, v in zip(sub_dag_in["UP_UID"], sub_dag_in["DOWN_UID"])]
    assert len(segs_b_in) == 30

    down_uid = str(sub_dag_out["DOWN_UID"].iloc[0])
    down_pt_b = nd[nd["NODE_UID"] == down_uid].to_crs(laea_b).geometry.iloc[0]
    root_pt_b = idx_b[SUBBASIN_ROOT]

    # 4. Figure layout (W2 = 190.0 mm)
    fig_h = 6.32
    fig = plt.figure(figsize=(W2, fig_h), facecolor="white")

    a_xlim = (axmin - 0.030 * awid, axmax + 0.030 * awid)
    a_ylim = (aymin - 0.042 * ahgt, aymax + 0.042 * ahgt)
    a = fig.add_axes([0.056, 0.515, 0.906, 0.440])
    b = fig.add_axes([0.056, 0.105, 0.530, 0.352])
    c = fig.add_axes([0.650, 0.105, 0.256, 0.352])
    cax = fig.add_axes([0.918, 0.118, 0.014, 0.326])

    # ---- Panel (a): Whole Yangtze Scheme A ----
    a.imshow(hs_a, extent=ext_a, origin="upper", interpolation="bilinear", zorder=0.8)
    un_a.plot(
        ax=a,
        facecolor="none",
        edgecolor=F2_COLORS["unit_edge"],
        linewidth=0.14,
        alpha=0.55,
        zorder=1.1,
    )
    gpd.GeoSeries([sub_mask_a], crs=laea_a).plot(
        ax=a, facecolor="#F3D8D3", edgecolor="none", alpha=0.48, zorder=1.4
    )
    gpd.GeoSeries([mask_a], crs=laea_a).boundary.plot(
        ax=a, color=F2_COLORS["basin_outline"], linewidth=0.78, zorder=1.8
    )

    if len(rv_a) > 0:
        ord_a = rv_a["ORD_STRA"].to_numpy(dtype=float)
        riv_cols_a = strahler_river_colors(ord_a, 6)
        riv_lws_a = 0.36 + 0.28 * np.clip(ord_a - 6.0, 0.0, 4.0)
        rv_a.plot(ax=a, color=riv_cols_a, linewidth=riv_lws_a, alpha=0.90, zorder=2.1)

    # Smooth curved Bezier spill arcs (no arrowheads for 1,923 dense edges -> airy, zero blobs)
    draw_curved_spill_edges(
        a,
        segs_a,
        with_arrows=False,
        rad=0.14,
        color=F2_COLORS["spill_edge"],
        lw=0.25,
        alpha=0.45,
        zorder=3.0,
    )

    res_a = nd_a[nd_a["NODE_TYPE"] == "RESERVOIR"]
    sec_a = nd_a[nd_a["NODE_TYPE"] == "ARTIFICIAL_SECTION"]
    a.scatter(
        res_a.geometry.x,
        res_a.geometry.y,
        s=4.8,
        marker="o",
        facecolor=F2_COLORS["reservoir"],
        edgecolor="white",
        linewidths=0.24,
        zorder=4.2,
    )
    a.scatter(
        sec_a.geometry.x,
        sec_a.geometry.y,
        s=6.0,
        marker="D",
        facecolor=F2_COLORS["zone_outlet"],
        edgecolor="white",
        linewidths=0.28,
        zorder=4.6,
    )

    a.add_patch(
        Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            facecolor="none",
            edgecolor=F2_COLORS["zoom_box"],
            linewidth=1.25,
            linestyle="--",
            zorder=6.0,
        )
    )
    a.text(
        zx0 + 0.5 * (zx1 - zx0),
        zy0 - 22_000.0,
        "b",
        fontsize=8.0,
        fontweight="bold",
        color=F2_COLORS["zoom_box"],
        ha="center",
        va="top",
        bbox=text_halo(alpha=0.92, pad=0.35),
        zorder=6.8,
    )

    a.set_xlim(*a_xlim)
    a.set_ylim(*a_ylim)
    a.set_aspect("equal", anchor="W")
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_color(C_MAP_FRAME)
        sp.set_linewidth(0.65)
    fig.canvas.draw()
    pos_a = a.get_position()
    _sanitize_lonlat_ticks(
        a, laea_a, ax_w_in=pos_a.width * W2, ax_h_in=pos_a.height * fig_h, step_lon=5, step_lat=4, fs=FS_MIN
    )
    _draw_metric_scalebar(a, km=500, loc_frac=(0.035, 0.105), ha_anchor="left", fs=FS_MIN)

    # ---- Panel (b): Zoomed upper Wujiang sub-basin (Scheme A) ----
    ctx_un.plot(ax=b, facecolor="#FAFBFD", edgecolor="#E4E9EE", linewidth=0.30, zorder=0.6)
    if len(rv_b_proj) > 0:
        rv_b_proj.plot(ax=b, color="#C9DCE9", linewidth=0.38, alpha=0.52, zorder=0.9)

    b.imshow(hs_b, extent=ext_b, origin="upper", interpolation="bilinear", zorder=1.3)
    sub_un_b.plot(
        ax=b,
        facecolor="none",
        edgecolor="#AEB8C2",
        linewidth=0.44,
        alpha=0.65,
        zorder=1.6,
    )
    gpd.GeoSeries([sub_mask_b], crs=laea_b).boundary.plot(
        ax=b, color=F2_COLORS["basin_outline"], linewidth=1.02, zorder=2.0
    )

    if len(rv_b_in) > 0:
        ord_b = rv_b_in["ORD_STRA"].to_numpy(dtype=float)
        riv_cols_b = strahler_river_colors(ord_b, 4)
        riv_lws_b = 0.52 + 0.36 * np.clip(ord_b - 4.0, 0.0, 4.0)
        rv_b_in.plot(ax=b, color=riv_cols_b, linewidth=riv_lws_b, alpha=0.92, zorder=2.4)

    # 30 curved directed internal Bezier spill arrows
    draw_curved_spill_edges(
        b,
        segs_b_in,
        with_arrows=True,
        rad=0.16,
        color=F2_COLORS["spill_edge"],
        lw=0.72,
        alpha=0.84,
        mutation_scale=6.2,
        shrink_a=2.8,
        shrink_b=3.5,
        zorder=3.4,
    )

    # 1 outgoing downstream curved stub from Wujiangdu
    dx_out = float(down_pt_b.x) - root_pt_b[0]
    dy_out = float(down_pt_b.y) - root_pt_b[1]
    dist_out = float(np.hypot(dx_out, dy_out))
    stub_len = min(dist_out, 24_000.0)
    out_tip = (root_pt_b[0] + dx_out / dist_out * stub_len, root_pt_b[1] + dy_out / dist_out * stub_len)
    b.add_patch(
        FancyArrowPatch(
            posA=root_pt_b,
            posB=out_tip,
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>",
            color=F2_COLORS["spill_edge"],
            linewidth=0.78,
            linestyle="--",
            alpha=0.82,
            mutation_scale=6.2,
            shrinkA=3.0,
            shrinkB=0.5,
            zorder=3.3,
        )
    )

    res_b = sub_nd_b[sub_nd_b["NODE_TYPE"] == "RESERVOIR"]
    sec_b = sub_nd_b[sub_nd_b["NODE_TYPE"] == "ARTIFICIAL_SECTION"]
    b.scatter(
        sec_b.geometry.x,
        sec_b.geometry.y,
        s=28,
        marker="D",
        facecolor=F2_COLORS["zone_outlet"],
        edgecolor="white",
        linewidths=0.65,
        zorder=4.8,
    )
    b.scatter(
        res_b.geometry.x,
        res_b.geometry.y,
        s=25,
        marker="o",
        facecolor=F2_COLORS["reservoir"],
        edgecolor="white",
        linewidths=0.62,
        zorder=5.2,
    )

    b.annotate(
        "Wujiangdu\noutlet",
        xy=root_pt_b,
        xytext=(root_pt_b[0] + 15_000.0, root_pt_b[1] - 32_000.0),
        fontsize=FS_MIN,
        fontweight="bold",
        color=F2_COLORS["reservoir"],
        ha="center",
        va="top",
        linespacing=1.10,
        bbox=text_halo(alpha=0.92, pad=0.4),
        arrowprops=dict(arrowstyle="-", color=F2_COLORS["reservoir"], lw=0.65, shrinkA=1.5, shrinkB=3.6),
        zorder=6.5,
    )

    b.set_xlim(*b_xlim)
    b.set_ylim(*b_ylim)
    b.set_aspect("equal", anchor="W")
    for sp in b.spines.values():
        sp.set_visible(True)
        sp.set_color(C_MAP_FRAME)
        sp.set_linewidth(0.65)
    fig.canvas.draw()
    pos_b = b.get_position()
    _sanitize_lonlat_ticks(
        b, laea_b, ax_w_in=pos_b.width * W2, ax_h_in=pos_b.height * fig_h, step_lon=1.0, step_lat=0.5, fs=FS_MIN
    )
    _draw_metric_scalebar(b, km=50, loc_frac=(0.955, 0.085), ha_anchor="right", fs=FS_MIN)

    # ---- Panel (c): 62 x 31 Unit-node first-arrival share matrix ----
    cmap = make_hydro_matrix_cmap()
    masked_m = np.where(mat_vals > 0.0, mat_vals, np.nan)
    im = c.imshow(masked_m, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")

    c.set_xlabel("First-arrival node", fontsize=7.5, labelpad=3.8)
    c.set_ylabel("Computing unit", fontsize=7.5, labelpad=3.2)
    xt_idx = [0, 9, 19, 29]
    yt_idx = [0, 9, 19, 29, 39, 49, 59]
    c.set_xticks(xt_idx)
    c.set_xticklabels([str(i + 1) for i in xt_idx], fontsize=FS_MIN)
    c.set_yticks(yt_idx)
    c.set_yticklabels([str(i + 1) for i in yt_idx], fontsize=FS_MIN)
    c.tick_params(axis="both", labelsize=FS_MIN, length=2.2, width=0.55, pad=1.8)
    for sp in c.spines.values():
        sp.set_visible(True)
        sp.set_color(C_MAP_FRAME)
        sp.set_linewidth(0.65)

    c_left = pos_b.x1 + 0.072
    c_width = max(0.240, pos_a.x1 - c_left - 0.056)
    c.set_position([c_left, pos_b.y0, c_width, pos_b.height])
    cax.set_position([c_left + c_width + 0.012, pos_b.y0 + 0.025 * pos_b.height, 0.014, pos_b.height * 0.95])

    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=FS_MIN, length=2.0, width=0.55, pad=2.0)
    cb.set_label("Share of unit pixels", fontsize=7.0, labelpad=3.8)
    cb.outline.set_edgecolor(C_MAP_FRAME)
    cb.outline.set_linewidth(0.60)

    fig.canvas.draw()
    plabel(a, "a", x=-0.024, y=1.022, ha="right")
    plabel(b, "b", x=-0.036, y=1.032, ha="right")
    plabel(c, "c", x=-0.095, y=1.032, ha="right")

    # Shared bottom legend with Scheme A two-tone nodes & curved spill arc
    h_spill = Line2D([0], [0], color=F2_COLORS["spill_edge"], lw=0.95, label="Spill edge")
    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=F2_COLORS["reservoir"],
               markeredgecolor="white", markeredgewidth=0.55, ms=5.8, label="Reservoir node"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=F2_COLORS["zone_outlet"],
               markeredgecolor="white", markeredgewidth=0.55, ms=5.6, label="Zone-outlet node"),
        h_spill,
        Patch(facecolor=F2_COLORS["unit_fill"], edgecolor=F2_COLORS["unit_edge"], linewidth=0.65, label="Computing unit"),
        Line2D([0], [0], color=F2_COLORS["river"], lw=1.45, label="HydroRIVERS"),
    ]
    fig.legend(
        handles=leg_handles,
        handler_map={h_spill: _CurvedArrowLegendHandler()},
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        ncol=5,
        frameon=False,
        fontsize=FS_MIN,
        handlelength=1.65,
        handletextpad=0.42,
        columnspacing=1.25,
        borderpad=0.0,
    )

    stats = {
        "basin": "Yangtze",
        "style": STYLE_MODE,
        "whole_basin": {
            "computing_units": n_units_all,
            "nodes_total": n_nodes_all,
            "reservoirs": n_res_all,
            "zone_outlets": n_sec_all,
            "spill_edges_node_to_node": n_edges_all,
            "edges_to_sea_or_sink": n_sea_all,
        },
        "subbasin": {
            "root_uid": SUBBASIN_ROOT,
            "name": SUBBASIN_NAME,
            "computing_units": int(len(sub_un)),
            "nodes_total": int(len(sub_nd)),
            "reservoirs": sub_res_n,
            "zone_outlets": sub_sec_n,
            "area_km2": round(sub_area_km2, 1),
            "spill_edges_internal": int(len(sub_dag_in)),
            "spill_edges_outgoing": int(len(sub_dag_out)),
        },
        "share_matrix": {
            "rows_units": int(m.shape[0]),
            "cols_nodes": int(m.shape[1]),
            "nonzero_entries": int(np.count_nonzero(mat_vals > 0.0)),
            "min_row_share": round(float(row_sums.min()), 4),
            "mean_row_share": round(float(row_sums.mean()), 4),
        },
    }
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    del un, un_a, sub_un, sub_un_b, ctx_un, rv_a, rv_b_proj, rv_b_in, nd, nd_a, sub_nd, sub_nd_b, dag, br, m
    gc.collect()
    return fig, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F2_yangtze_example")
    ap.add_argument("--pdf-name", type=str, default="Figure2")
    args = ap.parse_args()

    fig, _ = build_figure()
    save_fig(
        fig,
        stem=args.stem,
        pdf_name=args.pdf_name,
        out_dir=args.out_dir,
        pdf_dir=args.pdf_dir,
        prev_dir=args.prev_dir,
    )
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
