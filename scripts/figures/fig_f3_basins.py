# -*- coding: utf-8 -*-
"""F3: The 28 study basins on a 150°E Pacific-centered world map.

Design highlights:
  1. Warm-ivory Scheme A geographic aesthetic (#F3EFE7 land + #F3F8FB subtle ice-blue sea [default]
     or #FFFFFF pure-white sea [Variant B]) matching Figure 2 / Figures S7–S34.
  2. High-contrast zero-hatch Lock 4 colors:
       - Core basins:      #1B4965 deep ocean blue    (circle 'o')
       - Extension basins: #52ABA2 luminous aqua-teal (triangle '^', NO fragmenting //// hatching!)
       - Yangtze:          #D96B27 warm burnt amber   (diamond 'D', echoes Figure 2 amber nodes)
  3. Decoupled Panel (c) Lock 3 focal color:
       - Irrigated delta:  #A62639 exclusive deep crimson (ZERO collision with Yangtze #D96B27!)
       - Other 6 types:    #8B9BA8 airy slate-blue
  4. Unified bottom shared legend (`SwatchAndMarkerHandler`):
       - Removes old patch-only legend inside Panel (a);
       - Places a single centered bottom legend pairing map fill swatch + matching point shape
         (`[■ ●] Core basins`, `[■ ▲] Extension basins`, `[■ ◆] Yangtze`) so Panel (b) shapes
         are immediately self-explanatory and 1:1 aligned with Figure 7.
"""
from __future__ import annotations

import argparse
import gc
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v5_eval import (
    C_CONNECTOR,
    C_DELTA_FOCUS,
    C_DELTA_TXT,
    C_EXT_TXT,
    C_LANDFORM_OTHER,
    C_MUTED_TXT,
    C_REF,
    C_THIS_TXT,
    C_TXT,
    EN,
    FS_MIN,
    GCOL,
    GKEY,
    GMARKER,
    GROUPS,
    NEUTRAL,
    OUT,
    PDF_OUT,
    PREV,
    RES_CORE12,
    RES_EXT15,
    RES_PUBLIC,
    STD_MAP_ROOT,
    STYLE_MODE,
    W2,
    SwatchAndMarkerHandler,
    apply_grid,
    fmt_deg,
    plabel,
    rd,
    save_fig,
    text_halo,
)

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import transform as shp_transform

# Strict single-figure 1:1 COLOR_SEMANTICS lock (ZERO duplicate hex codes across a/b/c!)
F3_COLORS: dict[str, str] = {
    "core": GCOL["core"],
    "ext": GCOL["ext"],
    "yz": GCOL["yz"],
    "irrigated_delta": C_DELTA_FOCUS,
    "landform_other": C_LANDFORM_OTHER,
}
assert len(F3_COLORS) == len(set(F3_COLORS.values())), f"Color collision in F3: {F3_COLORS}"

ORDER = [
    "Krishna", "Indus", "Columbia", "São Francisco", "Murray–Darling",
    "Mississippi", "Limpopo", "Po", "Mekong", "Chao Phraya",
    "Colorado", "Rhine", "Yenisei", "Danube", "Great Salt Lake",
    "Orange", "Paraná", "Godavari", "Rio Grande", "Rhône",
    "Sacramento–San Joaquin", "Zambezi", "Ob", "Syr Darya", "Amu Darya",
    "Awash", "Kaveri", "Yangtze",
]

SHORT_TICK_NAME = {
    "Sacramento–San Joaquin": "Sac.–San Joaquin",
}


def _shift_wgs84_to_150e(geom):
    def _fn(x, y, z=None):
        arr_x = np.asarray(x, dtype=float)
        shifted = ((arr_x - 150.0 + 180.0) % 360.0) - 180.0
        return (shifted, y) if z is None else (shifted, y, z)

    return shp_transform(_fn, geom)


def _strip_sliver_holes(geom, min_area_deg2: float = 0.01):
    """Remove sub-pixel floating-point merge sliver holes (<0.01 deg^2) for display hygiene."""
    def _clean_poly(p: Polygon) -> Polygon:
        kept = [r for r in p.interiors if Polygon(r).area >= min_area_deg2]
        return Polygon(p.exterior, kept)

    if isinstance(geom, Polygon):
        return _clean_poly(geom)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([_clean_poly(p) for p in geom.geoms])
    return geom


def build_figure(sea_mode: str = "ice") -> plt.Figure:
    assert sea_mode in ("ice", "white"), f"Unknown sea_mode: {sea_mode}"

    bt = rd(RES_EXT15 / "basins_28_summary.csv")
    bt["en"] = bt["basin"].map(EN)
    bt["g"] = bt["group"].map(GKEY)
    assert len(bt) == 28 and set(bt["en"]) == set(ORDER)
    assert int(bt["all_gates_passed"].astype(bool).sum()) == 28
    assert int((bt["g"] == "core").sum()) == 12
    assert int((bt["g"] == "ext").sum()) == 15
    assert int((bt["g"] == "yz").sum()) == 1
    bt["no"] = bt["en"].map({n: i + 1 for i, n in enumerate(ORDER)})

    p_land = STD_MAP_ROOT / "land.shp"
    p_border = STD_MAP_ROOT / "national_borders.shp"
    p_disp_line = STD_MAP_ROOT / "disputed_lines.shp"
    p_disp_fill = STD_MAP_ROOT / "disputed_areas.shp"
    p_chiwei = STD_MAP_ROOT / "chiwei_island.shp"
    for p_req in (p_land, p_border, p_disp_line, p_disp_fill, p_chiwei):
        assert p_req.exists(), f"Missing base world map layer: {p_req}"

    land = gpd.read_file(p_land)
    borders = gpd.read_file(p_border)
    disp_line = gpd.read_file(p_disp_line)
    disp_fill = gpd.read_file(p_disp_fill)
    disp_fill["geometry"] = disp_fill.geometry.apply(_shift_wgs84_to_150e)
    chiwei = gpd.read_file(p_chiwei)
    chiwei["geometry"] = chiwei.geometry.apply(_shift_wgs84_to_150e)

    # Standard China map integrity assertions (SCS ten-dash + Chiwei + disputed area)
    scs_segs = borders.cx[-45.0:-25.0, 0.0:25.0]
    assert len(scs_segs) >= 10, f"Expected >=10 SCS segments, got {len(scs_segs)}"
    cw_b = chiwei.total_bounds
    assert -27.5 <= cw_b[0] <= -24.5 and 25.0 <= cw_b[1] <= 26.5
    df_b = disp_fill.total_bounds
    assert -78.0 <= df_b[0] <= -70.0 and 31.5 <= df_b[1] <= 37.5

    core = gpd.read_file(RES_PUBLIC / "core_12_basin_boundaries.gpkg")
    ext = gpd.read_file(RES_EXT15 / "work" / "extension_15_basin_boundaries.gpkg", layer="basins")
    yz = gpd.read_file(RES_CORE12 / "work" / "28_Yangtze" / "boundary_lev06.gpkg")

    idcol = next(c for c in core.columns if "basin_id" in c.lower() or c.upper() == "MAIN_BAS")
    core = core.assign(basin_id=core[idcol].astype("int64"))[["basin_id", "geometry"]]
    ext = ext.assign(basin_id=ext["basin_id"].astype("int64"))[["basin_id", "geometry"]]
    yz_u = yz.to_crs(4326).geometry.simplify(0.03).union_all()
    yz = gpd.GeoDataFrame({"basin_id": [4060009880]}, geometry=[yz_u], crs=4326)

    g = pd.concat([core.to_crs(4326), ext.to_crs(4326), yz], ignore_index=True).merge(
        bt[["basin_id", "en", "g", "no", "outlet_area_ratio"]], on="basin_id"
    )
    del core, ext, yz
    gc.collect()

    g = gpd.GeoDataFrame(g, crs=4326)
    g["geometry"] = (
        g.geometry.apply(_strip_sliver_holes).simplify(0.06).apply(_shift_wgs84_to_150e)
    )
    assert len(g) == 28
    for r in g.itertuples():
        gm = r.geometry
        rem_holes = (
            len(gm.interiors)
            if isinstance(gm, Polygon)
            else sum(len(p.interiors) for p in gm.geoms) if isinstance(gm, MultiPolygon) else 0
        )
        assert rem_holes == 0, f"Unexpected residual sliver hole(s) in {r.en}: {rem_holes}"
        b0, b1, b2, b3 = gm.bounds
        assert (b2 - b0) < 90.0 and -180.0 <= b0 and b2 <= 180.0 and -60.0 <= b1 and b3 <= 84.0

    gg = bt.sort_values("outlet_area_ratio").reset_index(drop=True)
    ratios = gg["outlet_area_ratio"].to_numpy(dtype=float)
    n_total = len(gg)
    within_mask = np.abs(ratios - 1.0) <= 0.02
    n_within = int(within_mask.sum())
    outliers = gg.loc[~within_mask]
    assert n_total == 28 and n_within == 26 and len(outliers) == 2

    cnt_spec = [
        ("Mountain", "mountain_flag"),
        ("Arid", "arid_flag"),
        ("Cold", "cold_flag"),
        ("Endorheic", "endorheic_flag"),
        ("Delta", "delta_flag"),
        ("Plain canal", "is_plain_canal"),
        ("Irrigated delta", "irrigated_delta_flag"),
    ]
    landform_vals = [int(bt[col].astype(bool).sum()) for _, col in cnt_spec]
    assert len(landform_vals) == 7 and all(0 < v <= n_total for v in landform_vals)

    # Balanced canvas: top map + bottom (b)/(c) + crisp single-row shared bottom legend (~9-11 pt gap)
    fig = plt.figure(figsize=(W2, 6.46))
    gs_top = fig.add_gridspec(1, 1, left=0.042, right=0.990, top=0.962, bottom=0.474)
    gs_bot = fig.add_gridspec(
        1, 2, left=0.072, right=0.990, top=0.415, bottom=0.172, width_ratios=[2.58, 1.0], wspace=0.25
    )

    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_bot[0, 0])
    c = fig.add_subplot(gs_bot[0, 1])

    # =========================================================================
    # Panel (a): Warm-ivory Scheme A 150°E standard world map (zero hatching!)
    # =========================================================================
    sea_bg = str(NEUTRAL["sea_ice"]) if sea_mode == "ice" else str(NEUTRAL["sea_white"])
    grid_col = str(NEUTRAL["map_grid_ice"]) if sea_mode == "ice" else str(NEUTRAL["map_grid_white"])
    land_col = str(NEUTRAL["land_warm"]) if sea_mode == "ice" else "#F1EDE4"
    a.set_facecolor(sea_bg)

    x_lim = (-180.0, 180.0)
    y_lim = (-86.0, 84.5)
    xt_pos = [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0]
    xt_lon = [0.0, 60.0, 120.0, 180.0, -120.0, -60.0]
    yt_lat = [-60.0, -30.0, 0.0, 30.0, 60.0]
    for xv in xt_pos:
        a.axvline(xv, color=grid_col, lw=0.45, zorder=0.5)
    for yv in yt_lat:
        a.axhline(yv, color=grid_col, lw=0.45, zorder=0.5)

    land.plot(
        ax=a, facecolor=land_col, edgecolor=str(NEUTRAL["land_edge"]), linewidth=0.30, zorder=1.0
    )
    disp_fill.plot(ax=a, facecolor=str(NEUTRAL["disp_fill_warm"]), edgecolor="none", zorder=1.2)
    borders.plot(ax=a, color=str(NEUTRAL["border_warm"]), linewidth=0.34, zorder=1.6)
    disp_line.plot(
        ax=a, color=str(NEUTRAL["disp_line_warm"]), linewidth=0.38, linestyle=(0, (2.2, 1.4)), zorder=1.7
    )
    chiwei.plot(ax=a, facecolor="#DDD8CE", edgecolor="#9A958C", linewidth=0.45, zorder=1.9)
    a.scatter(
        [0.5 * (cw_b[0] + cw_b[2])],
        [0.5 * (cw_b[1] + cw_b[3])],
        s=1.0,
        facecolor="#9A958C",
        edgecolor="none",
        zorder=2.0,
    )

    # Clean solid fills for all 3 groups (NO fragmenting white hatching!)
    for k, _, col in GROUPS:
        sub = g[g["g"] == k]
        sub.plot(
            ax=a,
            facecolor=col,
            alpha=0.95,
            edgecolor="white",
            linewidth=0.38 if k != "yz" else 0.45,
            zorder=2.5 if k != "yz" else 3.2,
        )

    # Refined callout coordinates for dense European, Asian, African, and North American basins
    OFF = {
        12: (-148.5, 62.5),
        20: (-159.0, 48.0),
        8: (-148.5, 35.0),
        14: (-122.5, 60.0),
        26: (-100.5, 4.0),
        7: (-108.0, -29.5),
        25: (-96.5, 36.5),
        24: (-72.0, 47.5),
        18: (-60.5, 19.5),
        1: (-64.0, 7.2),
        27: (-80.5, 6.2),
        9: (-39.0, 17.5),
        10: (-51.5, 5.8),
        3: (81.5, 55.5),
        15: (76.0, 44.5),
        21: (73.5, 34.0),
        11: (81.0, 24.5),
        19: (91.5, 17.5),
    }
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for r in g.itertuples():
        pt = r.geometry.representative_point()
        if r.no in OFF:
            tx, ty = OFF[r.no]
            a.annotate(
                str(r.no),
                xy=(pt.x, pt.y),
                xytext=(tx, ty),
                fontsize=FS_MIN,
                ha="center",
                va="center",
                fontweight="bold",
                color=C_TXT,
                path_effects=halo,
                arrowprops=dict(
                    arrowstyle="-", lw=0.55, color="#525D68", shrinkA=2.5, shrinkB=0.0
                ),
                zorder=6.0,
            )
            a.scatter(
                [pt.x],
                [pt.y],
                s=6.8,
                facecolor=C_TXT,
                edgecolor="white",
                linewidths=0.40,
                zorder=6.5,
            )
        else:
            a.text(
                pt.x,
                pt.y,
                str(r.no),
                fontsize=FS_MIN,
                ha="center",
                va="center",
                color=C_TXT,
                fontweight="bold",
                path_effects=halo,
                zorder=6.0,
            )

    a.set_xlim(*x_lim)
    a.set_ylim(*y_lim)
    a.set_aspect("equal", adjustable="box")

    x_lbls = ["180°" if abs(L) == 180.0 else fmt_deg(L, "E", "W") for L in xt_lon]
    y_lbls = [fmt_deg(L, "N", "S") for L in yt_lat]
    assert "0°" in x_lbls and "0°" in y_lbls
    a.set_xticks(xt_pos)
    a.set_xticklabels(x_lbls, fontsize=FS_MIN)
    a.set_yticks(yt_lat)
    a.set_yticklabels(y_lbls, fontsize=FS_MIN, rotation=90, va="center")
    a.tick_params(axis="x", length=2.2, width=0.55, pad=1.5)
    a.tick_params(axis="y", length=2.2, width=0.55, pad=1.5, labelrotation=90)
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_color(str(NEUTRAL["map_frame"]))
        sp.set_linewidth(0.60)

    # Legal standard map approval number (bottom right) — NO old patch-only legend in Panel (a)!
    a.text(
        0.992,
        0.022,
        "GS(2025)0904",
        transform=a.transAxes,
        ha="right",
        va="bottom",
        fontsize=FS_MIN,
        color="#4A5560",
        bbox=text_halo(facecolor=sea_bg, alpha=0.86, pad=0.35),
        zorder=7.0,
    )

    fig.canvas.draw()
    bbox_px = a.get_window_extent()
    exp_ar = (x_lim[1] - x_lim[0]) / (y_lim[1] - y_lim[0])
    rel_err = abs((bbox_px.width / bbox_px.height) - exp_ar) / exp_ar
    assert rel_err <= 0.001, f"Panel (a) aspect distortion {rel_err:.5f} > 0.001"
    plabel(a, "a", x=-0.028, y=1.020, ha="left")

    # =========================================================================
    # Panel (b): Outlet area ratio lollipop chart (linked to bottom shared legend)
    # =========================================================================
    x_b = np.arange(n_total, dtype=float)
    apply_grid(b, axis="y", zorder=0.0)
    band_col = "#EBF4F6"
    b.axhspan(0.98, 1.02, facecolor=band_col, edgecolor="none", zorder=0.4)
    b.axhline(0.98, color="#D4E3E7", lw=0.45, zorder=0.6)
    b.axhline(1.02, color="#D4E3E7", lw=0.45, zorder=0.6)
    b.axhline(1.0, color=C_REF, ls="--", lw=0.85, zorder=1.5)

    for xx, val, grp in zip(x_b, ratios, gg["g"]):
        is_out = abs(val - 1.0) > 0.02
        b.plot(
            [xx, xx],
            [1.0, val],
            color=GCOL[grp] if is_out else C_CONNECTOR,
            lw=1.25 if is_out else 0.85,
            alpha=0.90,
            zorder=2.0,
        )

    marker_sizes = {"core": 30, "ext": 33, "yz": 34}
    for k_ in ("core", "ext", "yz"):
        sel = (gg["g"] == k_).to_numpy()
        b.scatter(
            x_b[sel],
            ratios[sel],
            facecolor=GCOL[k_],
            edgecolor="white",
            linewidths=0.62,
            marker=GMARKER[k_],
            s=marker_sizes[k_],
            zorder=4.0 if k_ != "yz" else 4.5,
            clip_on=False,
        )

    for idx_out, r in outliers.iterrows():
        xx, val = float(idx_out), float(r["outlet_area_ratio"])
        b.annotate(
            f"{r['en']} ({val:.3f})",
            xy=(xx, val),
            xytext=(xx + 1.45, val),
            fontsize=FS_MIN,
            color=C_EXT_TXT if r["g"] == "ext" else C_TXT,
            fontweight="bold",
            ha="left",
            va="center",
            bbox=text_halo(alpha=0.92, pad=0.55),
            arrowprops=dict(arrowstyle="-", lw=0.60, color=C_REF, shrinkA=2.0, shrinkB=3.0),
            zorder=5.0,
        )

    b.text(
        0.15,
        1.0245,
        f"{n_within}/{n_total} within ±2%",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        ha="left",
        va="bottom",
        bbox=text_halo(alpha=0.88, pad=0.45),
        zorder=5.0,
    )
    b.text(
        n_total - 0.35,
        0.9818,
        "±2% band",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        ha="right",
        va="bottom",
        bbox=text_halo(facecolor=band_col, alpha=0.90, pad=0.35),
        zorder=3.0,
    )

    tick_strs = [f"{n} {SHORT_TICK_NAME.get(e, e)}" for n, e in zip(gg["no"], gg["en"])]
    assert "21 Sac.–San Joaquin" in tick_strs
    b.set_xticks(x_b)
    b.set_xticklabels(tick_strs, rotation=52, ha="right", rotation_mode="anchor", fontsize=FS_MIN)
    b.set_xlim(-0.75, n_total - 0.25)
    b.set_ylim(0.924, 1.036)
    b.set_yticks([0.94, 0.96, 0.98, 1.00, 1.02])
    b.tick_params(axis="y", labelsize=FS_MIN)
    b.tick_params(axis="x", labelsize=FS_MIN, pad=1.5)
    b.set_ylabel("Outlet area ratio", fontsize=7.5, labelpad=3.5)
    plabel(b, "b", x=-0.02, y=1.045, ha="right")

    # =========================================================================
    # Panel (c): Landscape types (exclusive deep crimson #A62639 for Irrigated delta)
    # =========================================================================
    yy = np.arange(len(cnt_spec))[::-1]
    bar_colors = [
        F3_COLORS["irrigated_delta"] if nm == "Irrigated delta" else F3_COLORS["landform_other"]
        for nm, _ in cnt_spec
    ]
    apply_grid(c, axis="x", zorder=0.0)
    c.barh(yy, landform_vals, color=bar_colors, height=0.62, edgecolor="none", zorder=3.0)
    for y_, (nm, _), v in zip(yy, cnt_spec, landform_vals):
        is_focus = nm == "Irrigated delta"
        c.text(
            v + 0.45,
            y_,
            str(v),
            va="center",
            ha="left",
            fontsize=FS_MIN,
            fontweight="bold" if is_focus else "normal",
            color=C_DELTA_TXT if is_focus else C_TXT,
            bbox=text_halo(alpha=0.92, pad=0.35),
            zorder=4.0,
        )

    c.set_yticks(yy)
    c.set_yticklabels([nm for nm, _ in cnt_spec], fontsize=FS_MIN)
    for tick_lbl, (nm, _) in zip(c.get_yticklabels(), cnt_spec):
        if nm == "Irrigated delta":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_DELTA_TXT)

    c.set_xlim(0.0, 23.0)
    c.set_xticks([0, 5, 10, 15, 20])
    c.set_ylim(-0.62, len(cnt_spec) - 0.38)
    c.tick_params(axis="both", labelsize=FS_MIN)
    c.set_xlabel("Number of basins", fontsize=7.5, labelpad=4.0)
    plabel(c, "c", x=-0.03, y=1.045, ha="right")

    # =========================================================================
    # Unified bottom shared legend pairing Panel (a) map swatch + Panel (b) marker
    # =========================================================================
    leg_handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=GMARKER[k_],
            markerfacecolor=col,
            markeredgecolor="white",
            label=nm,
        )
        for k_, nm, col in GROUPS
    ]
    handler_map = {h: SwatchAndMarkerHandler() for h in leg_handles}
    fig.legend(
        handles=leg_handles,
        handler_map=handler_map,
        loc="lower center",
        bbox_to_anchor=(0.515, 0.015),
        ncol=3,
        frameon=False,
        fontsize=FS_MIN,
        handlelength=2.45,
        handleheight=0.82,
        handletextpad=0.55,
        columnspacing=2.1,
        borderpad=0.0,
    )

    print(
        f"[F3 {STYLE_MODE} sea={sea_mode}] basins={n_total}, within2={n_within}/{n_total}, "
        "zero_hatch=OK, unified_swatch_marker_legend=OK, zero_color_collision=OK"
    )
    del g, land, borders, disp_line, disp_fill, chiwei
    gc.collect()
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sea-mode", choices=("ice", "white", "both"), default="both")
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    args = ap.parse_args()

    modes = ("ice", "white") if args.sea_mode == "both" else (args.sea_mode,)
    for m in modes:
        fig = build_figure(sea_mode=m)
        stem = "F3_28basins" if m == "ice" else "F3_28basins_white_sea"
        pdf_name = "Figure3" if m == "ice" else "Figure3_white_sea"
        save_fig(
            fig,
            stem=stem,
            pdf_name=pdf_name,
            out_dir=args.out_dir,
            pdf_dir=args.pdf_dir,
            prev_dir=args.prev_dir,
            bbox_inches=None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
