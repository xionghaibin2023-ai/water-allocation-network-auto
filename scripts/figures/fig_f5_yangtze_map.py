# -*- coding: utf-8 -*-
"""F5: Spatial distribution of the 75 disagreeing Yangtze spill edges (Round-5 Scheme A).

Upgrades over v3:
  - Full-coverage public 240 m DEM (`yangtze_gedtm_c20o3_full/dem_filled.tif`) generating a soft
    Scheme A warm-ivory multi-directional hillshade (#ECEAE4 -> #FAF9F6 -> #FFFFFF) that covers
    the entire IWHR Yangtze basin including Taihu-Shanghai with zero eastern clipping and zero
    boundary-wall artifact.
  - Same-family Strahler-graded translucent cobalt HydroRIVERS (#5C9BC6 -> #216194, >=5,000 km2).
  - Offset-curvature smooth quadratic Bezier arcs:
      * Global route: solid curved arrow (arc3, rad=+0.16)
          - Snapping error (51): warm terracotta-orange (#C85A17) + circle marker (white rim)
          - Structural residual (24): deep indigo (#1F3A52) + square marker (white rim)
      * IWHR national route: dashed opposite-curved arrow (arc3, rad=-0.16) in muted slate (#6E7A85)
  - Refined legend removing '(solid)'/'(dashed)' parentheses and unifying terminology with F4b:
      Snapping error, Structural residual, Global route, IWHR national route,
      Global sea-reaching node, HydroRIVERS (>=5,000 km2).

Read-only upstream sources only; memory-safe del + gc.collect().
"""
from __future__ import annotations

import os

import argparse
import gc
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v4 import (
    C_BASIN_EDGE,
    C_FRAME,
    C_MUTED_TXT,
    C_NAT_ROUTE,
    C_RIV,
    C_SNAP,
    C_STRUCT,
    C_TXT,
    ENTITY_LOCKS,
    F5_FULL_DEM,
    FS_MIN,
    NEUTRAL,
    OUT,
    PDF_OUT,
    PREV,
    RES_YANGTZE,
    STYLE_MODE,
    W2,
    build_scheme_a_hillshade,
    lonlat_ticks,
    np,
    pd,
    plabel,
    plt,
    rd,
    save_fig,
    strahler_river_colors,
    text_halo,
)
import geopandas as gpd
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


class _CurvedArrowLegendHandler(HandlerBase):
    """Draw a crisp miniature curved Bezier vector arrow in legend entries."""

    def __init__(self, rad: float = -0.22):
        super().__init__()
        self._rad = rad

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        ymid = ydescent + 0.5 * height
        arrow = FancyArrowPatch(
            (xdescent + 0.5, ymid),
            (xdescent + width - 0.5, ymid),
            connectionstyle=f"arc3,rad={self._rad:.2f}",
            arrowstyle="-|>",
            mutation_scale=6.4,
            lw=orig_handle.get_linewidth(),
            ls=orig_handle.get_linestyle(),
            color=orig_handle.get_color(),
            transform=trans,
        )
        return [arrow]


# ---------------------------------------------------------------------------
# Figure-level 1:1 COLOR_SEMANTICS lock (strictly identical to F4b Lock 2)
# ---------------------------------------------------------------------------
F5_COLORS = {
    "snap": C_SNAP,             # #C85A17 warm terracotta-orange
    "struct": C_STRUCT,         # #1F3A52 deep indigo
    "nat_route": C_NAT_ROUTE,   # #6E7A85 muted slate dashed arc
    "basin_edge": C_BASIN_EDGE, # #5E6B78 crisp slate basin outline
    "river": C_RIV,             # #3E7EAD cobalt river legend swatch
    "bg_node": "#B8C1CA",
}
assert F5_COLORS["snap"] == ENTITY_LOCKS["yangtze_decomp"]["snap"]
assert F5_COLORS["struct"] == ENTITY_LOCKS["yangtze_decomp"]["struct"]
assert F5_COLORS["river"] == ENTITY_LOCKS["hydrology_map"]["river"]
assert F5_FULL_DEM.exists(), f"Missing full-coverage F5 DEM: {F5_FULL_DEM}"

IWHR_DIR = pathlib.Path(os.environ.get("WAN_RESTRICTED_IWHR_DIR", "./data/restricted_iwhr"))
NODES_GPKG = IWHR_DIR / "reference_nodes_420.gpkg"
BASIN_SHP = pathlib.Path(
    os.environ.get("WAN_YANGTZE_BOUNDARY_SHP", str(IWHR_DIR / "yangtze_boundary.shp"))
)


def build_figure() -> plt.Figure:
    nodes = gpd.read_file(NODES_GPKG).set_index("NODE_UID")
    alb = nodes.crs
    basin = gpd.read_file(BASIN_SHP).to_crs(alb)
    basin_poly = basin.geometry.buffer(0).union_all()
    riv = gpd.read_file(RES_YANGTZE / "work" / "hyriv_yangtze.gpkg", where="UPLAND_SKM >= 5000")
    riv = riv[riv.IN_BASIN == 1].to_crs(alb)

    cm = rd(RES_YANGTZE / "edge_comparison_adopted.csv")
    cm = cm[cm["edge_category"] == "regular"].copy()
    mn = rd(RES_YANGTZE / "work" / "compare_NAT_MINERR.csv").set_index("spill_channel_code")
    cm["diag"] = cm["spill_channel_code"].map(mn["agree"])

    mis = cm[cm["agree"] == 0].copy()
    mis["cls"] = np.where(mis["diag"] == 1, "snap", "struct")
    mis["zone"] = mis["up_zone_l3"].astype(str).str[:3]
    mis["sea"] = ~mis["global_down_uid"].isin(nodes.index)

    n_tot = len(mis)
    n_snap = int((mis["cls"] == "snap").sum())
    n_str = int((mis["cls"] == "struct").sum())
    n_sea = int(mis["sea"].sum())
    n_f11_str = int(((mis["zone"] == "F11") & (mis["cls"] == "struct")).sum())
    n_f12_str = int(((mis["zone"] == "F12") & (mis["cls"] == "struct")).sum())
    assert n_tot == 75 and n_snap == 51 and n_str == 24 and n_snap + n_str == n_tot
    assert n_f11_str == 5 and n_f12_str == 11 and n_sea > 0

    # Zoom extent in Albers equal-area (lower basin including Taihu-Shanghai)
    zoom = gpd.GeoSeries.from_xy([115.0, 122.6], [29.0, 33.6], crs=4326).to_crs(alb)
    zx0, zx1 = float(zoom.x.min()), float(zoom.x.max())
    zy0, zy1 = float(zoom.y.min()), float(zoom.y.max())

    bb = basin.total_bounds
    bw, bh = float(bb[2] - bb[0]), float(bb[3] - bb[1])
    ax0 = float(bb[0]) - 0.040 * bw
    ax1 = max(float(bb[2]), zx1) + 0.042 * bw
    ay0 = float(bb[1]) - 0.065 * bh
    ay1 = float(bb[3]) + 0.065 * bh

    # Build Scheme A warm-ivory hillshade from full-coverage DEM (zero eastern Taihu clipping!)
    hs_a, ext_a = build_scheme_a_hillshade(
        F5_FULL_DEM, basin_poly, alb, target_px_w=1100, erode_px=2, sigma=1.0
    )
    hs_b, ext_b = build_scheme_a_hillshade(
        F5_FULL_DEM,
        basin_poly,
        alb,
        target_px_w=900,
        clip_bounds=(zx0, zy0, zx1, zy1),
        erode_px=2,
        sigma=0.9,
    )

    ra = (ax1 - ax0) / (ay1 - ay0)
    rb = (zx1 - zx0) / (zy1 - zy0)

    left, right, wspace = 0.056, 0.990, 0.165
    avail_w_in = (right - left) * W2
    panels_w_in = avail_w_in * 2.0 / (2.0 + wspace)
    panel_h_in = panels_w_in / (ra + rb)
    top_pad_in = 0.27
    bot_pad_in = 0.68
    fig_h = panel_h_in + top_pad_in + bot_pad_in
    bottom = bot_pad_in / fig_h
    top = (bot_pad_in + panel_h_in) / fig_h

    fig = plt.figure(figsize=(W2, fig_h))
    gs = fig.add_gridspec(
        1, 2, left=left, right=right, top=top, bottom=bottom, width_ratios=[ra, rb], wspace=wspace
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Strahler-graded cobalt rivers (fall back to log10 upland area if ORD_STRA absent)
    if "ORD_STRA" in riv.columns:
        ord_r = riv["ORD_STRA"].to_numpy(dtype=float)
        min_ord_r = int(np.nanmin(ord_r))
        riv_cols = strahler_river_colors(ord_r, min_ord_r)
        riv_scale = np.clip((ord_r - min_ord_r) / max(3.0, float(np.nanmax(ord_r) - min_ord_r)), 0.0, 1.0)
    else:
        log_u = np.log10(np.clip(riv["UPLAND_SKM"].to_numpy(dtype=float), 5000.0, 2e6))
        ord_r = np.round(5.0 + 3.0 * (log_u - log_u.min()) / max(0.1, log_u.max() - log_u.min()))
        riv_cols = strahler_river_colors(ord_r, 5)
        riv_scale = (log_u - log_u.min()) / max(0.1, log_u.max() - log_u.min())

    mis_ordered = pd.concat(
        [mis[mis["cls"] == "snap"], mis[mis["cls"] == "struct"]], ignore_index=True
    )

    for is_zoom, ax, hs_img, hs_ext in (
        (False, ax_a, hs_a, ext_a),
        (True, ax_b, hs_b, ext_b),
    ):
        # L3 Scheme A warm-ivory topographic hillshade + crisp slate outline + cobalt rivers
        ax.imshow(hs_img, extent=hs_ext, origin="upper", interpolation="bilinear", zorder=0.8)
        basin.boundary.plot(
            ax=ax,
            color=F5_COLORS["basin_edge"],
            linewidth=0.82 if is_zoom else 0.68,
            zorder=1.3,
        )
        riv_lws = (0.50 + 0.55 * riv_scale) if is_zoom else (0.34 + 0.36 * riv_scale)
        riv.plot(ax=ax, color=riv_cols, linewidth=riv_lws, alpha=0.82, zorder=1.6)
        ax.scatter(
            nodes.geometry.x,
            nodes.geometry.y,
            s=5.6 if is_zoom else 2.1,
            color=F5_COLORS["bg_node"],
            edgecolor="none",
            alpha=0.70,
            zorder=2.0,
        )

        # L2/L1 foreground: offset-curvature smooth Bezier arcs (national rad=-0.16 vs global rad=+0.16)
        nat_lw = 0.80 if is_zoom else 0.58
        nat_ms = 6.6 if is_zoom else 5.0
        glb_lw = 1.38 if is_zoom else 1.05
        glb_ms = 8.0 if is_zoom else 6.2
        pt_s = 28 if is_zoom else 13.5
        sea_s = 44 if is_zoom else 23

        for e in mis_ordered.itertuples():
            p = nodes.geometry[e.up_node_uid]
            q = nodes.geometry[e.national_down_uid]
            col = F5_COLORS[e.cls]
            z_off = 0.25 if e.cls == "struct" else 0.0

            p_nat = FancyArrowPatch(
                posA=(p.x, p.y),
                posB=(q.x, q.y),
                connectionstyle="arc3,rad=-0.16",
                arrowstyle="-|>",
                color=F5_COLORS["nat_route"],
                linewidth=nat_lw,
                linestyle=(0, (2.6, 1.8)),
                alpha=0.88,
                mutation_scale=nat_ms,
                shrinkA=2.0,
                shrinkB=2.2,
                zorder=3.0 + z_off,
            )
            p_nat.set_clip_path(ax.patch)
            ax.add_patch(p_nat)

            if e.global_down_uid in nodes.index:
                gq = nodes.geometry[e.global_down_uid]
                p_glb = FancyArrowPatch(
                    posA=(p.x, p.y),
                    posB=(gq.x, gq.y),
                    connectionstyle="arc3,rad=0.16",
                    arrowstyle="-|>",
                    color=col,
                    linewidth=glb_lw,
                    alpha=0.94,
                    mutation_scale=glb_ms,
                    shrinkA=2.0,
                    shrinkB=2.2,
                    zorder=4.0 + z_off,
                )
                p_glb.set_clip_path(ax.patch)
                ax.add_patch(p_glb)
                ax.scatter(
                    p.x,
                    p.y,
                    s=pt_s,
                    marker="s" if e.cls == "struct" else "o",
                    color=col,
                    edgecolor="white",
                    linewidths=0.52,
                    zorder=5.0 + z_off,
                )
            else:
                ax.scatter(
                    p.x,
                    p.y,
                    s=sea_s,
                    marker="^",
                    color=col,
                    edgecolor="white",
                    linewidths=0.52,
                    zorder=5.4 + z_off,
                )

        ax.set_aspect("equal")
        if is_zoom:
            ax.set_xlim(zx0, zx1)
            ax.set_ylim(zy0, zy1)
        else:
            ax.set_xlim(ax0, ax1)
            ax.set_ylim(ay0, ay1)
            ax.plot(
                [zx0, zx1, zx1, zx0, zx0],
                [zy0, zy0, zy1, zy1, zy0],
                color=C_FRAME,
                lw=0.90,
                ls=(0, (3.0, 2.0)),
                zorder=6.0,
            )
            ax.text(
                zx0 + 0.045 * (zx1 - zx0),
                zy1 - 0.045 * (zy1 - zy0),
                "(b)",
                ha="left",
                va="top",
                fontsize=FS_MIN,
                fontweight="bold",
                color=C_FRAME,
                bbox=text_halo(alpha=0.88, pad=0.7),
                zorder=6.5,
            )

        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#AEB7C0")
            sp.set_linewidth(float(NEUTRAL["axes_lw"]))

        lonlat_ticks(ax, alb, fs=FS_MIN)

    # Zone callouts in (b)
    zone_specs = [
        ("F11", "Lake-plain zone", (0.04, 0.94), "left", "top"),
        ("F12", "Lower plain zone", (0.72, 0.055), "center", "bottom"),
    ]
    for zc, label_txt, pos_xy, ha, va in zone_specs:
        sub = mis[mis["zone"] == zc]
        assert len(sub) > 0
        pts = [nodes.geometry[u] for u in sub["up_node_uid"]]
        mx = float(np.median([p.x for p in pts]))
        my = float(np.median([p.y for p in pts]))
        ann = ax_b.annotate(
            label_txt,
            xy=(mx, my),
            xycoords="data",
            xytext=pos_xy,
            textcoords="axes fraction",
            fontsize=FS_MIN,
            style="italic",
            color=C_TXT,
            ha=ha,
            va=va,
            bbox=text_halo(alpha=0.90, pad=1.2),
            arrowprops=dict(arrowstyle="-", lw=0.70, color=C_MUTED_TXT, shrinkA=3.0, shrinkB=4.0),
            zorder=8.0,
        )
        ann.arrow_patch.set_zorder(2.7)

    pos_a = ax_a.get_position()
    plabel(ax_a, "a", x=(0.010 - pos_a.x0) / pos_a.width, y=1.035, ha="left")
    plabel(ax_b, "b", x=-0.130, y=1.035, ha="left")

    # Refined legend: zero '(solid)'/'(dashed)', unified 'Snapping error' / 'Structural residual'
    h_glb = Line2D([0], [0], color=C_TXT, lw=1.25, ls="-", label="Global route")
    h_nat = Line2D([0], [0], color=F5_COLORS["nat_route"], lw=0.90, ls=(0, (2.6, 1.8)), label="IWHR national route")
    handles = [
        Line2D(
            [0], [0], color=F5_COLORS["snap"], lw=1.35, marker="o", ms=4.5,
            mec="white", mew=0.50, label="Snapping error",
        ),
        Line2D(
            [0], [0], color=F5_COLORS["struct"], lw=1.35, marker="s", ms=4.3,
            mec="white", mew=0.50, label="Structural residual",
        ),
        h_glb,
        h_nat,
        Line2D(
            [0], [0], color=C_MUTED_TXT, lw=0, marker="^", ms=5.3,
            mec="white", mew=0.45, label="Global sea-reaching node",
        ),
        Line2D(
            [0], [0], color=F5_COLORS["river"], lw=1.25, alpha=0.88,
            label="HydroRIVERS (≥5,000 km²)",
        ),
    ]
    for _h in handles:
        assert "(solid)" not in _h.get_label() and "(dashed)" not in _h.get_label()

    fig.legend(
        handles=handles,
        handler_map={
            h_glb: _CurvedArrowLegendHandler(rad=-0.14),
            h_nat: _CurvedArrowLegendHandler(rad=0.14),
        },
        loc="lower center",
        bbox_to_anchor=(0.515, 0.012),
        ncol=3,
        fontsize=FS_MIN,
        columnspacing=2.2,
        handlelength=2.0,
        handletextpad=0.55,
        labelspacing=0.38,
        borderpad=0.0,
    )

    print(
        f"[F5 {STYLE_MODE}] total={n_tot}, snap={n_snap}, struct={n_str}, "
        f"sea={n_sea}, F11_struct={n_f11_str}, F12_struct={n_f12_str}, full_DEM=OK"
    )

    del nodes, basin, basin_poly, riv, cm, mn, mis, mis_ordered, zoom
    gc.collect()
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F5_yangtze_map")
    ap.add_argument("--pdf-name", type=str, default="Figure5")
    args = ap.parse_args()

    fig = build_figure()
    save_fig(
        fig,
        stem=args.stem,
        pdf_name=args.pdf_name or args.stem,
        out_dir=args.out_dir,
        pdf_dir=args.pdf_dir,
        prev_dir=args.prev_dir,
    )
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
