"""Stage 03: Per-basin network construction, multi-scenario evaluation, and topological gate auditing.

Hydrographic conditioning bases:
  - HR   : Main Data Layer base using HydroRIVERS v1.0 (CC BY 4.0 derived release).
  - GRIT : Supplementary Layer A base adding GRIT bifurcating reaches (CC BY-NC 4.0).
  - OSM  : Supplementary Layer B base adding OpenStreetMap canal vectors (ODbL 1.0).

Node / unit scenarios run on the HR base:
  - main   : GDW reservoirs (CAP_MCM >= 10 million m^3) + derived zone outlets; Main Data Layer units.
  - sta    : main + non-hold-out QC gauges (internal gauge-node evaluation).
  - cap1   : GDW reservoirs (CAP_MCM >= 1 million m^3) + derived zone outlets (sensitivity).
  - cap100 : GDW reservoirs (CAP_MCM >= 100 million m^3) + derived zone outlets (sensitivity).
  - full   : main nodes + uncollapsed ADM2 units for ShareAlike basins (Supplementary Layer C).

Usage:
  python scripts/pipeline/03_build_and_audit_network.py <basin_slug> [--bases HR,GRIT,OSM] [--skip-scen cap1,cap100]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as rtf
from shapely.geometry import MultiPolygon

import common as C
from rowas_auto import terminal_rule as TR
from rowas_auto.build import build_network, network_on_base
from rowas_auto.config import load_config
from rowas_auto.nodes import NodeSnapper
from rowas_auto.pipeline import lonlat_to_rowcol, write_outputs

CELL_KM2 = 0.24 ** 2
BINS = [(0.05, "<=5%"), (0.10, "5-10%"), (0.20, "10-20%")]


def _land_paths() -> list[str]:
    """HydroBASINS level-1 continent land polygons for coastline sea-mask mode."""
    return [C.hybas_path(r, 1) for r in ("af", "ar", "as", "au", "eu", "gr", "na", "sa", "si")]


def _polygonal(geom):
    """Keep only polygonal components after make_valid()."""
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    ps = [p for p in getattr(geom, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    parts = [q for p in ps for q in getattr(p, "geoms", [p])]
    return MultiPolygon(parts) if parts else geom


def err_bin(e):
    if not np.isfinite(e):
        return "unmatched"
    for t, lab in BINS:
        if abs(e) <= t:
            return lab
    return ">20%"


def load_rivers(b, extra=None, deep=6, secondary_km2=0.0, endo_level=0):
    geom = b.geometry
    bbox = geom.buffer(0.2).bounds
    r = C.read_bbox(
        C.hyriv_path(b.region_hb),
        bbox,
        where=f"ORD_STRA >= {int(b.min_order)} OR NEXT_DOWN = 0",
        columns=["HYRIV_ID", "NEXT_DOWN", "MAIN_RIV", "UPLAND_SKM", "ORD_STRA", "ORD_CLAS", "ENDORHEIC"],
    )
    r = r[r.intersects(geom.buffer(0.1))]
    outs = r[(r.NEXT_DOWN == 0) & r.intersects(geom.buffer(0.05))]
    mouth = outs.loc[outs.UPLAND_SKM.idxmax()]
    main_riv = int(mouth.MAIN_RIV)
    ln = mouth.geometry
    ln = ln.geoms[-1] if ln.geom_type == "MultiLineString" else ln
    mouth_xy = ln.coords[-1]

    lakes = (
        TR.read_lakes(C.HYLAKES_SHP, (mouth_xy[0] - 1, mouth_xy[1] - 1, mouth_xy[0] + 1, mouth_xy[1] + 1))
        if int(mouth.ENDORHEIC) == 1
        else []
    )
    tinfo, term_geoms = TR.basin_terminal(r, geom, lakes, C.laea_for(geom), C.GEDTM_TIF)
    assert tinfo["terminal_hyriv_id"] == int(mouth.HYRIV_ID)
    if secondary_km2 > 0:
        sec, sinfo = TR.secondary_terminals(r, geom, int(mouth.HYRIV_ID), C.HYLAKES_SHP, C.laea_for(geom), secondary_km2)
        term_geoms = (term_geoms or []) + sec
        tinfo["secondary_endorheic_terminals"] = sinfo
    if endo_level:
        excl = TR.secondary_ids(r, geom, int(mouth.HYRIV_ID), secondary_km2) if secondary_km2 > 0 else []
        eg, einfo, _ = TR.hybas_endo_terminals(
            r,
            geom,
            int(mouth.HYRIV_ID),
            C.hybas_path(b.region_hb, int(endo_level)),
            C.HYLAKES_SHP,
            C.laea_for(geom),
            secondary_km2,
            excl,
        )
        term_geoms = (term_geoms or []) + eg
        tinfo["hybas_endo_triggered_terminals"] = einfo
    term_geoms = term_geoms or None

    r = r[r.ORD_STRA >= b.min_order].copy()
    # Grade mapping: mainstem (ORD_CLAS=1 & MAIN_RIV=mouth) -> 1; ORD_STRA>=deep -> 2 (20 m); >=4 -> 4; 3 -> 5 (6 m)
    r["GRADE"] = np.select(
        [(r.ORD_CLAS == 1) & (r.MAIN_RIV == main_riv), r.ORD_STRA >= deep, r.ORD_STRA >= 4],
        [1, 2, 4],
        default=5,
    )
    info = {
        "hydrorivers_segments": int(len(r)),
        "min_strahler_order": int(b.min_order),
        "mainstem_segments": int((r.GRADE == 1).sum()),
        "mouth_hyriv_id": int(mouth.HYRIV_ID),
        "mouth_upland_skm": float(mouth.UPLAND_SKM),
        "mouth_endpoint_lonlat": list(mouth_xy),
        "grade_distribution": r.GRADE.value_counts().sort_index().to_dict(),
        "deep_burn_min_order": int(deep),
        "endorheic_terminal": tinfo,
    }
    r = r[["GRADE", "ORD_STRA", "geometry"]]
    if extra == "GRIT":
        g = gpd.read_file(
            C.GRIT_GPKG,
            layer=f"{b.basin_id}_lines",
            columns=["is_mainstem", "n_bifurcations_upstream", "geometry"],
        )
        g = g[(g.is_mainstem == 0) | (g.n_bifurcations_upstream > 0)]
        g = g[g.intersects(geom.buffer(0.1))]
        info["grit_bifurcation_segments"] = int(len(g))
        r = pd.concat(
            [
                r,
                gpd.GeoDataFrame(
                    {"GRADE": np.full(len(g), 4), "ORD_STRA": np.nan},
                    geometry=g.geometry.values,
                    crs=g.crs,
                ).to_crs(r.crs),
            ],
            ignore_index=True,
        )
    elif extra == "OSM":
        o = gpd.read_file(C.OSM_GPKG, layer=str(b.basin_id), columns=["waterway", "geometry"])
        o = o[o.intersects(geom.buffer(0.1))]
        info["osm_canal_segments"] = int(len(o))
        info["osm_waterway_types"] = o.waterway.value_counts().to_dict()
        r = pd.concat(
            [
                r,
                gpd.GeoDataFrame(
                    {"GRADE": np.full(len(o), 5), "ORD_STRA": np.nan},
                    geometry=o.geometry.values,
                    crs=o.crs,
                ).to_crs(r.crs),
            ],
            ignore_index=True,
        )
    return gpd.GeoDataFrame(r, geometry="geometry", crs="EPSG:4326"), info, term_geoms


def node_sets(b):
    d = C.in_dir(b)
    s = pd.read_csv(d / "stations.csv")
    r = pd.read_csv(d / "reservoirs.csv")
    cols = ["NODE_UID", "NODE_TYPE", "NAME", "LON", "LAT", "AREA_KM2"]
    res = {th: r[r.CAP_MCM >= th][cols] for th in (1, 10, 100)}
    sets = {
        "main": res[10],
        "sta": pd.concat([res[10], s[~s.HOLDOUT][cols]], ignore_index=True),
        "cap1": res[1],
        "cap100": res[100],
    }
    hl = pd.read_csv(d / "hydrolakes.csv") if (d / "hydrolakes.csv").exists() else pd.DataFrame()
    if len(hl):
        pour = hl.dropna(subset=["GDW_UID"]).drop_duplicates("GDW_UID").set_index("GDW_UID")
        m = res[10].copy()
        k = m.NODE_UID.isin(pour.index)
        m.loc[k, "LON"] = m.loc[k, "NODE_UID"].map(pour.LON).values
        m.loc[k, "LAT"] = m.loc[k, "NODE_UID"].map(pour.LAT).values
        sets["hl"] = m
    return sets, s, r, hl


def rowcol(df, base):
    rows, cols = lonlat_to_rowcol(df.LON, df.LAT, base["transform"], base["crs"])
    ok = (rows >= 0) & (rows < base["shape"][0]) & (cols >= 0) & (cols < base["shape"][1])
    return rows, cols, ok


def _nearest_hi_acc(ptr, acc, row0, col0, radius_m=3000.0, min_acc=1000.0, cell=240.0):
    """Select nearest valid D8 cell with accumulation >= min_acc inside radius_m (ties by higher acc)."""
    from rowas_auto.grid import VALID_CODES

    rad = int(radius_m / cell)
    rmin, rmax = max(0, row0 - rad), min(ptr.shape[0], row0 + rad + 1)
    cmin, cmax = max(0, col0 - rad), min(ptr.shape[1], col0 + rad + 1)
    aw = acc[rmin:rmax, cmin:cmax]
    ok = np.isin(ptr[rmin:rmax, cmin:cmax], VALID_CODES) & np.isfinite(aw) & (aw >= min_acc)
    rr, cc = np.nonzero(ok)
    if rr.size == 0:
        return None
    dist = np.hypot((rr + rmin - row0) * cell, (cc + cmin - col0) * cell)
    keep = dist <= radius_m
    if not keep.any():
        return None
    rr, cc, dist = rr[keep], cc[keep], dist[keep]
    av = aw[rr, cc]
    k = np.lexsort((cc, rr, -av, dist))[0]
    return int(rr[k] + rmin), int(cc[k] + cmin), float(av[k]), float(dist[k])


def validate_unguided(df, base, ptr, acc, area_col):
    """Evaluate unguided snapping (3 km, acc >= 57.6 km^2): primary nearest high-acc + MAX_ACC benchmark."""
    cfg = load_config(overrides={"snap": {"rule": "MAX_ACC"}})
    sn = NodeSnapper(ptr, acc, cfg)
    rows, cols, ok = rowcol(df, base)
    out = []
    for i, r in enumerate(df.itertuples()):
        rep = getattr(r, area_col)
        rec = {"NODE_UID": r.NODE_UID}
        for suf, s in (
            ("", _nearest_hi_acc(ptr, acc, int(rows[i]), int(cols[i])) if ok[i] else None),
            ("_MAXACC", sn.snap(r.NODE_UID, int(rows[i]), int(cols[i])) if ok[i] else None),
        ):
            a = s[2] * CELL_KM2 if s else np.nan
            e = (a - rep) / rep if s and rep > 0 else np.nan
            rec.update(
                {
                    f"AREA_DEM_KM2{suf}": a,
                    f"REL_ERR{suf}": e,
                    f"ERR_BIN{suf}": err_bin(e),
                    f"SNAP_DIST_M{suf}": s[3] if s else np.nan,
                    f"MATCHED{suf}": s is not None,
                }
            )
        rec["UNMATCHED_REASON"] = "" if rec["MATCHED"] else ("offgrid" if not ok[i] else "no_cell_ge_57.6km2_within_3km")
        out.append(rec)
    return pd.DataFrame(out)


def snap_diag(df, base, ptr, acc, cfg):
    """Compare nearest-stream snapping vs area-guided C20_O3 snapping on network build nodes."""
    sn = NodeSnapper(ptr, acc, cfg, river_mask=base["river_mask"], order_raster=base["order"])
    rows, cols, ok = rowcol(df, base)
    out = []
    for i, r in enumerate(df.itertuples()):
        area = r.AREA_KM2 if np.isfinite(r.AREA_KM2) and r.AREA_KM2 > 0 else None
        g = sn.snap(r.NODE_UID, int(rows[i]), int(cols[i]), area, False, r.NODE_TYPE) if ok[i] else None
        n = sn._c20_o3(int(rows[i]), int(cols[i]), None, order_filter=False) if ok[i] else None
        rec = {
            "NODE_UID": r.NODE_UID,
            "NODE_TYPE": r.NODE_TYPE,
            "HAS_AREA": area is not None,
            "SNAP_MODE": g[4] if g else "NO_CANDIDATE",
            "DIST_GUIDED_M": g[3] if g else np.nan,
            "DIST_NEAREST_M": n[3] if n else np.nan,
            "ERR_NEAREST": (n[2] * CELL_KM2 - area) / area if (n and area) else np.nan,
            "ERR_GUIDED": (g[2] * CELL_KM2 - area) / area if (g and area) else np.nan,
            "RESNAP": bool(g and g[4] == "C20_AREA_TOL"),
        }
        out.append(rec)
    return pd.DataFrame(out)


def outlet_check(base, acc, mouth_xy, upland):
    a = np.where(base["inside"], acc, -1)
    k = int(np.nanargmax(a))
    r, c = divmod(k, a.shape[1])
    tr = base["transform"]
    x, y = tr.c + (c + 0.5) * tr.a, tr.f + (r + 0.5) * tr.e
    lon, lat = rtf(base["crs"], "EPSG:4326", [x], [y])
    mx, my = rtf("EPSG:4326", base["crs"], [mouth_xy[0]], [mouth_xy[1]])
    return {
        "max_acc_lonlat": [round(lon[0], 4), round(lat[0], 4)],
        "max_acc_area_km2": float(a[r, c] * CELL_KM2),
        "hydrorivers_mouth_upland_skm": upland,
        "area_ratio": float(a[r, c] * CELL_KM2 / upland),
        "dist_to_hydrorivers_mouth_km": float(np.hypot(x - mx[0], y - my[0]) / 1000.0),
        **_endo_inflow(base, acc, upland, mx[0], my[0]),
    }


def _endo_inflow(base, acc, upland, mx, my):
    """Sum inflow accumulation entering the primary endorheic terminal sink across all shoreline pixels."""
    if base.get("endo") is None or not base.get("endo_basin"):
        return {}
    from scipy import ndimage

    from rowas_auto.grid import VALID_CODES

    with rasterio.open(base["ptr"]) as s:
        ptr = s.read(1)
    lab, _ = ndimage.label(base["endo"], structure=np.ones((3, 3), bool))
    tr = base["transform"]
    rr, cc = np.nonzero(lab)
    r0, c0 = (my - tr.f) / tr.e, (mx - tr.c) / tr.a
    main_lbl = lab[rr[np.argmin(np.hypot(rr - r0, cc - c0))], cc[np.argmin(np.hypot(rr - r0, cc - c0))]]
    comp = lab == main_lbl
    near = ndimage.binary_dilation(comp, structure=np.ones((3, 3), bool)) & ~base["endo"]
    term = near & ~np.isin(ptr, VALID_CODES) & np.isfinite(acc) & (acc > 0)
    a = float(acc[term].sum() * CELL_KM2)
    return {
        "endorheic_inflow_area_km2": a,
        "endorheic_inflow_ratio_to_hydrorivers": a / upland,
        "endorheic_inflow_pixels": int(term.sum()),
    }


def structure(res, units_n):
    a, dag = res["audit"], res["dag"]
    term = dag.DOWN_UID.str.startswith("__")
    G = nx.DiGraph()
    G.add_nodes_from(dag.UP_UID)
    G.add_edges_from(dag.loc[~term, ["UP_UID", "DOWN_UID"]].itertuples(index=False, name=None))
    g = a["gates"]
    cons = a["conservation"]
    return {
        "input_node_count": a["input_node_count"],
        "retained_node_count": a["retained_node_count"],
        "dedup_merged_count": a["dedup_merged_count"],
        "zone_count": a["zone_count"],
        "unit_count": units_n,
        "tier_distribution": a["tier_distribution"],
        "resolved_rate": 1 - g["G4_unresolved_frac"],
        "dag_acyclic": bool(nx.is_directed_acyclic_graph(G)),
        "dag_out_deg_le1": bool(dag.UP_UID.is_unique),
        "dag_rows": int(len(dag)),
        "sea_terminal_count": int((dag.DOWN_UID == "__SEA__").sum()),
        "sink_terminal_count": int((dag.DOWN_UID == "__SINK__").sum()),
        "endo_terminal_count": int((dag.DOWN_UID == "__ENDO__").sum()),
        "review_flagged_count": int(dag.NOTE.fillna("").str.contains("review", case=False).sum()),
        "pixel_conserved": bool(cons["conserved"]),
        "per_unit_conserved": bool(cons["per_unit_conserved"]),
        "valid_pixels": cons["total_valid_pixels"],
        "resolved_pixels": cons["resolved_pixels"],
        "unresolved_pixels": cons["unresolved_pixels"],
        "river_branch_count": a["river_d8_branch_count"],
        "sea_link_count": a["river_sea_link_count"],
        "endo_link_count": a.get("river_endorheic_link_count", 0),
        "G1_terminal_types": g.get("G1_terminal_types"),
        "gates": g["per_gate"],
        "all_gates_passed": g["all_passed"],
        "G2": g["G2_outside_non_ocean_leak_frac"],
        "G4": g["G4_unresolved_frac"],
        "G5": g["G5_d8_sink_nodes"],
    }


def disk_gb(p):
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 3)


def run_base(b, base_name, skip, log, cfg_over=None, tag="", deep=6):
    t0 = time.time()
    din, d = C.in_dir(b), C.out_dir(b)
    d.mkdir(parents=True, exist_ok=True)
    units = gpd.read_file(din / "units.gpkg", layer="units")
    units_full = gpd.read_file(din / "units.gpkg", layer="units_full")
    crs = C.laea_for(b.geometry)
    units, units_full = [
        gpd.GeoDataFrame(
            u.drop(columns="geometry"),
            crs=crs,
            geometry=[_polygonal(g) for g in u.to_crs(crs).geometry.make_valid()],
        )
        for u in (units, units_full)
    ]
    has_sa = bool(units_full.SHARE_ALIKE.any())
    sets, sta, resv, hl = node_sets(b)
    cfg = load_config(
        overrides={
            "zone_outlets": {"derive": True},
            "conditioning": {
                "boundary_wall_mouth_exempt_km": 10.0,
                "mouth_clip_extend_km": 30.0,
                "mouth_channel_max_km": 100.0,
                "mouth_channel_tiers_km": [200.0, 300.0, 400.0],
                "sea_mode": "coastline",
            },
            "terminals": {
                "secondary_endorheic_min_up_km2": 57.6,
                "hybas_endo_sink_trigger": 12,
            },
        }
    )
    if cfg_over:
        from rowas_auto.config import _merge

        _merge(cfg, cfg_over)

    rivers, rinfo, term_geoms = load_rivers(
        b,
        None if base_name == "HR" else base_name,
        deep,
        cfg["terminals"]["secondary_endorheic_min_up_km2"],
        cfg["terminals"].get("hybas_endo_sink_trigger", 0),
    )
    log(
        f"[{b.key}/{base_name}] rivers={len(rivers)}, units={len(units)}, "
        f"nodes main={len(sets['main'])} / sta={len(sets['sta'])}, "
        f"endorheic_sinks={0 if term_geoms is None else len(term_geoms)}"
    )
    tb = base_name + tag
    rec = {"basin": b.key, "base": base_name, "rivers": rinfo, "stage_elapsed_sec": {}, "scenarios": {}}
    t1 = time.time()
    out0 = d / f"{tb}_main"
    res = build_network(
        str(C.GEDTM_TIF),
        rivers,
        sets["main"],
        units,
        cfg,
        out0,
        log=log,
        keep_base=True,
        basin_geom=b.geometry,
        mouth_ll=tuple(rinfo["mouth_endpoint_lonlat"]),
        terminals=term_geoms,
        basin_endorheic=bool(rinfo["endorheic_terminal"].get("is_endorheic")),
        land_paths=_land_paths() if cfg["conditioning"].get("sea_mode", "edge") == "coastline" else None,
    )
    base = res.pop("base")
    rec["stage_elapsed_sec"]["conditioning_and_main"] = round(time.time() - t1, 1)
    rec["conditioning"] = base["audit"]
    rec["scenarios"]["main"] = structure(res, len(units))
    del res
    C.free_mem()

    scen = []
    if base_name == "HR" and not tag:
        scen = [s for s in ("sta", "cap1", "cap100", "hl") if s not in skip and s in sets] + (
            ["full"] if has_sa and "full" not in skip else []
        )
    for sc in scen:
        t1 = time.time()
        nodes = sets["main"] if sc == "full" else sets[sc]
        u = units_full if sc == "full" else units
        od = d / f"{tb}_{sc}"
        r2 = network_on_base(base, nodes, u, cfg, od, log=log)
        write_outputs(r2, od)
        rec["scenarios"][sc] = structure(r2, len(u))
        rec["stage_elapsed_sec"][sc] = round(time.time() - t1, 1)
        log(f"[{b.key}/{base_name}] {sc} finished in {rec['stage_elapsed_sec'][sc]} s, rss={C.mem_gb():.2f} GB")
        del r2
        C.free_mem()

    t1 = time.time()
    with rasterio.open(base["ptr"]) as s:
        ptr = s.read(1)
    with rasterio.open(base["acc"]) as s:
        acc = s.read(1)
    rec["outlet_check"] = outlet_check(base, acc, rinfo["mouth_endpoint_lonlat"], rinfo["mouth_upland_skm"])
    hold = sta[sta.HOLDOUT]
    if len(hold):
        v = validate_unguided(hold, base, ptr, acc, "AREA_KM2")
        v = hold[["NODE_UID", "SRC", "STRATUM", "AREA_KM2"]].merge(v, on="NODE_UID")
        v.insert(0, "basin", b.key)
        v.insert(1, "base", tb)
        v.to_csv(d / f"validation_{tb}_holdout_gauges.csv", index=False, encoding="utf-8")

    rv = resv[resv.AREA_KM2 > 0].rename(columns={"AREA_KM2": "CATCH_SKM"})
    v = validate_unguided(rv, base, ptr, acc, "CATCH_SKM")
    v = rv[["NODE_UID", "CAP_MCM", "CATCH_SKM", "INSTREAM"]].merge(v, on="NODE_UID")
    v.insert(0, "basin", b.key)
    v.insert(1, "base", tb)
    if base_name == "HR" and not tag:
        dg = snap_diag(resv[resv.CAP_MCM >= 1], base, ptr, acc, cfg).add_prefix("C20_").rename(columns={"C20_NODE_UID": "NODE_UID"})
        v = v.merge(dg.drop(columns=["C20_NODE_TYPE"]), on="NODE_UID", how="left")
        bn = sta[~sta.HOLDOUT]
        ds = snap_diag(bn, base, ptr, acc, cfg)
        ds = bn[["NODE_UID", "SRC", "STRATUM"]].merge(ds, on="NODE_UID")
        dr = snap_diag(resv[resv.CAP_MCM >= 10], base, ptr, acc, cfg)
        dr.insert(1, "SRC", "GDW")
        diag = pd.concat([ds, dr], ignore_index=True)
        diag.insert(0, "basin", b.key)
        diag.to_csv(d / "build_node_snapping_diagnostics.csv", index=False, encoding="utf-8")
    v.to_csv(d / f"validation_{tb}_reservoirs.csv", index=False, encoding="utf-8")

    if len(hl):
        hv = hl[hl.AREA_KM2 > 0]
        v = validate_unguided(hv, base, ptr, acc, "AREA_KM2")
        v = hv[["NODE_UID", "GDW_UID", "VOL_MCM", "AREA_KM2", "IN_GDW"]].rename(columns={"AREA_KM2": "WSHD_AREA_KM2"}).merge(v, on="NODE_UID")
        v.insert(0, "basin", b.key)
        v.insert(1, "base", tb)
        v.to_csv(d / f"validation_{tb}_hydrolakes.csv", index=False, encoding="utf-8")
    rec["stage_elapsed_sec"]["validation"] = round(time.time() - t1, 1)
    del ptr, acc, base
    C.free_mem()
    rec["total_elapsed_sec"] = round(time.time() - t0, 1)
    rec["disk_gb_base_dirs"] = {p.name: disk_gb(p) for p in d.glob(f"{tb}_*") if p.is_dir()}
    C.dump_json(rec, d / f"run_record_{tb}.json")
    log(f"[{b.key}/{base_name}] done in {rec['total_elapsed_sec']} s, outlet_check={rec['outlet_check']}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and audit basin water-allocation networks.")
    ap.add_argument("key", help="Basin slug (e.g., 08_Po) or basin name from configs/basins_28.csv")
    ap.add_argument("--bases", default="HR", help="Comma-separated conditioning bases (HR,GRIT,OSM)")
    ap.add_argument("--skip-scen", default="", help="Comma-separated node scenarios to skip")
    ap.add_argument("--main-only", action="store_true", help="Run only the main scenario and validation")
    ap.add_argument("--cfg", default="", help="Optional JSON override string for sensitivity runs")
    ap.add_argument("--tag", default="", help="Optional output tag suffix for sensitivity runs")
    ap.add_argument("--deep-order", type=int, default=6, help="Strahler order threshold for 20 m deep burn (default 6)")
    a = ap.parse_args()
    b = C.basin_row(a.key)
    skip = set(filter(None, a.skip_scen.split(",")))
    if a.main_only:
        skip |= {"sta", "cap1", "cap100", "hl", "full"}

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] rss={C.mem_gb():.2f}GB {m}", flush=True)

    for bn in a.bases.split(","):
        run_base(b, bn, skip, log, json.loads(a.cfg) if a.cfg else None, a.tag, a.deep_order)


if __name__ == "__main__":
    main()
