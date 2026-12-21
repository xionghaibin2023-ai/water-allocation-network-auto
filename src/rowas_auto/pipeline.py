"""Grid-to-network pipeline: snapping -> consolidation -> tiering -> spill DAG -> shares -> gates G1-G6."""
from __future__ import annotations

import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Point

from .gates import evaluate_gates
from .grid import Tracer
from .network import discharge_dag, river_branches
from .nodes import NodeSnapper, assign_tiers, auto_dedup


def lonlat_to_rowcol(lon, lat, transform, crs):
    from rasterio.warp import transform as rtf

    xs, ys = rtf("EPSG:4326", crs, list(lon), list(lat))
    xs, ys = np.asarray(xs), np.asarray(ys)
    cols = np.floor((xs - transform.c) / transform.a).astype(int)
    rows = np.floor((ys - transform.f) / transform.e).astype(int)
    return rows, cols


def assign_zones(nodes: pd.DataFrame, zones: gpd.GeoDataFrame, zone_field: str) -> pd.Series:
    """Spatial point-in-polygon assignment of each node to its enclosing zone (empty string if outside)."""
    pts = gpd.GeoDataFrame(
        nodes[["NODE_UID"]].copy(),
        geometry=[Point(x, y) for x, y in zip(nodes.LON, nodes.LAT)],
        crs="EPSG:4326",
    )
    j = gpd.sjoin(pts, zones[[zone_field, "geometry"]].to_crs("EPSG:4326"), how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    return j[zone_field].fillna("").astype(str).reindex(pts.index).values


def run_on_grids(
    ptr_path,
    acc_path,
    ocean,
    river_mask,
    nodes,
    units,
    cfg,
    work_dir: Path,
    boundary_mask=None,
    dedup=True,
    log=print,
    order_raster=None,
    endo_mask=None,
    endo_basin=False,
):
    """Construct and audit a water-allocation network on a conditioned D8 pointer/accumulation grid.

    Parameters
    ----------
    nodes : pd.DataFrame
        Must contain NODE_UID, NODE_TYPE, NAME, LON, LAT, ZONE, ROW, COL (optional AREA_KM2).
    units : gpd.GeoDataFrame
        Must contain UNIT_CODE, UNIT_NAME, ZONE, and polygon geometry (any CRS).
    endo_mask : np.ndarray | None
        Optional boolean mask of endorheic terminal sinks (already merged into ocean).
    """
    import whitebox

    t0 = time.time()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ptr_path) as s:
        ptr = s.read(1)
        transform, crs, shape = s.transform, s.crs, s.shape
    with rasterio.open(acc_path) as s:
        acc = s.read(1)
    snapper = NodeSnapper(ptr, acc, cfg, river_mask=river_mask, order_raster=order_raster)
    tracer = Tracer(ptr, acc, ocean)

    zones = units.dissolve("ZONE").to_crs(crs)
    zone_scale_km = float(np.sqrt(np.median(zones.area / 1e6)))
    audit = {
        "snap_rule": cfg["snap"]["rule"],
        "input_node_count": int(len(nodes)),
        "zone_count": int(len(zones)),
        "zone_scale_km_sqrt_median_area": round(zone_scale_km, 3),
    }

    if dedup and cfg["dedup"]["enabled"]:
        kept, decisions = auto_dedup(nodes, snapper, tracer, cfg, zone_scale_km)
    else:
        kept, decisions = nodes.copy(), pd.DataFrame()
        kept["CONTROL"] = [({z} if t == "ARTIFICIAL_SECTION" and z else set()) for t, z in zip(kept.NODE_TYPE, kept.ZONE)]
    log(f"Consolidation: {len(nodes)} -> {len(kept)} nodes ({len(decisions)} merged)")
    states, edges = assign_tiers(kept, snapper, tracer, river_mask, cfg)
    log(f"Attachment tiers: {states.GRADE.value_counts().to_dict()}")
    dag, _ = discharge_dag(kept, states, edges, cfg, endo=endo_mask, endo_basin=endo_basin)

    unit_raster = rasterize(
        [(g, i + 1) for i, g in enumerate(units.to_crs(crs).geometry)],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="int16",
        all_touched=False,
    )
    unit_meta = {i + 1: {"UNIT_CODE": c, "UNIT_NAME": n} for i, (c, n) in enumerate(zip(units.UNIT_CODE, units.UNIT_NAME))}
    wbt = whitebox.WhiteboxTools()
    wbt.verbose = False
    node_type = dict(zip(kept.NODE_UID, kept.NODE_TYPE))
    br, cons = river_branches(Path(ptr_path), states, node_type, unit_raster, unit_meta, ocean, work_dir, wbt, endo=endo_mask)
    tc = cfg["terminals"]
    keep_term = (br.KIND == "NODE") | (
        (br.KIND.isin(["SEA", "ENDO"]))
        & (br.CELLS >= tc["sea_relation_min_cells"])
        & (br.SHARE >= tc["sea_relation_min_share"])
    )
    # Retain all four pixel classes (NODE, SEA, ENDO, SINK) in published unit_node_shares.csv
    br["IN_NETWORK"] = keep_term | (br.KIND == "SINK")
    log(
        f"Unit-to-node shares: NODE={int((br.KIND == 'NODE').sum())}, "
        f"SEA={int(((br.KIND == 'SEA') & keep_term).sum())}, conservation={cons}"
    )

    gates = evaluate_gates(
        ptr,
        acc,
        ocean,
        kept,
        states,
        edges,
        boundary_mask,
        cfg,
        ptr_path=ptr_path,
        work=work_dir,
        endo=endo_mask,
    )
    del ptr, acc
    audit.update(
        {
            "dedup_merged_count": int(len(decisions)),
            "retained_node_count": int(len(kept)),
            "node_types": kept.NODE_TYPE.value_counts().to_dict(),
            "tier_distribution": states.GRADE.value_counts().to_dict(),
            "snap_modes": states.SNAP_MODE.fillna("").value_counts().to_dict(),
            "edge_sources": edges.EDGE_SOURCE.value_counts().to_dict(),
            "spill_dag_rows": int(len(dag)),
            "spill_dag_acyclic": True,
            "spill_terminals": dag.DOWN_UID.where(dag.DOWN_UID.str.startswith("__")).value_counts().to_dict(),
            "river_d8_branch_count": int((br.KIND == "NODE").sum()),
            "river_sea_link_count": int(((br.KIND == "SEA") & keep_term).sum()),
            **({"river_endorheic_link_count": int(((br.KIND == "ENDO") & keep_term).sum())} if endo_mask is not None else {}),
            "conservation": cons,
            "gates": gates,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    )
    return {
        "nodes": kept,
        "decisions": decisions,
        "states": states,
        "edges": edges,
        "dag": dag,
        "branches": br,
        "audit": audit,
        "crs": crs,
        "transform": transform,
    }


def write_outputs(res, out_dir: Path, prefix: str = ""):
    """Write derived network deliverables (nodes.gpkg, spill_dag.csv, unit_node_shares.csv, merge_decisions.csv, audit.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = res["nodes"].merge(res["states"], on="NODE_UID", how="left")
    n["CONTROL"] = n.CONTROL.map(lambda s: ";".join(sorted(s)) if isinstance(s, set) else "")
    g = gpd.GeoDataFrame(
        n.drop(columns=[c for c in ("geometry",) if c in n]),
        geometry=[Point(x, y) for x, y in zip(n.LON, n.LAT)],
        crs="EPSG:4326",
    )
    p_nodes = out_dir / f"{prefix}nodes.gpkg"
    if p_nodes.exists():
        p_nodes.unlink()
    g.to_file(p_nodes, layer="nodes", driver="GPKG")
    if len(res["decisions"]):
        gpd.GeoDataFrame(res["decisions"]).to_csv(out_dir / f"{prefix}merge_decisions.csv", index=False, encoding="utf-8")
    res["dag"].to_csv(out_dir / f"{prefix}spill_dag.csv", index=False, encoding="utf-8")
    b = res["branches"][res["branches"].IN_NETWORK].drop(columns=["IN_NETWORK"])
    b.to_csv(out_dir / f"{prefix}unit_node_shares.csv", index=False, encoding="utf-8")
    (out_dir / f"{prefix}audit.json").write_text(
        json.dumps(res["audit"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
