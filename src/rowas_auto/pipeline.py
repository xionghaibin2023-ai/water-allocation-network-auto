# -*- coding: utf-8 -*-
"""从水文底座（D8 指针 + 汇流）到网络的通用管线：节点吸附 → 自动降重 → 四档纳回 → 弃水 DAG → 河网分支 → 审计。"""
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
from .network import TERMINAL_UID, discharge_dag, river_branches
from .nodes import NodeSnapper, assign_tiers, auto_dedup


def lonlat_to_rowcol(lon, lat, transform, crs):
    from rasterio.warp import transform as rtf
    xs, ys = rtf("EPSG:4326", crs, list(lon), list(lat))
    xs, ys = np.asarray(xs), np.asarray(ys)
    cols = np.floor((xs - transform.c) / transform.a).astype(int)
    rows = np.floor((ys - transform.f) / transform.e).astype(int)
    return rows, cols


def assign_zones(nodes: pd.DataFrame, zones: gpd.GeoDataFrame, zone_field: str) -> pd.Series:
    """点落面：节点原始点所在分区代码；不落在任何分区内为空串。"""
    pts = gpd.GeoDataFrame(nodes[["NODE_UID"]].copy(), geometry=[Point(x, y) for x, y in zip(nodes.LON, nodes.LAT)], crs="EPSG:4326")
    j = gpd.sjoin(pts, zones[[zone_field, "geometry"]].to_crs("EPSG:4326"), how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    return j[zone_field].fillna("").astype(str).reindex(pts.index).values


def run_on_grids(ptr_path, acc_path, ocean, river_mask, nodes, units, cfg, work_dir: Path,
                 boundary_mask=None, dedup=True, log=print, order_raster=None, endo_mask=None, endo_basin=False):
    """endo_mask：R6b 追加，内流终端汇掩膜（已含在 ocean 中）；给出时到达终端汇的终点标为 __ENDO__，None = R3 行为。
    nodes 须含 NODE_UID/NODE_TYPE/NAME/LON/LAT/ZONE/ROW/COL（可选 AREA_KM2）；
    units 须含 UNIT_CODE/UNIT_NAME/ZONE 与几何（任意 CRS）。"""
    import whitebox
    t0 = time.time()
    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ptr_path) as s:
        ptr = s.read(1); transform, crs, shape = s.transform, s.crs, s.shape
    with rasterio.open(acc_path) as s:
        acc = s.read(1)
    snapper = NodeSnapper(ptr, acc, cfg, river_mask=river_mask, order_raster=order_raster)
    tracer = Tracer(ptr, acc, ocean)

    zones = units.dissolve("ZONE").to_crs(crs)
    zone_scale_km = float(np.sqrt(np.median(zones.area / 1e6)))
    audit = {"吸附规则": cfg["snap"]["rule"], "输入节点数": int(len(nodes)), "分区数": int(len(zones)), "分区尺度km(sqrt中位面积)": round(zone_scale_km, 3)}

    if dedup and cfg["dedup"]["enabled"]:
        kept, decisions = auto_dedup(nodes, snapper, tracer, cfg, zone_scale_km)
    else:
        kept, decisions = nodes.copy(), pd.DataFrame()
        kept["CONTROL"] = [({z} if t == "ARTIFICIAL_SECTION" and z else set()) for t, z in zip(kept.NODE_TYPE, kept.ZONE)]
    log(f"降重：{len(nodes)} → {len(kept)}（合并 {len(decisions)}）")
    states, edges = assign_tiers(kept, snapper, tracer, river_mask, cfg)
    log(f"四档：{states.GRADE.value_counts().to_dict()}")
    dag, G = discharge_dag(kept, states, edges, cfg, endo=endo_mask, endo_basin=endo_basin)

    unit_raster = rasterize([(g, i + 1) for i, g in enumerate(units.to_crs(crs).geometry)], out_shape=shape,
                            transform=transform, fill=0, dtype="int16", all_touched=False)
    unit_meta = {i + 1: {"UNIT_CODE": c, "UNIT_NAME": n} for i, (c, n) in enumerate(zip(units.UNIT_CODE, units.UNIT_NAME))}
    wbt = whitebox.WhiteboxTools(); wbt.verbose = False
    node_type = dict(zip(kept.NODE_UID, kept.NODE_TYPE))
    br, cons = river_branches(Path(ptr_path), states, node_type, unit_raster, unit_meta, ocean, work_dir, wbt, endo=endo_mask)
    tc = cfg["terminals"]
    keep_term = (br.KIND == "NODE") | ((br.KIND.isin(["SEA", "ENDO"])) & (br.CELLS >= tc["sea_relation_min_cells"]) &
                                       (br.SHARE >= tc["sea_relation_min_share"]))
    br["IN_NETWORK"] = keep_term | (br.KIND == "SINK")   # R16：发布表保留 SINK 行（原先被丢）；keep_term 仍用于下面的入海/入内流终端关系计数，口径不变
    log(f"河网：分支 {int((br.KIND == 'NODE').sum())}，入海关系 {int(((br.KIND == 'SEA') & keep_term).sum())}，守恒 {cons}")

    gates = evaluate_gates(ptr, acc, ocean, kept, states, edges, boundary_mask, cfg, ptr_path=ptr_path, work=work_dir, endo=endo_mask)
    del ptr, acc
    audit.update({
        "降重合并数": int(len(decisions)), "保留节点数": int(len(kept)),
        "节点类型": kept.NODE_TYPE.value_counts().to_dict(),
        "四档分布": states.GRADE.value_counts().to_dict(),
        "吸附方式": states.SNAP_MODE.fillna("").value_counts().to_dict(),
        "边来源": edges.EDGE_SOURCE.value_counts().to_dict(),
        "弃水行数": int(len(dag)), "弃水DAG无环": True,
        "弃水终端": dag.DOWN_UID.where(dag.DOWN_UID.str.startswith("__")).value_counts().to_dict(),
        "河网D8分支数": int((br.KIND == "NODE").sum()),
        "河网入海关系数": int(((br.KIND == "SEA") & keep_term).sum()),
        **({"河网入内流终端关系数": int(((br.KIND == "ENDO") & keep_term).sum())} if endo_mask is not None else {}),
        "河网守恒": cons, "硬门槛": gates, "耗时秒": round(time.time() - t0, 1),
    })
    return {"nodes": kept, "decisions": decisions, "states": states, "edges": edges, "dag": dag,
            "branches": br, "audit": audit, "crs": crs, "transform": transform}


def write_outputs(res, out_dir: Path, prefix: str = ""):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    n = res["nodes"].merge(res["states"], on="NODE_UID", how="left")
    n["CONTROL"] = n.CONTROL.map(lambda s: ";".join(sorted(s)) if isinstance(s, set) else "")
    g = gpd.GeoDataFrame(n.drop(columns=[c for c in ("geometry",) if c in n]),
                         geometry=[Point(x, y) for x, y in zip(n.LON, n.LAT)], crs="EPSG:4326")
    p_nodes = out_dir / f"{prefix}nodes.gpkg"
    if p_nodes.exists():
        p_nodes.unlink()
    g.to_file(p_nodes, layer="nodes", driver="GPKG")
    if len(res["decisions"]):
        gpd.GeoDataFrame(res["decisions"]).to_csv(out_dir / f"{prefix}降重决策.csv", index=False, encoding="utf-8-sig")
    res["dag"].to_csv(out_dir / f"{prefix}弃水DAG.csv", index=False, encoding="utf-8-sig")
    b = res["branches"][res["branches"].IN_NETWORK].drop(columns=["IN_NETWORK"])
    b.to_csv(out_dir / f"{prefix}河网分支.csv", index=False, encoding="utf-8-sig")
    (out_dir / f"{prefix}审计.json").write_text(json.dumps(res["audit"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
