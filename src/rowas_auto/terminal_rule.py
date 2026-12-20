# -*- coding: utf-8 -*-
"""R6b 内流终端规则与终端形态分类（只用数据字段，不含流域名或坐标常量）。

终端规则（通用）：
  1. 流域终端河段 = 与流域面相交、NEXT_DOWN = 0 且 UPLAND_SKM 最大的 HydroRIVERS 河段（与 R3 取出口点的规则相同）；
  2. 若该河段 ENDORHEIC = 1，流域为内流流域，其终端汇 = 与河段末端点距离 ≤ 1 像元（240 m）的 HydroLAKES 湖面；
     无此类湖面时取末端点本身（condition_dem 中按 1 像元半径栅格化）；
  3. ENDORHEIC = 0 时不给终端汇，条件化与 R3 完全相同（12 + 1 个回归流域均属此类）。
  4. 次级内流汇（2026-11-03 用户决定采纳）：流域面内其余 NEXT_DOWN = 0、ENDORHEIC = 1、末端点在流域面内、
     UPLAND_SKM ≥ terminals.secondary_endorheic_min_up_km2（正式 57.6 km²）的末端也作终端汇（secondary_terminals），
     外流流域与内流流域同样适用；外流流域的流域终端仍是海。
  5. HydroBASINS ENDO 触发（2026-11-04，配置键 terminals.hybas_endo_sink_trigger = HydroBASINS 层级，0 = 关闭；正式 12）：
     流域面内其余 NEXT_DOWN = 0、UPLAND_SKM ≥ terminals.secondary_endorheic_min_up_km2、末端点落在该层级 HydroBASINS
     ENDO = 2（内流区的汇，即内流区最下游单元）单元内的 HydroRIVERS 末端，不论 ENDORHEIC 取值，也作终端汇
     （hybas_endo_terminals；与第 4 条按 HYRIV_ID 去重，几何处理相同：240 m 内湖面，否则末端点）。
     依据（HydroBASINS TechDoc v1c 第 7–8 页）：Endo "2 = sink (i.e. most downstream polygon) of an endorheic basin"；
     带虚拟连接的内流汇 "carry a value of '2' in the 'Endo' field AND a value larger than '0' in the 'Next_down' field.
     Users can thus decide whether or not to terminate the routing at endorheic sinks." 本规则选择在这些汇处终止。

终端形态分类（设计参考，三分法来自 CONCN 团队公众号文章，HESS 原文 §2.1 无此分类，不作引用依据）：
  湖泊型    ：末端点 1 像元内有 HydroLAKES 湖面；
  其他      ：非湖泊型，但末端点 2 km（= boundary_wall_sea_exempt_km）内 GEDTM 有 ≤ 0 m 或 NoData 像元（近海或低于海平面洼地）；
  喀斯特型  ：本地无喀斯特分布数据（如 WOKAM），无法按数据字段判定，一律记"未判定"（计数 0，待确认）；
  沙漠消失型：其余 ENDORHEIC = 1、NEXT_DOWN = 0、不在海岸、不入湖的末端（名称沿用设计参考，与气候带无关）。
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import Point

CELL_M = 240.0
COAST_KM = 2.0
CLASSES = ["湖泊型", "沙漠消失型", "喀斯特型", "其他"]


def end_point(geom):
    ln = geom.geoms[-1] if geom.geom_type == "MultiLineString" else geom
    return ln.coords[-1]


def read_lakes(path, bbox):
    g = gpd.read_file(path, bbox=tuple(bbox), engine="pyogrio",
                      columns=["Hylak_id", "Lake_name", "Lake_type", "Lake_area"])
    return g.set_crs("EPSG:4326", allow_override=True)


def lakes_at(points_ll, lakes, laea):
    """每个末端点 1 像元内的 HydroLAKES 湖面：返回 [list(Hylak_id)]，并返回湖面 GeoDataFrame（EPSG:4326）。"""
    if not len(lakes):
        return [[] for _ in points_ll]
    lk = lakes.to_crs(laea)
    pts = gpd.GeoSeries([Point(p) for p in points_ll], crs="EPSG:4326").to_crs(laea)
    sidx = lk.sindex
    out = []
    for pt in pts:
        cand = sidx.query(pt.buffer(CELL_M), predicate="intersects")
        out.append(lk.iloc[cand].Hylak_id.astype(int).tolist())
    return out


def coastal_flags(points_ll, dem_path, km=COAST_KM):
    """末端点 km 内 GEDTM 是否有 ≤ 0 m 或 NoData 像元（近海或低于海平面洼地），以及末端点像元高程。"""
    flags, elevs = [], []
    with rasterio.open(dem_path) as src:
        nod = src.nodata
        for lon, lat in points_ll:
            dlat = km / 111.0
            dlon = km / (111.0 * max(np.cos(np.radians(lat)), 0.05))
            win = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, transform=src.transform).round_offsets().round_lengths()
            a = src.read(1, window=win, boundless=True, fill_value=np.nan).astype("float64")
            if nod is not None:
                a[a == nod] = np.nan
            a[np.abs(a) > 1e6] = np.nan
            flags.append(bool((~np.isfinite(a)).any() or (a[np.isfinite(a)] <= 0).any()))
            r, c = src.index(lon, lat)
            v = src.read(1, window=((r, r + 1), (c, c + 1)), boundless=True, fill_value=np.nan).astype("float64")[0, 0]
            elevs.append(float(v) if np.isfinite(v) and abs(v) < 1e6 and v != nod else np.nan)
    return flags, elevs


def classify(lake_ids, coastal):
    if lake_ids:
        return "湖泊型"
    if coastal:
        return "其他"
    return "沙漠消失型"


def basin_terminal(rivers_ll, basin_geom, lakes, laea, dem_path):
    """rivers_ll：HydroRIVERS（含 NEXT_DOWN、UPLAND_SKM、ENDORHEIC，EPSG:4326）。
    返回 dict：终端河段信息、是否内流、终端汇几何列表（EPSG:4326）、形态分类。"""
    outs = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & rivers_ll.intersects(basin_geom.buffer(0.05))]
    m = outs.loc[outs.UPLAND_SKM.idxmax()]
    xy = end_point(m.geometry)
    info = {"终端HYRIV_ID": int(m.HYRIV_ID), "UPLAND_SKM": float(m.UPLAND_SKM), "ENDORHEIC": int(m.ENDORHEIC),
            "末端经纬度": [round(xy[0], 5), round(xy[1], 5)]}
    if int(m.ENDORHEIC) != 1:
        info.update({"内流": False, "终端汇": "海（R3 规则）"})
        return info, None
    ids = lakes_at([xy], lakes, laea)[0]
    coast, elev = coastal_flags([xy], dem_path)
    cls = classify(ids, coast[0])
    if ids:
        geoms = list(lakes[lakes.Hylak_id.astype(int).isin(ids)].geometry)
        info["终端湖Hylak_id"] = ids
        info["终端湖名"] = lakes[lakes.Hylak_id.astype(int).isin(ids)].Lake_name.fillna("").tolist()
        info["终端湖面积km2"] = float(lakes[lakes.Hylak_id.astype(int).isin(ids)].Lake_area.sum())
    else:
        geoms = [Point(xy)]
    info.update({"内流": True, "形态": cls, "末端GEDTM高程m": elev[0], "末端2km内有≤0m或NoData": coast[0]})
    return info, geoms


def secondary_terminals(rivers_ll, basin_geom, main_id, lakes_path, laea, min_up_km2=57.6):
    """次级内流汇（2026-11-03 起为正式规则；此前为诊断敏感性）：流域面内除流域终端外的内流末端（NEXT_DOWN = 0、ENDORHEIC = 1、
    末端点在流域面内、UPLAND_SKM ≥ min_up_km2）也作终端汇；湖泊型取湖面，其余取末端点。"""
    e = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & (rivers_ll.ENDORHEIC == 1) & (rivers_ll.HYRIV_ID != main_id) &
                  (rivers_ll.UPLAND_SKM >= min_up_km2)]
    pts = [end_point(g) for g in e.geometry]
    ok = gpd.GeoSeries([Point(p) for p in pts], crs="EPSG:4326").within(basin_geom).values
    pts = [p for p, k in zip(pts, ok) if k]
    if not pts:
        return [], {"个数": 0}
    lakes = read_lakes(lakes_path, basin_geom.bounds)
    ids = lakes_at(pts, lakes, laea)
    geoms, n_lake = [], 0
    for p, i in zip(pts, ids):
        if i:
            geoms += list(lakes[lakes.Hylak_id.astype(int).isin(i)].geometry); n_lake += 1
        else:
            geoms.append(Point(p))
    return geoms, {"个数": len(pts), "湖泊型": n_lake, "末端点": len(pts) - n_lake}


def hybas_endo_terminals(rivers_ll, basin_geom, main_id, hybas_shp, lakes_path, laea, min_up_km2=57.6, exclude_ids=()):
    """HydroBASINS ENDO 触发的次级终端汇（2026-11-04）：流域面内除流域终端外、NEXT_DOWN = 0、UPLAND_SKM ≥ min_up_km2、
    末端点落在 hybas_shp（某一层级 HydroBASINS）ENDO = 2 单元内的 HydroRIVERS 末端（不看 ENDORHEIC）。
    exclude_ids：已由 ENDORHEIC = 1 规则（secondary_terminals）选中的 HYRIV_ID，不重复。湖泊型取湖面，其余取末端点。"""
    e = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & (rivers_ll.HYRIV_ID != main_id) & (rivers_ll.UPLAND_SKM >= min_up_km2)]
    pts = gpd.GeoSeries([Point(end_point(g)) for g in e.geometry], index=e.index, crs="EPSG:4326")
    k = pts.within(basin_geom).values
    e, pts = e[k], pts[k]
    info = {"HydroBASINS": hybas_shp.rsplit("/", 1)[-1], "流域面内候选末端": int(len(e))}
    if not len(e):
        info.update({"个数": 0}); return [], info, []
    hb = gpd.read_file(hybas_shp, bbox=tuple(basin_geom.bounds), where="ENDO = 2", engine="pyogrio",
                       columns=["HYBAS_ID", "NEXT_DOWN", "ENDO"]).set_crs("EPSG:4326", allow_override=True)
    info["ENDO2单元数_bbox"] = int(len(hb))
    if not len(hb):
        info.update({"个数": 0}); return [], info, []
    j = gpd.sjoin(gpd.GeoDataFrame({"HYRIV_ID": e.HYRIV_ID.values, "ENDORHEIC": e.ENDORHEIC.values, "UPLAND_SKM": e.UPLAND_SKM.values},
                                   geometry=pts.values, crs="EPSG:4326"), hb, predicate="within", how="inner")
    j = j.drop_duplicates("HYRIV_ID")
    info["ENDO2内末端_含ENDORHEIC1"] = int(len(j))
    j = j[~j.HYRIV_ID.isin(set(int(x) for x in exclude_ids))]
    info.update({"个数": int(len(j)), "其中ENDORHEIC0": int((j.ENDORHEIC == 0).sum()), "UPLAND合计km2": float(j.UPLAND_SKM.sum()),
                 "所在单元虚拟连接(NEXT_DOWN>0)": int((j.NEXT_DOWN > 0).sum())})
    if not len(j):
        return [], info, []
    pts_l = [(g.x, g.y) for g in j.geometry]
    lakes = read_lakes(lakes_path, basin_geom.bounds)
    ids = lakes_at(pts_l, lakes, laea)
    geoms, n_lake = [], 0
    for p, i in zip(pts_l, ids):
        if i:
            geoms += list(lakes[lakes.Hylak_id.astype(int).isin(i)].geometry); n_lake += 1
        else:
            geoms.append(Point(p))
    info.update({"湖泊型": n_lake, "末端点": len(pts_l) - n_lake})
    return geoms, info, j.HYRIV_ID.astype(int).tolist()


def secondary_ids(rivers_ll, basin_geom, main_id, min_up_km2=57.6):
    """secondary_terminals 选中的 HYRIV_ID（同一判据，供 ENDO 触发去重）。"""
    e = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & (rivers_ll.ENDORHEIC == 1) & (rivers_ll.HYRIV_ID != main_id) &
                  (rivers_ll.UPLAND_SKM >= min_up_km2)]
    ok = gpd.GeoSeries([Point(end_point(g)) for g in e.geometry], crs="EPSG:4326").within(basin_geom).values
    return e.HYRIV_ID[ok].astype(int).tolist()
