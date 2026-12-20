# -*- coding: utf-8 -*-
"""s03 逐流域建网与验证（一个流域一次进程；由 run_guard.py 守护内存与超时）。

R6b 改动（2026-11-02，配置与 R3 最终配置逐项相同）：
  - 内流终端规则（terminal_rule.py）：流域终端河段 ENDORHEIC = 1 时把终端汇（HydroLAKES 湖面或末端点）传给 build_network；
    外流流域不传，条件化与 R3 相同；
  - 输入目录与输出目录分开（common.in_dir / out_dir）：回归流域（R3 12 + 长江）从 R3 2_工作数据 只读读取单元与节点，
    输出写到本任务 2_工作数据/_回归R3/<流域>/；
  - 只做主数据层（HR 底座）；GRIT / OSM 补充层不做（任务书）。

底座（DEM 条件化，与节点无关）：
  HR   ：主数据层底座，河流 = HydroRIVERS（CC BY 4.0）
  GRIT ：补充层 A 底座，河流 = HydroRIVERS + GRIT 分汊段（is_mainstem=0 或 n_bifurcations_upstream>0；CC BY-NC）
  OSM  ：补充层 B 底座，河流 = HydroRIVERS + OSM 渠道（ODbL）
同一底座上的节点 / 单元方案（network_on_base，底座只算一次）：
  main  ：GDW CAP_MCM≥10 + 自动分区出口；主数据层单元（CC BY 兼容）。→ 主数据层成品
  sta   ：main + 建网站点（留出站以外的质控站）。→ 任务书第 3 步"站点与 GDW 水库作为建网节点"的网络
  cap1 / cap100：GDW CAP_MCM≥1 / ≥100 + 自动出口（库容门槛敏感性）
  full  ：main 节点 + 完整 ADM2 单元（仅含 ShareAlike 国家的流域；补充层 C）
GRIT / OSM 底座只跑 main。

每个底座上的验证（与节点方案无关）：
  留出站点：不用面积引导，3 km 内 acc ≥ 1000 像元（57.6 km²，参数同 S16 T1）的最近像元，DEM 面积 = acc × 0.0576 km²；
          另记 S16 T1 原规则（3 km 内最大汇流像元）作对照（_MAXACC 列）；
  水库：GDW 全部坝点同口径吸附，对照 CATCH_SKM；
  建网节点诊断（只 HR）：C20_O3 最近河道（面积引导前）与面积引导后的面积误差、是否重新吸附。
  出口核对：流域内最大汇流像元 vs HydroRIVERS 出口河段末端（外部对照）。

用法：python s03_建网与验证.py <流域key> [--bases HR,GRIT,OSM] [--skip-scen cap1,cap100]
输出：2_工作数据/<流域>/<底座>_<方案>/（build_network 输出 + _底座 栅格）、
      2_工作数据/<流域>/验证_<底座>_{留出站点,水库}.csv、建网节点吸附诊断.csv、运行记录_<底座>.json
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_SRC = _P(__file__).resolve().parents[2] / 'src'
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))


import argparse
import json
import shutil
import time

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as rtf

import common as C
from rowas_auto import terminal_rule as TR
from rowas_auto.build import build_network, network_on_base
from rowas_auto.config import load_config
from rowas_auto.nodes import NodeSnapper
from rowas_auto.pipeline import lonlat_to_rowcol, write_outputs

CELL_KM2 = 0.24 ** 2
# 海面定义 coastline 用的 HydroSHEDS 陆地面（HydroBASINS lev01，9 大区；2026-11-03 追加，sea_mode = coastline 时才读）
LAND_PATHS = [C.hybas_path(r, 1) for r in ("af", "ar", "as", "au", "eu", "gr", "na", "sa", "si")]
BINS = [(0.05, "≤5%"), (0.10, "5–10%"), (0.20, "10–20%")]


def err_bin(e):
    if not np.isfinite(e):
        return "未匹配"
    for t, lab in BINS:
        if abs(e) <= t:
            return lab
    return ">20%"


# ---------------- 输入 ----------------
def load_rivers(b, extra=None, deep=6, secondary_km2=0.0, endo_level=0):
    geom = b.geometry
    bbox = geom.buffer(0.2).bounds
    r = C.read_bbox(C.hyriv_path(b.region_hb), bbox, where=f"ORD_STRA >= {int(b.min_order)} OR NEXT_DOWN = 0",
                    columns=["HYRIV_ID", "NEXT_DOWN", "MAIN_RIV", "UPLAND_SKM", "ORD_STRA", "ORD_CLAS", "ENDORHEIC"])
    r = r[r.intersects(geom.buffer(0.1))]
    outs = r[(r.NEXT_DOWN == 0) & r.intersects(geom.buffer(0.05))]
    mouth = outs.loc[outs.UPLAND_SKM.idxmax()]
    main_riv = int(mouth.MAIN_RIV)
    ln = mouth.geometry
    ln = ln.geoms[-1] if ln.geom_type == "MultiLineString" else ln
    mouth_xy = ln.coords[-1]
    # R6b 内流终端规则：终端河段（即上面的出口河段）ENDORHEIC = 1 时给出终端汇；外流流域 term_geoms = None（R3 行为）
    lakes = TR.read_lakes(C.HYLAKES_SHP, (mouth_xy[0] - 1, mouth_xy[1] - 1, mouth_xy[0] + 1, mouth_xy[1] + 1)) if int(mouth.ENDORHEIC) == 1 else []
    tinfo, term_geoms = TR.basin_terminal(r, geom, lakes, C.laea_for(geom), C.GEDTM_TIF)
    assert tinfo["终端HYRIV_ID"] == int(mouth.HYRIV_ID)
    if secondary_km2 > 0:  # 次级内流汇作终端（2026-11-03 采纳；配置键 terminals.secondary_endorheic_min_up_km2）
        sec, sinfo = TR.secondary_terminals(r, geom, int(mouth.HYRIV_ID), C.HYLAKES_SHP, C.laea_for(geom), secondary_km2)
        term_geoms = (term_geoms or []) + sec
        tinfo["次级内流终端"] = sinfo
    if endo_level:  # 2026-11-04 HydroBASINS ENDO 触发（配置键 terminals.hybas_endo_sink_trigger = 层级；ENDO = 2 单元内的其余末端）
        excl = TR.secondary_ids(r, geom, int(mouth.HYRIV_ID), secondary_km2) if secondary_km2 > 0 else []
        eg, einfo, _ = TR.hybas_endo_terminals(r, geom, int(mouth.HYRIV_ID), C.hybas_path(b.region_hb, int(endo_level)), C.HYLAKES_SHP,
                                               C.laea_for(geom), secondary_km2, excl)
        term_geoms = (term_geoms or []) + eg
        tinfo["ENDO触发终端"] = einfo
    term_geoms = term_geoms or None
    r = r[r.ORD_STRA >= b.min_order].copy()
    # 分级映射（输入规范.md §2 + 任务书）：干流 ORD_CLAS=1 且 MAIN_RIV=本流域出口 → 1；ORD_STRA≥deep（默认 6）→ 2（深槽 20 m）；
    # 其余 ≥4 → 4；3 → 5（浅槽 6 m）。deep 取 5 / 7 为"≥6 → 深槽"映射的敏感性（R2 列为待 R3 做）
    r["GRADE"] = np.select([(r.ORD_CLAS == 1) & (r.MAIN_RIV == main_riv), r.ORD_STRA >= deep, r.ORD_STRA >= 4], [1, 2, 4], default=5)
    info = {"HydroRIVERS段数": int(len(r)), "纳入阈值ORD_STRA≥": int(b.min_order), "干流段数": int((r.GRADE == 1).sum()),
            "出口HYRIV_ID": int(mouth.HYRIV_ID), "出口UPLAND_SKM": float(mouth.UPLAND_SKM), "出口末端经纬度": list(mouth_xy),
            "GRADE分布": r.GRADE.value_counts().sort_index().to_dict(),
            "深槽阈值ORD_STRA≥": int(deep), "内流终端": tinfo}
    r = r[["GRADE", "ORD_STRA", "geometry"]]
    assert extra is None, "R6b 只做主数据层（HR 底座）"
    if extra == "GRIT":
        g = gpd.read_file(C.GRIT_GPKG, layer=f"{b.basin_id}_lines",
                          columns=["is_mainstem", "n_bifurcations_upstream", "geometry"])
        g = g[(g.is_mainstem == 0) | (g.n_bifurcations_upstream > 0)]
        g = g[g.intersects(geom.buffer(0.1))]
        info["GRIT分汊段数"] = int(len(g))
        r = pd.concat([r, gpd.GeoDataFrame({"GRADE": np.full(len(g), 4), "ORD_STRA": np.nan}, geometry=g.geometry.values, crs=g.crs).to_crs(r.crs)],
                      ignore_index=True)
    elif extra == "OSM":
        o = gpd.read_file(C.OSM_GPKG, layer=str(b.basin_id), columns=["waterway", "geometry"])
        o = o[o.intersects(geom.buffer(0.1))]
        info["OSM渠道段数"] = int(len(o)); info["OSM_waterway"] = o.waterway.value_counts().to_dict()
        r = pd.concat([r, gpd.GeoDataFrame({"GRADE": np.full(len(o), 5), "ORD_STRA": np.nan}, geometry=o.geometry.values, crs=o.crs).to_crs(r.crs)],
                      ignore_index=True)
    return gpd.GeoDataFrame(r, geometry="geometry", crs="EPSG:4326"), info, term_geoms


def node_sets(b):
    d = C.in_dir(b)
    s = pd.read_csv(d / "stations.csv")
    r = pd.read_csv(d / "reservoirs.csv")
    cols = ["NODE_UID", "NODE_TYPE", "NAME", "LON", "LAT", "AREA_KM2"]
    res = {th: r[r.CAP_MCM >= th][cols] for th in (1, 10, 100)}
    sets = {"main": res[10], "sta": pd.concat([res[10], s[~s.HOLDOUT][cols]], ignore_index=True),
            "cap1": res[1], "cap100": res[100]}
    hl = pd.read_csv(d / "hydrolakes.csv") if (d / "hydrolakes.csv").exists() else pd.DataFrame()
    if len(hl):
        # hl 方案：节点集与 main 相同（GDW CAP≥10 + 自动出口），但关联到 HydroLAKES（GDW.HYLAK_ID）的水库改用
        # HydroLAKES 出口点坐标（建在 HydroSHEDS 河网上）。实测 13 个流域的 HydroLAKES 水库全部已被 GDW 收录，无可新增节点
        pour = hl.dropna(subset=["GDW_UID"]).drop_duplicates("GDW_UID").set_index("GDW_UID")
        m = res[10].copy()
        k = m.NODE_UID.isin(pour.index)
        m.loc[k, "LON"] = m.loc[k, "NODE_UID"].map(pour.LON).values
        m.loc[k, "LAT"] = m.loc[k, "NODE_UID"].map(pour.LAT).values
        sets["hl"] = m
    return sets, s, r, hl


# ---------------- 验证与诊断 ----------------
def rowcol(df, base):
    rows, cols = lonlat_to_rowcol(df.LON, df.LAT, base["transform"], base["crs"])
    ok = (rows >= 0) & (rows < base["shape"][0]) & (cols >= 0) & (cols < base["shape"][1])
    return rows, cols, ok


def _nearest_hi_acc(ptr, acc, row0, col0, radius_m=3000.0, min_acc=1000.0, cell=240.0):
    """最近高汇流像元：半径内合法指针且 acc ≥ min_acc 的像元中取最近者，同距取汇流大者。"""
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


def validate_s16(df, base, ptr, acc, area_col):
    """独立验证吸附（不加面积引导），参数同 S16 T1：半径 3 km、acc ≥ 1000 像元（57.6 km²）。
    主口径 NEAREST = 最近高汇流像元（任务书"最近高汇流像元规则"）；
    对照口径 MAXACC = S16 T1 原规则（半径内最大汇流像元），列名带 _MAXACC 后缀。"""
    cfg = load_config(overrides={"snap": {"rule": "S16_MAX_ACC"}})
    sn = NodeSnapper(ptr, acc, cfg)
    rows, cols, ok = rowcol(df, base)
    out = []
    for i, r in enumerate(df.itertuples()):
        rep = getattr(r, area_col)
        rec = {"NODE_UID": r.NODE_UID}
        for suf, s in (("", _nearest_hi_acc(ptr, acc, int(rows[i]), int(cols[i])) if ok[i] else None),
                       ("_MAXACC", sn.snap(r.NODE_UID, int(rows[i]), int(cols[i])) if ok[i] else None)):
            a = s[2] * CELL_KM2 if s else np.nan
            e = (a - rep) / rep if s and rep > 0 else np.nan
            rec.update({f"AREA_DEM_KM2{suf}": a, f"REL_ERR{suf}": e, f"ERR_BIN{suf}": err_bin(e),
                        f"SNAP_DIST_M{suf}": s[3] if s else np.nan, f"MATCHED{suf}": s is not None})
        rec["UNMATCHED_REASON"] = "" if rec["MATCHED"] else ("网格外" if not ok[i] else "3km内无acc≥57.6km²像元")
        out.append(rec)
    return pd.DataFrame(out)


def snap_diag(df, base, ptr, acc, cfg):
    """建网节点（辅助）：C20_O3 面积引导前（最近河道像元）与引导后的面积误差。"""
    sn = NodeSnapper(ptr, acc, cfg, river_mask=base["river_mask"], order_raster=base["order"])
    rows, cols, ok = rowcol(df, base)
    out = []
    for i, r in enumerate(df.itertuples()):
        area = r.AREA_KM2 if np.isfinite(r.AREA_KM2) and r.AREA_KM2 > 0 else None
        g = sn.snap(r.NODE_UID, int(rows[i]), int(cols[i]), area, False, r.NODE_TYPE) if ok[i] else None
        n = sn._c20_o3(int(rows[i]), int(cols[i]), None, order_filter=False) if ok[i] else None
        rec = {"NODE_UID": r.NODE_UID, "NODE_TYPE": r.NODE_TYPE, "HAS_AREA": area is not None,
               "SNAP_MODE": g[4] if g else "无候选", "DIST_GUIDED_M": g[3] if g else np.nan,
               "DIST_NEAREST_M": n[3] if n else np.nan,
               "ERR_NEAREST": (n[2] * CELL_KM2 - area) / area if (n and area) else np.nan,
               "ERR_GUIDED": (g[2] * CELL_KM2 - area) / area if (g and area) else np.nan,
               "RESNAP": bool(g and g[4] == "C20_AREA_TOL")}
        out.append(rec)
    return pd.DataFrame(out)


def outlet_check(base, acc, mouth_xy, upland):
    a = np.where(base["inside"], acc, -1)
    k = int(np.nanargmax(a)); r, c = divmod(k, a.shape[1])
    tr = base["transform"]
    x, y = tr.c + (c + 0.5) * tr.a, tr.f + (r + 0.5) * tr.e
    lon, lat = rtf(base["crs"], "EPSG:4326", [x], [y])
    mx, my = rtf("EPSG:4326", base["crs"], [mouth_xy[0]], [mouth_xy[1]])
    return {"最大汇流像元经纬度": [round(lon[0], 4), round(lat[0], 4)], "最大汇流面积km2": float(a[r, c] * CELL_KM2),
            "HydroRIVERS出口UPLAND_SKM": upland, "面积比": float(a[r, c] * CELL_KM2 / upland),
            "距HydroRIVERS出口末端km": float(np.hypot(x - mx[0], y - my[0]) / 1000.0),
            **_endo_inflow(base, acc, upland, mx[0], my[0])}


def _endo_inflow(base, acc, upland, mx, my):
    """R6b：内流流域的终端汇从多处入湖，单个最大汇流像元只代表一条入流。另计"终端汇入流面积" =
    终止于流域终端汇 8 邻域的全部像元（无有效下游指针）的汇流之和，与 HydroRIVERS 终端河段 UPLAND_SKM 对照。
    流域终端汇 = 终端汇掩膜中离出口点最近的连通块（2026-11-03：次级终端汇另算，不计入）。外流流域不计。"""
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
    main = lab[rr[np.argmin(np.hypot(rr - r0, cc - c0))], cc[np.argmin(np.hypot(rr - r0, cc - c0))]]
    comp = lab == main
    near = ndimage.binary_dilation(comp, structure=np.ones((3, 3), bool)) & ~base["endo"]
    term = near & ~np.isin(ptr, VALID_CODES) & np.isfinite(acc) & (acc > 0)
    a = float(acc[term].sum() * CELL_KM2)
    return {"内流终端入流面积km2": a, "内流终端入流面积/HydroRIVERS": a / upland, "内流终端入流像元数": int(term.sum())}


def structure(res, units_n):
    a, dag = res["audit"], res["dag"]
    term = dag.DOWN_UID.str.startswith("__")
    G = nx.DiGraph(); G.add_nodes_from(dag.UP_UID)
    G.add_edges_from(dag.loc[~term, ["UP_UID", "DOWN_UID"]].itertuples(index=False, name=None))
    g = a["硬门槛"]
    cons = a["河网守恒"]
    return {"输入节点数": a["输入节点数"], "保留节点数": a["保留节点数"], "降重合并数": a["降重合并数"],
            "分区数": a["分区数"], "单元数": units_n,
            "四档": a["四档分布"], "解析率": 1 - g["G4_未解析比例"],
            "DAG无环": bool(nx.is_directed_acyclic_graph(G)), "DAG出度≤1": bool(dag.UP_UID.is_unique),
            "DAG行数": int(len(dag)), "入海终点数": int((dag.DOWN_UID == "__SEA__").sum()),
            "内陆汇终点数": int((dag.DOWN_UID == "__SINK__").sum()),
            "内流终端终点数": int((dag.DOWN_UID == "__ENDO__").sum()),
            "复核标记数": int(dag.NOTE.fillna("").str.contains("复核").sum()),
            "像元守恒": bool(cons["守恒"]), "逐单元守恒": bool(cons["逐单元守恒"]), "有效像元": cons["总有效像元"],
            "已解析像元": cons["已解析像元"], "未解析像元": cons["未解析像元"],
            "河网分支数": a["河网D8分支数"], "入海关系数": a["河网入海关系数"], "入内流终端关系数": a.get("河网入内流终端关系数", 0),
            "G1终端类型": g.get("G1_终端类型"),
            "门槛": g["各项通过"], "门槛全部通过": g["全部通过"], "G2": g["G2_边界外非海终点汇流比"], "G4": g["G4_未解析比例"],
            "G6": g["G6_D8_SINK节点"]}


def disk_gb(p):
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 3)


# ---------------- 主流程 ----------------
def run_base(b, base_name, skip, log, cfg_over=None, tag="", deep=6):
    t0 = time.time()
    din, d = C.in_dir(b), C.out_dir(b)   # R6b：输入（单元、节点）与输出分开；回归流域输入为 R3 只读目录
    d.mkdir(parents=True, exist_ok=True)
    units = gpd.read_file(din / "units.gpkg", layer="units")
    units_full = gpd.read_file(din / "units.gpkg", layer="units_full")
    # 单元先投影到底座同一 LAEA（build 中按同一流域质心公式生成），再逐要素 make_valid 只留面部分：
    # EPSG:4326 下有效的面投影后可能自相交，管线按 ZONE dissolve 时报拓扑错误（密西西比河实例）
    # Helper imported via 01_build_computing_units
#  polygonal
    crs = C.laea_for(b.geometry)
    units, units_full = [gpd.GeoDataFrame(u.drop(columns="geometry"), crs=crs,
                                          geometry=[polygonal(g) for g in u.to_crs(crs).geometry.make_valid()])
                         for u in (units, units_full)]
    has_sa = bool(units_full.SHARE_ALIKE.any())
    sets, sta, resv, hl = node_sets(b)
    # R3 统一配置：自动分区出口；出口豁免 10 km（= grid.buffer_km）；河口裁剪外扩 30 km（= 3×buffer_km 海面判定窗口）；
    # 出海通道搜索 100 km（2026-10-30，搜索实际限于读取窗口内）；次级内流汇作终端 ≥ 57.6 km²（2026-11-03 采纳），见 rowas_auto/config.py
    # R7b（2026-11-03）：分级扩展出海搜索档位 200/300/400 km（现行 100 km 建不成通道时才启用；判据为 config 默认 5.5 m）
    cfg = load_config(overrides={"zone_outlets": {"derive": True}, "conditioning": {"boundary_wall_mouth_exempt_km": 10.0, "mouth_clip_extend_km": 30.0,
                                                                                   "mouth_channel_max_km": 100.0,
                                                                                   "mouth_channel_tiers_km": [200.0, 300.0, 400.0],
                                                                                   "sea_mode": "coastline"},   # 2026-11-03 第四轮采纳
                                 "terminals": {"secondary_endorheic_min_up_km2": 57.6,
                                               "hybas_endo_sink_trigger": 12}})   # 2026-11-04 采纳：HydroBASINS lev12 ENDO = 2 触发次级终端汇
    if cfg_over:  # 敏感性运行：额外覆盖配置，输出目录与文件名带 tag，不覆盖正式结果
        from rowas_auto.config import _merge
        _merge(cfg, cfg_over)
    rivers, rinfo, term_geoms = load_rivers(b, None if base_name == "HR" else base_name, deep,
                                            cfg["terminals"]["secondary_endorheic_min_up_km2"], cfg["terminals"].get("hybas_endo_sink_trigger", 0))
    log(f"[{b.key}/{base_name}] 河流 {len(rivers)}，单元 {len(units)}，节点 main {len(sets['main'])} / sta {len(sets['sta'])}，"
        f"终端汇 {0 if term_geoms is None else len(term_geoms)}")
    tb = base_name + tag
    rec = {"流域": b.key, "底座": base_name, "河流": rinfo, "阶段耗时秒": {}, "方案": {}}
    t1 = time.time()
    out0 = d / f"{tb}_main"
    res = build_network(str(C.GEDTM_TIF), rivers, sets["main"], units, cfg, out0, log=log, keep_base=True, basin_geom=b.geometry,
                        mouth_ll=tuple(rinfo["出口末端经纬度"]), terminals=term_geoms,
                        basin_endorheic=bool(rinfo["内流终端"].get("内流")),
                        land_paths=LAND_PATHS if cfg["conditioning"].get("sea_mode", "edge") == "coastline" else None)
    base = res.pop("base")
    rec["阶段耗时秒"]["条件化+main"] = round(time.time() - t1, 1)
    rec["条件化"] = base["audit"]
    rec["方案"]["main"] = structure(res, len(units))
    del res; C.free_mem()
    scen = []
    if base_name == "HR" and not tag:
        scen = [s for s in ("sta", "cap1", "cap100", "hl") if s not in skip and s in sets] + (["full"] if has_sa and "full" not in skip else [])
    for sc in scen:
        t1 = time.time()
        nodes = sets["main"] if sc == "full" else sets[sc]
        u = units_full if sc == "full" else units
        od = d / f"{tb}_{sc}"
        r2 = network_on_base(base, nodes, u, cfg, od, log=log)
        write_outputs(r2, od)
        rec["方案"][sc] = structure(r2, len(u))
        rec["阶段耗时秒"][sc] = round(time.time() - t1, 1)
        log(f"[{b.key}/{base_name}] {sc} 完成 {rec['阶段耗时秒'][sc]} s，rss {C.mem_gb():.2f} GB")
        del r2; C.free_mem()
    # ---- 验证（同一底座，S16 T1 口径） ----
    t1 = time.time()
    with rasterio.open(base["ptr"]) as s:
        ptr = s.read(1)
    with rasterio.open(base["acc"]) as s:
        acc = s.read(1)
    rec["出口核对"] = outlet_check(base, acc, rinfo["出口末端经纬度"], rinfo["出口UPLAND_SKM"])
    hold = sta[sta.HOLDOUT]
    if len(hold):
        v = validate_s16(hold, base, ptr, acc, "AREA_KM2")
        v = hold[["NODE_UID", "SRC", "STRATUM", "AREA_KM2"]].merge(v, on="NODE_UID")
        v.insert(0, "流域", b.key); v.insert(1, "底座", tb)
        v.to_csv(d / f"验证_{tb}_留出站点.csv", index=False, encoding="utf-8-sig")
    rv = resv[resv.AREA_KM2 > 0].rename(columns={"AREA_KM2": "CATCH_SKM"})
    v = validate_s16(rv, base, ptr, acc, "CATCH_SKM")
    v = rv[["NODE_UID", "CAP_MCM", "CATCH_SKM", "INSTREAM"]].merge(v, on="NODE_UID")
    v.insert(0, "流域", b.key); v.insert(1, "底座", tb)
    if base_name == "HR" and not tag:
        dg = snap_diag(resv[resv.CAP_MCM >= 1], base, ptr, acc, cfg).add_prefix("C20_").rename(columns={"C20_NODE_UID": "NODE_UID"})
        v = v.merge(dg.drop(columns=["C20_NODE_TYPE"]), on="NODE_UID", how="left")
        bn = sta[~sta.HOLDOUT]
        ds = snap_diag(bn, base, ptr, acc, cfg)
        ds = bn[["NODE_UID", "SRC", "STRATUM"]].merge(ds, on="NODE_UID")
        dr = snap_diag(resv[resv.CAP_MCM >= 10], base, ptr, acc, cfg)
        dr.insert(1, "SRC", "GDW")
        diag = pd.concat([ds, dr], ignore_index=True)
        diag.insert(0, "流域", b.key)
        diag.to_csv(d / "建网节点吸附诊断.csv", index=False, encoding="utf-8-sig")
    v.to_csv(d / f"验证_{tb}_水库.csv", index=False, encoding="utf-8-sig")
    if len(hl):  # HydroLAKES 水库出口点：DEM 面积 vs Wshd_area（与 GDW CATCH_SKM 同为 HydroSHEDS 派生，非独立）
        hv = hl[hl.AREA_KM2 > 0]
        v = validate_s16(hv, base, ptr, acc, "AREA_KM2")
        v = hv[["NODE_UID", "GDW_UID", "VOL_MCM", "AREA_KM2", "IN_GDW"]].rename(columns={"AREA_KM2": "WSHD_AREA_KM2"}).merge(v, on="NODE_UID")
        v.insert(0, "流域", b.key); v.insert(1, "底座", tb)
        v.to_csv(d / f"验证_{tb}_HydroLAKES.csv", index=False, encoding="utf-8-sig")
    rec["阶段耗时秒"]["验证"] = round(time.time() - t1, 1)
    del ptr, acc, base; C.free_mem()
    rec["总耗时秒"] = round(time.time() - t0, 1)
    rec["磁盘GB_本底座目录"] = {p.name: disk_gb(p) for p in d.glob(f"{tb}_*") if p.is_dir()}
    C.dump_json(rec, d / f"运行记录_{tb}.json")
    log(f"[{b.key}/{base_name}] 完成，总耗时 {rec['总耗时秒']} s，出口核对 {rec['出口核对']}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--bases", default="HR")
    ap.add_argument("--skip-scen", default="")
    ap.add_argument("--main-only", action="store_true", help="R6b 回归：只跑 main 方案与验证（跳过 sta/cap1/cap100/hl/full）")
    ap.add_argument("--cfg", default="", help="敏感性：额外配置覆盖（JSON）")
    ap.add_argument("--tag", default="", help="敏感性：输出目录后缀")
    ap.add_argument("--deep-order", type=int, default=6, help="分级映射敏感性：ORD_STRA ≥ 该值烧深槽（默认 6）")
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
