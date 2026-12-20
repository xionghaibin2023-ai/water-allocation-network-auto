# -*- coding: utf-8 -*-
"""统一入口：build_network(dem, rivers, nodes, units, config) → nodes.gpkg / 弃水DAG.csv / 河网分支.csv / 审计.json

四件套输入（规范见 3_代码/输入规范.md）：
  dem    ：DEM 路径（任意 CRS，全球大文件按流域窗口读取）；
  rivers ：GeoDataFrame，含分级字段 GRADE（1 = 最高级，已由调用方按映射规则换算），线几何；
  nodes  ：DataFrame，NODE_UID/NODE_TYPE/NAME/LON/LAT，可选 AREA_KM2、ZONE；
  units  ：GeoDataFrame，UNIT_CODE/UNIT_NAME/ZONE，面几何。
可选：ocean（海面掩膜路径，与输出网格一致时直接用；否则由 DEM 自动判定）。
条件化步骤（S16 第六章的通用化）：窗口读取→等积投影重采样→边界外扩裁剪→海面判定→海缘排水出口→分级烧切→
Whitebox 填洼/D8/汇流。S16 中依赖 30 m 水体证据的出海候选廊道搜索不在本入口内，改为用通用门槛 G1–G7 审计底座。
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform as rtf, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage

from .config import load_config
from .pipeline import assign_zones, lonlat_to_rowcol, run_on_grids, write_outputs
from .zones import derive_zone_outlets, estuary_mask


def _laea(geom_ll):
    c = geom_ll.centroid
    return CRS.from_proj4(f"+proj=laea +lat_0={c.y:.4f} +lon_0={c.x:.4f} +datum=WGS84 +units=m +no_defs")


def _sea_channel(dem, ocean, r0, c0, cell, radius_km, elev_w):
    """出口像元 → 最近海边像元（与海面 8 邻接的有效陆地像元）的最小代价路径（scipy Dijkstra，8 邻接）。
    边权 = 步长 × (1 + 两端 max(高程, 0) 均值 / elev_w)，偏好低地；搜索限于出口点半径 radius_km 且在读取窗口内。
    返回 (路径掩膜 或 None, 审计 dict)。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rad = int(radius_km * 1000.0 / cell)
    r1, r2 = max(0, r0 - rad), min(dem.shape[0], r0 + rad + 1)
    c1, c2 = max(0, c0 - rad), min(dem.shape[1], c0 + rad + 1)
    z = dem[r1:r2, c1:c2]; oc = ocean[r1:r2, c1:c2]
    ok = np.isfinite(z) & ~oc
    target = ok & ndimage.binary_dilation(oc, structure=np.ones((3, 3), bool))
    if not target.any():
        return None, {"结果": "搜索范围内无海边像元"}
    h, w = z.shape
    idx = np.full(z.shape, -1, dtype=np.int64); idx[ok] = np.arange(int(ok.sum()))
    zc = np.where(ok, np.maximum(z, 0.0), 0.0)
    rows, cols, wts = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a_sl = (slice(0, h - dr), slice(max(0, -dc), w - max(0, dc)))
        b_sl = (slice(dr, h), slice(max(0, dc), w + min(0, dc)))
        m = ok[a_sl] & ok[b_sl]
        step = cell * (np.sqrt(2.0) if dr and dc else 1.0)
        wt = step * (1.0 + 0.5 * (zc[a_sl] + zc[b_sl]) / elev_w)
        ia, ib = idx[a_sl][m], idx[b_sl][m]
        rows += [ia, ib]; cols += [ib, ia]; wts += [wt[m], wt[m]]
    n = int(ok.sum())
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    src = int(idx[r0 - r1, c0 - c1])
    dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
    tid = idx[target]; td = dist[tid]
    if not np.isfinite(td).any():
        return None, {"结果": "出口与海边不连通"}
    k = int(tid[np.argmin(td)])
    path = []
    while k >= 0 and k != src:
        path.append(k); k = int(pred[k])
    path.append(src)
    flat = np.flatnonzero(ok)[np.array(path)]
    pr, pc = np.unravel_index(flat, z.shape)
    mask = np.zeros(dem.shape, bool); mask[pr + r1, pc + c1] = True
    steps = np.hypot(np.diff(pr), np.diff(pc)).sum() * cell / 1000.0
    return mask, {"结果": "已建通道", "通道长度km": round(float(steps), 2), "通道最高高程m": round(float(z[pr, pc].max()), 2),
                  "终点行列": [int(pr[0] + r1), int(pc[0] + c1)], "搜索半径km": radius_km}


def _read_across_antimeridian(src, b):
    """2026-11-03 追加：输出窗口在经纬度下跨 180° 经线（transform_bounds 返回 left > right）时，分别读 [left, 180] 与 [-180, right]
    两段拼接；经度改用 +pm=180 参考（lon' = lon − 180），使拼接后连续。全球经纬度栅格若比 360° 多一列（GEDTM：162,001 列，
    末列与首列覆盖同一经度带），西段去掉末列：GEDTM 末列与两侧相邻列高差中位约 75 m（异常列，R7b t27 实测），首列与第 2 列连续。
    不跨 180° 的窗口不进入本函数。"""
    from rasterio.windows import Window
    l, bot, r, top = b
    res = src.transform.a
    wW = from_bounds(l, bot, src.bounds.right, top, transform=src.transform).round_offsets().round_lengths()
    wE = from_bounds(src.bounds.left, bot, r, top, transform=src.transform).round_offsets().round_lengths()
    c0, r0, hh = int(wW.col_off), int(wW.row_off), int(wW.height)
    dup = 1 if abs((src.transform.c + src.width * res) - (src.transform.c + 360.0) - res) < 1e-6 else 0
    c1 = int(wE.col_off + wE.width)
    west = src.read(1, window=Window(c0, r0, src.width - c0 - dup, hh), boundless=True, fill_value=np.nan).astype("float32")
    east = src.read(1, window=Window(0, r0, max(c1, 1), hh), boundless=True, fill_value=np.nan).astype("float32")
    raw = np.hstack([west, east])
    x0 = src.transform.c + c0 * res - 180.0
    y0 = src.transform.f + r0 * src.transform.e
    tr = rasterio.transform.Affine(res, 0.0, x0, 0.0, src.transform.e, y0)
    return raw, tr, CRS.from_proj4("+proj=longlat +datum=WGS84 +pm=180 +no_defs")


def _bbox_parts(wb):
    """经纬度 bbox；跨 180° 时拆成两段（供矢量按 bbox 读取）。"""
    if wb[0] <= wb[2]:
        return [wb]
    return [(wb[0], wb[1], 180.0, wb[3]), (-180.0, wb[1], wb[2], wb[3])]


def condition_dem(dem_path, basin_ll, rivers, cfg, work: Path, log=print, ocean_path=None, grid=None, mouth_ll=None, terminals=None,
                  basin_endorheic=False, _probe=False, land_paths=None):
    """terminals：可选，内流终端汇几何列表（EPSG:4326；R6b 追加，见下文"内流终端"）。为 None 或空时与 R3 逐字节相同。
    _probe：R7b 内部用（分级扩展出海搜索的试探）：做到出海通道一步即返回 (通道审计, 通道高程统计)，不写文件、不跑 Whitebox。
    grid：可选 (crs, transform, shape)，指定输出网格（回归时与既有底座同网格逐像元对照；默认按流域自动生成）。
    mouth_ll：可选 (lon, lat)，流域出口点，供"出口豁免"（R3 追加，conditioning.boundary_wall_mouth_exempt_km > 0 时生效）。"""
    gc_, cc = cfg["grid"], cfg["conditioning"]
    cell = gc_["cell_m"]
    crs = _laea(basin_ll) if gc_["crs"] == "auto_laea" else CRS.from_user_input(gc_["crs"])
    basin = gpd.GeoSeries([basin_ll], crs="EPSG:4326").to_crs(crs)
    clip = basin.buffer(gc_["buffer_km"] * 1000.0)
    # 网格：clip 外再留 3 倍外扩作为海面判定的窗口
    if grid is not None:
        crs, transform, (height, width) = grid
        basin = gpd.GeoSeries([basin_ll], crs="EPSG:4326").to_crs(crs)
        clip = basin.buffer(gc_["buffer_km"] * 1000.0)
        x0, y0 = transform.c, transform.f - height * cell
    else:
        x0, y0, x1, y1 = clip.buffer(2 * gc_["buffer_km"] * 1000.0).total_bounds
        E = cc.get("mouth_clip_extend_km", 0.0)
        if E > 0 and mouth_ll is not None:  # R3：窗口须覆盖河口外扩圆并再留 2×buffer 判定海面
            mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
            m = (E + 2 * gc_["buffer_km"]) * 1000.0
            x0, y0, x1, y1 = min(x0, mx[0] - m), min(y0, my[0] - m), max(x1, mx[0] + m), max(y1, my[0] + m)
        x0, y0 = np.floor(x0 / cell) * cell, np.floor(y0 / cell) * cell
        width, height = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
        transform = rasterio.transform.from_origin(x0, y0 + height * cell, cell, cell)
    with rasterio.open(dem_path) as src:
        b = transform_bounds(crs, src.crs, x0, y0, x0 + width * cell, y0 + height * cell, densify_pts=21)
        if b[0] > b[2] and src.crs.is_geographic:   # 窗口跨 180° 经线（2026-11-03 追加；不跨时走原代码路径）
            raw, src_tr, src_crs = _read_across_antimeridian(src, b)
            if src.nodata is not None:
                raw[raw == src.nodata] = np.nan
            raw[np.abs(raw) > 1e6] = np.nan
            log("DEM 窗口跨 180° 经线：分两段读取后拼接（+pm=180 参考）")
        else:
            win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
            raw = src.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
            if src.nodata is not None:
                raw[raw == src.nodata] = np.nan
            raw[np.abs(raw) > 1e6] = np.nan
            src_tr = src.window_transform(win)
            src_crs = src.crs
    log(f"DEM 窗口 {raw.shape}（按窗口读取，未载入全球文件）")
    dem = np.full((height, width), np.nan, dtype="float32")
    reproject(raw, dem, src_transform=src_tr, src_crs=src_crs, dst_transform=transform, dst_crs=crs,
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    del raw
    unit = cfg.get("dem_unit_scale", 1.0)
    dem *= unit
    shape = dem.shape
    inside = rasterize([(g, 1) for g in clip], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
    basin_mask = rasterize([(g, 1) for g in basin], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
    # R3 追加"河口裁剪外扩"：出口点半径 mouth_clip_extend_km 内并入裁剪范围，使出口到 DEM 海面之间的陆地有效。
    # 科罗拉多河、墨累-达令河的 DEM 海面在 10 km 外扩之外，主干出流域后止于裁剪边界（非海终点），G1/G2/G3 失败
    clip_extend_cells = 0
    E = cc.get("mouth_clip_extend_km", 0.0)
    if E > 0 and mouth_ll is not None:
        mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
        mr, mc = (my[0] - transform.f) / transform.e, (mx[0] - transform.c) / transform.a
        rr_, cc_ = np.ogrid[:shape[0], :shape[1]]
        disk = np.hypot(rr_ - mr, cc_ - mc) * cell <= E * 1000.0
        clip_extend_cells = int((disk & ~inside).sum())
        inside |= disk
        del disk
    # ---- 海面：窗口内 NoData ∪ 高程 ≤ 海平面，且与窗口边界连通（内部孔洞不是海） ----
    if ocean_path:
        with rasterio.open(ocean_path) as s:
            ocean = s.read(1) == 1
    else:
        cand = ~np.isfinite(dem) | (dem <= cc["sea_level_m"])
        lab, _ = ndimage.label(cand, structure=np.ones((3, 3), bool))
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        ocean = np.isin(lab, edge[edge > 0])
        # 海面定义（2026-11-03 追加，待评估，默认 "edge" = 现行行为不变）：
        #   "ocean_anchor"：只保留含"与窗口边界连通的 NoData（GEDTM 海洋为 NoData）"的连通块，去掉只靠 ≤0 m 触边的河口斑块；
        #   "coastline"：海面 = HydroSHEDS 陆地面（land_paths，HydroBASINS lev01）之外，与窗口无关。
        mode = cc.get("sea_mode", "edge")
        if mode == "ocean_anchor":
            nd = ~np.isfinite(dem)
            lab2, _ = ndimage.label(nd, structure=np.ones((3, 3), bool))
            e2 = np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))
            anchor = np.isin(lab2, e2[e2 > 0]); del lab2
            keep = np.unique(lab[anchor & ocean])
            ocean = np.isin(lab, keep[keep > 0])
        elif mode == "coastline" and land_paths:
            from shapely.geometry import box
            wb = transform_bounds(crs, "EPSG:4326", x0, y0, x0 + width * cell, y0 + height * cell, densify_pts=21)
            land = np.zeros(shape, bool)
            for p in land_paths:
                for wbp in _bbox_parts(wb):   # 跨 180° 时分两段读（不跨时只有一段，与原行为相同）
                    lg = gpd.read_file(p, bbox=wbp, engine="pyogrio")
                    if len(lg):
                        lg = gpd.GeoSeries([g.intersection(box(*wbp).buffer(0.5)) for g in lg.set_crs("EPSG:4326", allow_override=True).geometry],
                                           crs="EPSG:4326").to_crs(crs)
                        land |= rasterize([(g, 1) for g in lg if not g.is_empty], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
            ocean = ~land
        del lab
    # R6b 追加"内流终端"（2026-11-02）：调用方按数据字段给出流域终端汇（HydroRIVERS 流域出口河段 ENDORHEIC = 1 时，
    # 取与其末端相交的 HydroLAKES 湖面，无湖时取末端点）。终端汇像元并入"海面"掩膜：条件化 DEM 中为 NoData，
    # 填洼与 D8 把它当作出口；边界加墙的 2 km 近海豁免同样作用于终端汇（墙在终端汇处豁免）；出海通道搜索
    # 因出口点离"海面"≤ 2 km 而不触发。终端汇另存 endo 掩膜，供弃水 DAG / 河网分支把终端标为 __ENDO__。
    endo = None
    if terminals:
        tg = gpd.GeoSeries(list(terminals), crs="EPSG:4326").to_crs(crs)
        tg = tg.where(~tg.geom_type.isin(["Point", "MultiPoint"]), tg.buffer(cell))  # 末端点 → 1 像元半径
        endo = rasterize([(g, 1) for g in tg], out_shape=shape, transform=transform, fill=0, dtype="uint8", all_touched=True) == 1
        inside |= endo
        ocean = ocean | endo
    # R3 追加"出海通道搜索"（2026-10-30）：出口点离海面 > 近海豁免距离时，在 DEM 上求出口点到海的最小代价路径，
    # 路径并入裁剪范围、按 1 级河道烧切、路径两侧不加墙。触发只看几何距离，与门槛结果无关。
    # 起因：墨累-达令河的 HydroRIVERS 干流止于亚历山德里娜湖入口，距 GEDTM 海面 44.8 km，真正河口在湖下游
    channel, ch_audit = None, {"触发": False}
    Rch = cc.get("mouth_channel_max_km", 0.0)
    if Rch > 0 and mouth_ll is not None:
        mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
        r0, c0 = int((my[0] - transform.f) / transform.e), int((mx[0] - transform.c) / transform.a)
        if 0 <= r0 < shape[0] and 0 <= c0 < shape[1] and np.isfinite(dem[r0, c0]) and not ocean[r0, c0]:
            d_sea = float(ndimage.distance_transform_edt(~ocean)[r0, c0]) * cell / 1000.0
            ch_audit["出口到海面距离km"] = round(d_sea, 2)
            if d_sea > cc["boundary_wall_sea_exempt_km"]:
                channel, info = _sea_channel(dem, ocean, r0, c0, cell, Rch, cc.get("mouth_channel_elev_weight_m", 1.0))
                ch_audit.update({"触发": True, **info})
                if channel is not None:
                    inside |= ndimage.binary_dilation(channel, structure=np.ones((3, 3), bool))
    if _probe:
        zs = dem[channel] if channel is not None else None
        return ch_audit, ({"通道高程P95m": round(float(np.percentile(zs, 95)), 2), "通道高程均值m": round(float(zs.mean()), 2),
                           "网格": [int(shape[0]), int(shape[1])]} if zs is not None else {"网格": [int(shape[0]), int(shape[1])]})
    # R7b 追加"分级扩展出海搜索"（2026-11-03）：现行档位触发后仍建不成通道（长河口湾：DEM 把湾内水面记为 >0 m 的陆地，
    # 海面远在现行半径之外）时，按 mouth_channel_tiers_km 逐档放大河口裁剪外扩与通道搜索半径（读取窗口随之放大），
    # 每档先试探到通道一步；通道最高高程 ≤ mouth_channel_tier_max_elev_m（低平水面湾，而非翻越陆地）的第一档即采纳，
    # 用该档配置完整重做条件化。全部档位失败时按现行档位继续（结果与现行相同），审计记录失败模式。
    # 默认 tiers = [] 不进入本分支；现行档位建成通道或不触发的流域不受影响。
    tiers = sorted(float(t) for t in (cc.get("mouth_channel_tiers_km") or []) if float(t) > Rch)
    if tiers and channel is None and ch_audit.get("触发"):
        thr = float(cc.get("mouth_channel_tier_max_elev_m", 5.5))
        ladder = []
        for T in tiers:
            sub = copy.deepcopy(cfg)
            sub["conditioning"].update({"mouth_clip_extend_km": max(float(E), T), "mouth_channel_max_km": T, "mouth_channel_tiers_km": []})
            a, st = condition_dem(dem_path, basin_ll, rivers, sub, work, log=log, ocean_path=ocean_path, grid=grid, mouth_ll=mouth_ll,
                                  terminals=terminals, basin_endorheic=basin_endorheic, _probe=True, land_paths=land_paths)
            ok = a.get("结果") == "已建通道" and float(a["通道最高高程m"]) <= thr
            ladder.append({"档位km": T, "外扩km": max(float(E), T), **{k: v for k, v in a.items() if k != "触发"}, **st, "判据通过": bool(ok)})
            log(f"分级扩展出海搜索：档位 {T} km → {ladder[-1]}")
            if ok:
                del dem, inside, basin_mask, ocean
                res = condition_dem(dem_path, basin_ll, rivers, sub, work, log=log, ocean_path=ocean_path, grid=grid, mouth_ll=mouth_ll,
                                    terminals=terminals, basin_endorheic=basin_endorheic, land_paths=land_paths)
                res["audit"]["出海通道"]["分级扩展"] = {"现行档位km": Rch, "判据_通道最高高程上限m": thr, "逐档试探": ladder,
                                                     "采纳档位km": T, "结果": "采纳"}
                return res
        fail = "上限内无海边像元" if all(x.get("结果") != "已建通道" for x in ladder) else "通道最高高程超判据"
        ch_audit["分级扩展"] = {"现行档位km": Rch, "判据_通道最高高程上限m": thr, "逐档试探": ladder, "采纳档位km": None,
                              "结果": "未采纳", "失败模式": fail}
    land = inside & np.isfinite(dem) & ~ocean
    # 内部 NoData 孔洞最近邻填平
    holes = inside & ~np.isfinite(dem) & ~ocean
    if holes.any():
        idx = ndimage.distance_transform_edt(~np.isfinite(dem), return_distances=False, return_indices=True)
        dem[holes] = dem[idx[0][holes], idx[1][holes]]
        land |= holes
        del idx
    # ---- 海缘排水出口 ----
    near_sea = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool)) & land
    drain = near_sea & (dem < cc["edge_outlet_max_elev_m"])
    # ---- 分级烧切 ----
    burn = np.zeros(shape, dtype="float32")
    river_mask = np.zeros(shape, bool)
    order = None
    if rivers is not None and len(rivers):
        rv = rivers.to_crs(crs)
        if "ORD_STRA" in rv:  # 逐像元记录最大 Strahler 序（C20_O3 无面积节点的候选过滤）
            order = np.zeros(shape, dtype="int16")
            for o in sorted(rv.ORD_STRA.dropna().astype(int).unique()):
                m = rasterize([(g, 1) for g in rv[rv.ORD_STRA == o].geometry], out_shape=shape, transform=transform,
                              fill=0, dtype="uint8") == 1
                order[m] = np.maximum(order[m], o)
        for grade, depth in sorted(cc["burn_depth_by_grade_m"].items(), key=lambda kv: -int(kv[0])):
            sel = rv[rv.GRADE.astype(int) == int(grade)]
            if len(sel):
                m = rasterize([(g, 1) for g in sel.geometry], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
                burn[m] = np.maximum(burn[m], depth)
                river_mask |= m
    river_mask &= land
    if channel is not None:  # 出海通道按 1 级河道深度烧切
        ch = channel & land & ~drain
        burn[ch] = np.maximum(burn[ch], float(cc["burn_depth_by_grade_m"]["1"]))
        river_mask |= ch
    # ---- 河口接海（2026-10-29）：度为 1 的河流末端若离海缘出口 ≤ mouth_connect_max_km，沿直线烧切到最近出口 ----
    n_conn, conn_cells = 0, 0
    if cc.get("mouth_connect_max_km", 0) > 0 and rivers is not None and len(rivers) and drain.any():
        from scipy.spatial import cKDTree
        from rasterio.transform import rowcol
        dr = np.argwhere(drain); tree = cKDTree(dr)
        ends = {}
        for geom, gr in zip(rv.geometry, rv.GRADE.astype(int)):
            parts = getattr(geom, "geoms", [geom])
            for ln in parts:
                cs = list(ln.coords)
                for pt in (cs[0], cs[-1]):
                    k = (round(pt[0]), round(pt[1]))
                    d0, g0 = ends.get(k, (0, 9))
                    ends[k] = (d0 + 1, min(g0, gr))
        lim = cc["mouth_connect_max_km"] * 1000.0 / cell
        for (x, y), (deg, gr) in ends.items():
            if deg != 1:
                continue
            r, c = rowcol(transform, x, y)
            if not (0 <= r < shape[0] and 0 <= c < shape[1]) or not land[r, c]:
                continue
            dist, j = tree.query((r, c))
            if dist <= 1.5 or dist > lim:
                continue
            tr_, tc_ = dr[j]
            n = int(np.ceil(dist)) + 1
            rr = np.round(np.linspace(r, tr_, n)).astype(int); cc_ = np.round(np.linspace(c, tc_, n)).astype(int)
            m = land[rr, cc_] & ~drain[rr, cc_]
            depth = float(cc["burn_depth_by_grade_m"].get(str(gr), 6.0))
            burn[rr[m], cc_[m]] = np.maximum(burn[rr[m], cc_[m]], depth)
            river_mask[rr[m], cc_[m]] = True
            n_conn += 1; conn_cells += int(m.sum())
    est = estuary_mask(np.nan_to_num(dem, nan=1e9), land, ocean, cell, cc["estuary_max_dist_to_sea_km"], cc["estuary_max_elev_m"])
    out = np.where(land, dem - burn * river_mask, -32768.0).astype("float32")
    out[drain] = -1000.0
    # ---- 流域边界加墙（2026-10-29）：流域外侧一圈陆地像元加高，近海豁免；本流域水只能入海，邻流域水仍可从裁剪边界流出 ----
    wall_cells = mouth_exempt = 0
    if cc.get("boundary_wall_m", 0) > 0:
        ring = ndimage.binary_dilation(basin_mask, structure=np.ones((3, 3), bool)) & ~basin_mask & land & ~drain
        k = max(1, int(round(cc["boundary_wall_sea_exempt_km"] * 1000.0 / cell)))
        near = ndimage.binary_dilation(ocean | drain, structure=np.ones((3, 3), bool), iterations=k)
        ring &= ~near
        # R3 追加"出口豁免"：流域出口点（调用方给出，R3 取 HydroRIVERS 干流出口河段末端）半径 R km 内不加墙。
        # HydroBASINS 流域面止于 HydroSHEDS 海岸线，与 DEM 判定的海面可相距数公里（湄南河实例），此时墙会横截河口
        mouth_exempt = 0
        R = cc.get("boundary_wall_mouth_exempt_km", 0.0)
        if R > 0 and mouth_ll is not None:
            mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
            mr, mc = (my[0] - transform.f) / transform.e, (mx[0] - transform.c) / transform.a
            rr_, cc2 = np.nonzero(ring)
            hit = np.hypot(rr_ - mr, cc2 - mc) * cell <= R * 1000.0
            ring[rr_[hit], cc2[hit]] = False
            mouth_exempt = int(hit.sum())
        if channel is not None:  # 出海通道两侧 1 格不加墙
            ch_d = ndimage.binary_dilation(channel, structure=np.ones((3, 3), bool))
            ch_audit["通道豁免墙像元"] = int((ring & ch_d).sum())
            ring &= ~ch_d
        out[ring] += cc["boundary_wall_m"]
        wall_cells = int(ring.sum())
        del ring, near
    prof = {"driver": "GTiff", "height": shape[0], "width": shape[1], "count": 1, "dtype": "float32",
            "crs": crs, "transform": transform, "nodata": -32768.0, "compress": "lzw", "tiled": True}
    work.mkdir(parents=True, exist_ok=True)
    p_dem = work / "dem_conditioned.tif"
    with rasterio.open(p_dem, "w", **prof) as d:
        d.write(out, 1)
    del out
    import whitebox
    wbt = whitebox.WhiteboxTools(); wbt.verbose = False
    p_fill, p_ptr, p_acc = work / "dem_filled.tif", work / "d8_pointer.tif", work / "acc.tif"
    for p in (p_fill, p_ptr, p_acc):
        if p.exists():
            p.unlink()
    assert wbt.fill_depressions(str(p_dem), str(p_fill), fix_flats=True) == 0
    assert wbt.d8_pointer(str(p_fill), str(p_ptr), esri_pntr=False) == 0
    assert wbt.d8_flow_accumulation(str(p_fill), str(p_acc), out_type="cells") == 0
    audit = {"投影": crs.to_proj4(), "网格": [int(shape[0]), int(shape[1])], "像元m": cell,
             "有效陆地像元": int(land.sum()), "海面像元": int(ocean.sum()), "孔洞填平像元": int(holes.sum()),
             "海缘排水出口像元": int(drain.sum()), "烧切河流像元": int(river_mask.sum()),
             "河口接海连通线数": n_conn, "河口接海烧切像元": conn_cells, "流域边界加墙像元": wall_cells, "出口豁免像元": mouth_exempt, "河口裁剪外扩像元": clip_extend_cells, "出海通道": ch_audit,
             "河口区自动掩膜像元(R-E1，仅审计，通用条件化未做纵剖面单调化)": int(est.sum()),
             "DEM高程范围m": [float(np.nanmin(dem[land])), float(np.nanmax(dem[land]))]}
    if endo is not None:
        audit["内流终端"] = {"终端汇个数": len(terminals), "终端汇像元": int(endo.sum())}
    if cc.get("sea_mode", "edge") != "edge":   # 默认 edge 不写此键，审计与现行逐字节相同
        audit["海面定义"] = cc["sea_mode"]
    return {"ptr": p_ptr, "acc": p_acc, "ocean": ocean, "inside": inside, "drain": drain, "river_mask": river_mask, "basin_mask": basin_mask, "order": order,
            "crs": crs, "transform": transform, "shape": shape, "audit": audit, "endo": endo,
            "endo_basin": bool(basin_endorheic and endo is not None)}


def build_network(dem, rivers, nodes, units, config=None, out_dir="out", ocean=None, log=print, keep_base=False,
                  basin_geom=None, mouth_ll=None, terminals=None, basin_endorheic=False, land_paths=None):
    """R3 追加两个可选参数：
    keep_base=True：返回值附带条件化底座 res["base"]，供同一底座换节点集调用 network_on_base；
    basin_geom：流域边界（EPSG:4326 面）。给出时不再对单元做 union_all（单元数可超过 5,000）；
    mouth_ll：流域出口点 (lon, lat)，传给 condition_dem 的"出口豁免"；
    terminals：R6b 追加，内流终端汇几何（EPSG:4326），传给 condition_dem；None = R3 行为；
    basin_endorheic：流域终端本身为内流终端时为真（孤立 / 异常终端节点挂 __ENDO__）；外流流域的次级终端汇不影响流域终端。"""
    t0 = time.time()
    cfg = config if isinstance(config, dict) else load_config(config)
    out_dir = Path(out_dir); work = out_dir / "_底座"
    units = units.copy()
    if basin_geom is not None:
        basin_ll = basin_geom
    else:
        basin_ll = units.to_crs("EPSG:4326").union_all() if len(units) < 5000 else None
    assert basin_ll is not None, "单元数过多，请先按分区分块，或传入 basin_geom"
    base = condition_dem(dem, basin_ll, rivers, cfg, work, log=log, ocean_path=ocean, mouth_ll=mouth_ll, terminals=terminals,
                         basin_endorheic=basin_endorheic, land_paths=land_paths)
    log(f"条件化完成：{base['audit']}")
    res = network_on_base(base, nodes, units, cfg, out_dir, log=log)
    res["audit"]["总耗时秒"] = round(time.time() - t0, 1)
    write_outputs(res, out_dir)
    if keep_base:
        res["base"] = base
    return res


def network_on_base(base, nodes, units, cfg, out_dir, log=print):
    """build_network 中条件化之后的部分（R3 拆出，逻辑未改）：分区出口派生 → run_on_grids。不写出文件。"""
    t0 = time.time()
    work = Path(out_dir) / "_底座"
    nodes = nodes.copy()
    if "ZONE" not in nodes or nodes.ZONE.isna().all():
        nodes["ZONE"] = assign_zones(nodes, units, "ZONE")
    nodes["ZONE"] = nodes.ZONE.fillna("").astype(str)
    # ---- 分区出口自动派生（R-O1） ----
    if cfg["zone_outlets"]["derive"]:
        with rasterio.open(base["ptr"]) as s:
            ptr = s.read(1)
        with rasterio.open(base["acc"]) as s:
            acc = s.read(1)
        zones = units.to_crs(base["crs"]).dissolve("ZONE").reset_index()
        zid = {z: i + 1 for i, z in enumerate(zones.ZONE)}
        zr = rasterize([(g, zid[z]) for g, z in zip(zones.geometry, zones.ZONE)], out_shape=base["shape"],
                       transform=base["transform"], fill=0, dtype="int32")
        cell_km2 = (cfg["grid"]["cell_m"] / 1000) ** 2
        outs = derive_zone_outlets(ptr, acc, zr, cfg["zone_outlets"]["min_acc_km2"] / cell_km2,
                                   cfg["zone_outlets"]["min_share_of_zone_max"])
        inv = {v: k for k, v in zid.items()}
        tr = base["transform"]
        xs = [tr.c + (c + 0.5) * tr.a for _, r, c, *_ in outs]
        ys = [tr.f + (r + 0.5) * tr.e for _, r, c, *_ in outs]
        lon, lat = rtf(base["crs"], "EPSG:4326", xs, ys)
        zo = pd.DataFrame({"NODE_UID": [f"ZOUT_{inv[z]}_{k:02d}" for z, _, _, _, k, _ in outs],
                           "NODE_TYPE": "ARTIFICIAL_SECTION",
                           "NAME": [f"{inv[z]} 出口({k})" for z, _, _, _, k, _ in outs],
                           "LON": lon, "LAT": lat, "ZONE": [inv[z] for z, *_ in outs], "FIXED_CELL": True})
        nodes = pd.concat([nodes, zo], ignore_index=True)
        log(f"分区出口自动派生 {len(zo)} 个（{len(zid)} 个分区）")
        del ptr, acc, zr
    rows, cols = lonlat_to_rowcol(nodes.LON, nodes.LAT, base["transform"], base["crs"])
    ok = (rows >= 0) & (rows < base["shape"][0]) & (cols >= 0) & (cols < base["shape"][1])
    dropped_outside = nodes.loc[~ok, "NODE_UID"].tolist()
    nodes = nodes[ok].copy(); nodes["ROW"], nodes["COL"] = rows[ok], cols[ok]
    if "FIXED_CELL" not in nodes:
        nodes["FIXED_CELL"] = False
    nodes["FIXED_CELL"] = nodes.FIXED_CELL.fillna(False).astype(bool)
    res = run_on_grids(base["ptr"], base["acc"], base["ocean"] | base["drain"], base["river_mask"], nodes.reset_index(drop=True),
                       units, cfg, work, boundary_mask=base["basin_mask"], dedup=True, log=log, order_raster=base["order"],
                       endo_mask=base.get("endo"), endo_basin=base.get("endo_basin", False))
    res["audit"].update({"条件化": base["audit"], "网格外节点(未参与)": dropped_outside,
                         "配置": cfg, "总耗时秒": round(time.time() - t0, 1)})
    return res
