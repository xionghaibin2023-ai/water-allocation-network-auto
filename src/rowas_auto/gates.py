# -*- coding: utf-8 -*-
"""出海选线七项硬门槛的通用化（S16 21 号 hard_gate 的去长江化版本）。

S16 原门槛 → 通用门槛：
  ①四主干（向家坝/汉口/大通/武阳区出口(1)）全部入海 → G1 汇流量前 k 的已解析节点全部最终入海；
  ②里下河窗口（经纬度框）非海终点汇流 < 1000 万像元 → G2 流域边界外的非海终点汇流 < f × 全域最大汇流；
  ③非海终点汇流 < max(100 万像元, 5% 全域最大) → G3 同式，绝对项改为面积（km²）以与分辨率无关；
  ④⑤解析 ≥ 419 / 未解析 ≤ 19 → G4 未解析 ≤ p × 节点数；
  ⑥D8_SINK ≤ 1 → G6 D8_SINK 节点 ≤ max(1, q × 节点数)；
  ⑦节点总数 = 唯一 UID = 438 → G7 节点总数 = 输入节点数且 UID 唯一。
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from .grid import D8_OFFSET, VALID_CODES


def raster_terminal_metrics(ptr, acc, ocean, boundary_mask=None, land_valid=None, ptr_nodata=-32768,
                            ptr_path=None, work=None, leak_min_frac=0.01):
    """非海终点 = 陆地有效区内无 D8 编码且不与海相邻的像元（与 S16 18 号 scenario_hydrologic_audit 同口径）。
    返回全域最大汇流、非海终点最大汇流、流域边界外非海终点最大汇流。"""
    from scipy import ndimage
    if land_valid is None:
        land_valid = ptr != ptr_nodata
    ocean_near = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
    term = land_valid & ~np.isin(ptr, VALID_CODES) & ~ocean_near
    a = acc.astype("float64")
    ok = np.isfinite(a) & (a > -30000)
    gmax = float(a[ok].max())
    tv = np.where(term & ok, a, -1.0)
    out = {"global_max_acc": gmax, "non_ocean_terminal_cells": int(term.sum()),
           "non_ocean_terminal_max_acc": float(max(tv.max(), 0.0))}
    if boundary_mask is not None:
        to = np.where(~boundary_mask, tv, -1.0)
        out["outside_non_ocean_max_acc_raw"] = float(max(to.max(), 0.0))   # 2026-10-29 前的 G2 口径
        cut_edge = ndimage.binary_dilation(~land_valid & ~ocean_near, structure=np.ones((3, 3), bool))
        out["cut_edge_terminal_cells"] = int((term & cut_edge).sum())
        # G2（2026-10-29 第二次修订）：只计流域内来水。对汇流 ≥ leak_min_frac×全域最大 的流域外非海终点，
        # 用 Whitebox watershed 求其上游，统计其中落在流域内的像元数；邻流域流出裁剪范围的终点因此不计，
        # 本流域主干流出裁剪范围则照计。无 ptr_path 时退回旧口径（偏保守）。
        out["outside_non_ocean_max_acc"] = out["outside_non_ocean_max_acc_raw"]
        if ptr_path is not None and work is not None:
            cand = np.argwhere((to >= leak_min_frac * gmax) & (to > 0))
            out["G2_候选终点数"] = int(len(cand))
            leak = 0.0
            if len(cand):
                import rasterio, whitebox
                work = Path(work); work.mkdir(parents=True, exist_ok=True)
                with rasterio.open(ptr_path) as s:
                    prof = s.profile
                pour = np.zeros(ptr.shape, "int32")
                for k, (r, c) in enumerate(cand, 1):
                    pour[r, c] = k
                prof.update(dtype="int32", nodata=0, compress="lzw")
                pp, wp = work / "_G2_pour.tif", work / "_G2_ws.tif"
                with rasterio.open(pp, "w", **prof) as d:
                    d.write(pour, 1)
                del pour
                wbt = whitebox.WhiteboxTools(); wbt.verbose = False
                assert wbt.watershed(str(ptr_path), str(pp), str(wp), esri_pntr=False) == 0
                with rasterio.open(wp) as s:
                    ws = s.read(1)
                lab = np.where(boundary_mask & (ws > 0) & (ws <= len(cand)), ws, 0).astype("int64")
                cnt = np.bincount(lab.ravel(), minlength=len(cand) + 1)[1:]
                del ws, lab
                out["G2_各候选流域内来水像元"] = [[int(r), int(c), float(a[r, c]), int(n)] for (r, c), n in zip(cand, cnt)]
                leak = float(cnt.max())
            out["outside_non_ocean_max_acc"] = leak
    return out


def pixel_terminal(ptr, ocean_near, ocean, r, c, max_steps=2_000_000):
    """忽略节点的逐格追踪，返回终端类型：SEA_TERMINAL / D8_SINK / OFFGRID / LOOP。"""
    n_rows, n_cols = ptr.shape
    seen = set()
    for _ in range(max_steps):
        v = int(ptr[r, c])
        if v not in D8_OFFSET:
            return "SEA_TERMINAL" if ocean_near[r, c] else "D8_SINK"
        dr, dc = D8_OFFSET[v]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n_rows and 0 <= nc < n_cols):
            return "SEA_TERMINAL" if ocean_near[r, c] else "OFFGRID"
        if ocean[nr, nc]:
            return "SEA_TERMINAL"
        if (nr, nc) in seen:
            return "LOOP"
        seen.add((nr, nc))
        r, c = nr, nc
    return "TRACE_LIMIT"


def node_terminal_status(edges_by_src: dict, start: str, max_hops=100000):
    """沿节点 DAG 下行到终端，返回最终终端状态。edges_by_src: uid -> (status, target)。"""
    seen, u = set(), start
    while u not in seen and len(seen) < max_hops:
        seen.add(u)
        st, tgt = edges_by_src.get(u, ("UNRESOLVED", None))
        if tgt:
            u = tgt
            continue
        return st
    return "LOOP"


def gate_verdict(n_input, n_unique, resolved, unresolved, d8_sink_nodes, topk_status, raster, cfg_g, cell_km2):
    """返回 (是否全部通过, 明细)。topk_status: [(uid, 最终终端状态), ...]。"""
    gmax = raster["global_max_acc"]
    abs_cells = cfg_g["non_ocean_abs_cells"]
    thr = max(abs_cells, cfg_g["non_ocean_rel_frac"] * gmax)
    detail = {
        "G1_前k汇流节点全部入海": all(s == "SEA_TERMINAL" for _, s in topk_status),
        "G2_边界外非海终点汇流比": (raster.get("outside_non_ocean_max_acc", np.nan) / gmax) if gmax else np.nan,
        "G3_非海终点最大汇流": raster["non_ocean_terminal_max_acc"],
        "G3_门槛": thr,
        "G4_未解析比例": unresolved / n_input if n_input else np.nan,
        "G6_D8_SINK节点": d8_sink_nodes,
        "G7_节点覆盖": (n_unique == n_input),
    }
    passes = {
        "G1": detail["G1_前k汇流节点全部入海"],
        "G2": (not np.isfinite(detail["G2_边界外非海终点汇流比"])) or detail["G2_边界外非海终点汇流比"] < cfg_g["outside_leak_max_frac"],
        "G3": detail["G3_非海终点最大汇流"] < thr,
        "G4": detail["G4_未解析比例"] <= cfg_g["max_unresolved_frac"],
        "G6": d8_sink_nodes <= max(1, int(cfg_g["max_sink_nodes_frac"] * n_input)),
        "G7": detail["G7_节点覆盖"],
    }
    detail["topk"] = topk_status
    detail["各项通过"] = passes
    detail["全部通过"] = all(passes.values())
    return detail["全部通过"], detail


def evaluate_gates(ptr, acc, ocean, nodes, states, edges, boundary_mask, cfg, ptr_path=None, work=None, endo=None):
    """endo：R6b 追加，内流终端汇掩膜（已并入 ocean）。G1 判据变为"前 k 节点到达海或流域的数据定义终端"，
    判定逻辑不变（终端汇在 ocean 中）；给出 endo 时另记各前 k 节点到达的是海还是内流终端（仅审计）。"""
    from scipy import ndimage
    g = cfg["gates"]
    raster = raster_terminal_metrics(ptr, acc, ocean, boundary_mask, ptr_path=ptr_path, work=work,
                                     leak_min_frac=g["outside_leak_max_frac"])
    t1 = states[~states.SNAP_MODE.isin(["T2", "T3", ""]) & states.SNAP_MODE.notna()]
    top = t1.sort_values("ROUTE_ACC", ascending=False).head(g["top_k_trunk"])
    on = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
    topk = [(r.NODE_UID, pixel_terminal(ptr, on, ocean, int(r.ROUTE_ROW), int(r.ROUTE_COL))) for r in top.itertuples()]
    n = len(nodes)
    sinks = int((edges.TRACE_STATUS == "D8_SINK").sum())
    cell_km2 = (cfg["grid"]["cell_m"] / 1000) ** 2
    ok, detail = gate_verdict(n, nodes.NODE_UID.nunique(), len(t1), n - len(t1), sinks, topk, raster, g, cell_km2)
    detail["raster"] = raster
    if endo is not None:
        e_near = ndimage.binary_dilation(endo, structure=np.ones((3, 3), bool))
        kinds = []
        for r in top.itertuples():
            er, ec = _trace_end(ptr, ocean, int(r.ROUTE_ROW), int(r.ROUTE_COL))
            kinds.append((r.NODE_UID, "ENDO" if e_near[er, ec] else "SEA"))
        detail["G1_终端类型"] = kinds
    return detail


def _trace_end(ptr, ocean, r, c, max_steps=2_000_000):
    """同 pixel_terminal 的逐格追踪，返回终止像元（R6b，仅审计用）。"""
    n_rows, n_cols = ptr.shape
    for _ in range(max_steps):
        v = int(ptr[r, c])
        if v not in D8_OFFSET:
            return r, c
        dr, dc = D8_OFFSET[v]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n_rows and 0 <= nc < n_cols):
            return r, c
        if ocean[nr, nc]:
            return nr, nc
        r, c = nr, nc
    return r, c
