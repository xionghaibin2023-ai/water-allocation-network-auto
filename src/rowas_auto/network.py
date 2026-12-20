# -*- coding: utf-8 -*-
"""弃水 DAG 与河网分支（单元 × 首达节点簇）。通用规则，不含流域专用常量。"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import rasterio

from .grid import D8_OFFSET, VALID_CODES

TERMINAL_UID = {"SEA": "__SEA__", "SINK": "__SINK__", "ENDO": "__ENDO__"}  # ENDO：R6b 追加，数据定义的内流终端汇


def discharge_dag(nodes, states, edges, cfg, endo=None, endo_basin=False):
    """每个节点一行：上游节点 → 下游节点或流域终端。

    终端口径（S16 东海人工接的通用化）：
      SEA_TERMINAL → 海；D8_SINK/OFFGRID/LOOP → sink_to_basin_terminal 时挂流域终端并标"复核"；
      T4 孤立 → isolated_to_basin_terminal 时挂流域终端并标"复核"。
    排序：干流主序（汇流最大的入海路径，自最远源头起）→ 深度优先展开支流；与分区拓扑序名单无关。
    """
    tc = cfg["terminals"]
    term = TERMINAL_UID[tc["basin_terminal"]]
    # R6b：endo（内流终端汇掩膜）给出时，SEA_TERMINAL 边的终止像元落在终端汇 8 邻域内则改挂 __ENDO__
    endo_near = _dilate(endo) if endo is not None else None
    if endo is not None and endo_basin:  # 内流流域：流域终端即数据定义的终端汇（孤立 / 异常终端节点挂 __ENDO__ 而非 __SEA__）
        term = TERMINAL_UID["ENDO"]
    acc = dict(zip(states.NODE_UID, states.ROUTE_ACC.fillna(0.0)))
    grade = dict(zip(states.NODE_UID, states.GRADE))
    e_of = {r.SOURCE_UID: r for r in edges.itertuples()}
    rows = []
    for u in nodes.NODE_UID:
        e = e_of.get(u)
        if e is not None and isinstance(e.TARGET_UID, str) and e.TARGET_UID:
            rows.append((u, e.TARGET_UID, e.EDGE_SOURCE, e.TRACE_STATUS, e.CONFIDENCE, ""))
        elif e is not None and e.TRACE_STATUS == "SEA_TERMINAL":
            if endo_near is not None and _end_in(endo_near, e):
                rows.append((u, TERMINAL_UID["ENDO"], e.EDGE_SOURCE, e.TRACE_STATUS, e.CONFIDENCE, "内流终端（数据定义）"))
            else:
                rows.append((u, TERMINAL_UID["SEA"], e.EDGE_SOURCE, e.TRACE_STATUS, e.CONFIDENCE, "入海终端"))
        elif e is not None:
            v = term if tc["sink_to_basin_terminal"] else ""
            rows.append((u, v, e.EDGE_SOURCE, e.TRACE_STATUS, e.CONFIDENCE, "内陆汇/异常终端，挂流域终端，请复核"))
        else:
            v = term if tc["isolated_to_basin_terminal"] else ""
            rows.append((u, v, "T4_ISOLATED", grade.get(u, ""), "", "孤立节点，挂流域终端，请复核"))
    df = pd.DataFrame(rows, columns=["UP_UID", "DOWN_UID", "EDGE_SOURCE", "TRACE_STATUS", "CONFIDENCE", "NOTE"])
    G = nx.DiGraph()
    G.add_nodes_from(nodes.NODE_UID)
    G.add_edges_from([(a, b) for a, b in zip(df.UP_UID, df.DOWN_UID) if b and not b.startswith("__")])
    assert nx.is_directed_acyclic_graph(G), "弃水 DAG 含环"
    order = _ordering(G, acc)
    df["ORDER"] = df.UP_UID.map(order)
    df = df.sort_values("ORDER").reset_index(drop=True)
    df["CODE"] = [f"FDS{(i + 1) * 10:05d}" for i in range(len(df))]
    return df, G


def _ordering(G, acc):
    """干流主序 + 深度优先：每到一节点先输出其全部支流子树（链深降序、汇流降序），再输出干流边。"""
    depth = {}
    for u in nx.topological_sort(G):
        depth[u] = 1 + max((depth[p] for p in G.predecessors(u)), default=0)
    outlets = [u for u in G if G.out_degree(u) == 0]
    order, k = {}, 0

    def emit_tree(u):
        # 自子树最远源头起沿主链下行
        nonlocal k
        src = u
        while True:
            preds = [p for p in G.predecessors(src) if p not in order]
            if not preds:
                break
            src = max(preds, key=lambda p: (depth[p], acc.get(p, 0.0), p))
        cur = src
        while cur is not None and cur not in order:
            for p in sorted([p for p in G.predecessors(cur) if p not in order],
                            key=lambda p: (-depth[p], -acc.get(p, 0.0), p)):
                emit_tree(p)
            order[cur] = k; k += 1
            if cur == u:
                break
            cur = next(iter(G.successors(cur)), None)

    for o in sorted(outlets, key=lambda o: (-acc.get(o, 0.0), o)):
        emit_tree(o)
    for u in G:
        if u not in order:
            order[u] = k; k += 1
    return order


SHIFT_SEA_TO_ENDO = True   # R16：旧规则判为海、但洼点邻终端汇的像元改为内流终端（主对话 2026-11-13 决定：与节点追踪 network.py:41 按终止像元 P 判 ENDO 一致）


def river_branches(ptr_path: Path, states, node_type: dict, unit_raster, unit_meta, ocean, work_dir: Path, wbt, endo=None):
    """Whitebox watershed 求每个有效 D8 像元的首达节点簇；另设"海/内陆汇"终端出口，
    使未经过任何节点簇的像元也能归到终端（S16 东海 20 条直接入海关系的通用化）。"""
    with rasterio.open(ptr_path) as s:
        ptr = s.read(1); profile = s.profile
    vptr = np.isin(ptr, VALID_CODES)
    routed = states[states.ROUTE_ROW.notna()]  # 同 S16 03 号：凡有路由像元的节点都作出口簇（含 T3 失败但有起点的 T4）
    cell_cluster, members = {}, defaultdict(list)
    prio = {"RESERVOIR": 0, "ARTIFICIAL_SECTION": 1, "NATURAL_SECTION": 2}
    for r in routed.itertuples():
        cell = (int(r.ROUTE_ROW), int(r.ROUTE_COL))
        if cell not in cell_cluster:
            cell_cluster[cell] = len(cell_cluster) + 1
        members[cell_cluster[cell]].append(r.NODE_UID)
    n_cl = len(cell_cluster)
    SEA_ID, SINK_ID = n_cl + 1, n_cl + 2
    pour = np.zeros(ptr.shape, dtype="float32")
    # 终端出口：有效像元且其下游不是有效像元（或出界）
    n_rows, n_cols = ptr.shape
    ocean_near = _dilate(ocean)
    rr, cc = np.nonzero(vptr)
    codes = ptr[rr, cc]
    dr = np.zeros_like(rr); dc = np.zeros_like(cc)
    for code, (a, b) in D8_OFFSET.items():
        m = codes == code
        dr[m], dc[m] = a, b
    nr, nc = rr + dr, cc + dc
    inside = (nr >= 0) & (nr < n_rows) & (nc >= 0) & (nc < n_cols)
    down_valid = np.zeros(rr.shape, bool)
    down_valid[inside] = vptr[nr[inside], nc[inside]]
    term = ~down_valid
    tr, tcc = rr[term], cc[term]
    nrT, ncT, inT = nr[term], nc[term], inside[term]
    is_sea_old = ocean_near[tr, tcc] | (inT & _safe(ocean, nrT, ncT))
    # R16 修正（邻接归类统一）：原先只在终端像元（洼点上游一格）判邻海；节点追踪（gates.pixel_terminal）与 G3 在终点洼点
    # （终端像元的下游像元 P）上判。改为同时在 P 上判：P 的 8 邻域内有海面/终端汇/排水口者也算海。
    is_sea = is_sea_old | (inT & _safe(ocean_near, nrT, ncT))
    pour[tr[is_sea], tcc[is_sea]] = SEA_ID
    pour[tr[~is_sea], tcc[~is_sea]] = SINK_ID
    ENDO_ID = n_cl + 3
    if endo is not None:  # R6b：终止于内流终端汇（8 邻域）的像元单列为 ENDO 终端
        e_near = _dilate(endo)
        # R16：P 邻终端汇者归 ENDO。默认只作用于原先判为 SINK 的终端（SHIFT_SEA_TO_ENDO=False，旧海行不动）
        en_P = inT & _safe(e_near, nrT, ncT) & (~is_sea_old | SHIFT_SEA_TO_ENDO)
        is_endo = is_sea & (e_near[tr, tcc] | (inT & _safe(endo, nrT, ncT)) | en_P)
        pour[tr[is_endo], tcc[is_endo]] = ENDO_ID
    for (r0, c0), cid in cell_cluster.items():
        pour[r0, c0] = cid
    del rr, cc, codes, dr, dc, nr, nc
    out_pour = work_dir / "节点出口簇与终端.tif"
    prof = profile.copy(); prof.update(dtype="float32", nodata=0.0, compress=None, tiled=False)
    with rasterio.open(out_pour, "w", **prof) as d:
        d.write(pour, 1)
    del pour
    ws_path = work_dir / "首达节点簇.tif"
    err = wbt.watershed(d8_pntr=str(ptr_path), pour_pts=str(out_pour), output=str(ws_path), esri_pntr=False)
    assert err == 0, f"watershed 失败 {err}"
    with rasterio.open(ws_path) as s:
        ws = s.read(1); nod = s.nodata
    mask = (unit_raster > 0) & vptr
    hit = mask & (ws != nod) & (ws > 0)
    key = unit_raster[hit].astype("int64") * 1_000_000 + ws[hit].astype("int64")
    pairs, counts = np.unique(key, return_counts=True)
    uv, uc = np.unique(unit_raster[mask], return_counts=True)
    unit_valid = dict(zip(uv.tolist(), uc.tolist()))
    um, umc = np.unique(unit_raster[mask & ~((ws != nod) & (ws > 0))], return_counts=True)
    unit_miss = dict(zip(um.tolist(), umc.tolist()))
    ntype = node_type
    rows = []
    for p, c in zip(pairs.tolist(), counts.tolist()):
        u, cid = p // 1_000_000, p % 1_000_000
        if cid == SEA_ID:
            rep, kind = TERMINAL_UID["SEA"], "SEA"
        elif cid == SINK_ID:
            rep, kind = TERMINAL_UID["SINK"], "SINK"
        elif endo is not None and cid == ENDO_ID:
            rep, kind = TERMINAL_UID["ENDO"], "ENDO"
        else:
            mem = members[cid]
            rep, kind = sorted(mem, key=lambda m: (prio.get(ntype.get(m, ""), 9), m))[0], "NODE"
        rows.append({"UNIT_ID": u, **unit_meta[u], "CLUSTER_ID": cid, "REP_UID": rep, "KIND": kind,
                     "CELLS": c, "SHARE": c / unit_valid[u]})
    br = pd.DataFrame(rows)
    cons = {"总有效像元": int(sum(unit_valid.values())), "已解析像元": int(counts.sum()),
            "未解析像元": int(sum(unit_miss.values()))}
    cons["守恒"] = cons["已解析像元"] + cons["未解析像元"] == cons["总有效像元"]
    per_unit_ok = all(unit_valid[u] == int(br.loc[br.UNIT_ID == u, "CELLS"].sum()) + unit_miss.get(u, 0) for u in unit_valid)
    cons["逐单元守恒"] = bool(per_unit_ok)
    cons["节点簇数"] = n_cl
    return br, cons


def _dilate(m):
    from scipy import ndimage
    return ndimage.binary_dilation(m, structure=np.ones((3, 3), bool))


def _end_in(mask, e):
    r, c = getattr(e, "END_ROW", None), getattr(e, "END_COL", None)
    if r is None or c is None or not (np.isfinite(r) and np.isfinite(c)):
        return False
    return bool(mask[int(r), int(c)])


def _safe(arr, r, c):
    out = np.zeros(r.shape, bool)
    ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
    out[ok] = arr[r[ok], c[ok]]
    return out
