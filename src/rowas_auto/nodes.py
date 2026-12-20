# -*- coding: utf-8 -*-
"""节点吸附 + 自动降重 + 四档纳回（全部为通用规则，不含流域、节点名或坐标常量）。

节点表约定列：NODE_UID, NODE_TYPE ∈ {RESERVOIR, NATURAL_SECTION, ARTIFICIAL_SECTION}, NAME,
ZONE（所在分区代码，空表示不落在任何分区）, ROW, COL（原始点所在像元），可选 AREA_KM2（上报集水面积）。
ARTIFICIAL_SECTION 视为分区出口（控制角色 CONTROL = 所在分区）。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .grid import CLUSTER_PRIORITY, Tracer, build_clusters, snap_one, valid_pointer

DEDUP_PRIORITY = {"RESERVOIR": 0, "NATURAL_SECTION": 1, "ARTIFICIAL_SECTION": 2}  # 身份优先级：水库 > 自然断面 > 人为断面
NODE_REACHED = "D8_DOWNSTREAM_NODE_REACHED"


def base_name(name: str) -> str:
    """通用基名归一：去括号注记与设施类后缀（只用于可选的名称一致性校验）。"""
    t = re.sub(r"[（(][^（）()]*[)）]", "", str(name or "")).strip()
    for suf in ("水电站", "水库", "电站", "reservoir", "dam", "Reservoir", "Dam"):
        if t.endswith(suf) and len(t) > len(suf):
            t = t[: -len(suf)]
            break
    return t.strip()


class NodeSnapper:
    """T1 吸附；结果缓存，节点集合变化时不必重算。

    snap.rule：
      "C20_O3"（默认，R1 定稿规则的栅格口径）：候选 = 半径内的 D8 河道像元（合法指针且汇流 ≥ stream_min_km2，
          对应 HydroRIVERS 的河段定义门槛 10 km²；R1 在全部 HydroRIVERS 河段上吸附）。
          有上报面积的节点：取最近河道像元；其 D8 汇流面积与上报面积偏差 > tol 时，在偏差 ≤ tol 的河道像元中取最近者；
          仍无则退回最近并标记 C20_NO_MATCH；若上报面积 × (1+tol) < stream_min_km2（按构造无达标候选），标记 C20_SMALL_AREA。
          无面积的水库：取最近河道像元（NEAREST_STREAM），不按河段级别过滤（R1 口径：O3 过滤只用于断面节点）。
          无面积的断面节点：只在 ORD_STRA ≥ no_area_min_order 的河线（膨胀 1 格，消除栅格化河线与 D8 通道的错格）上的
          河道像元中取最近；无 ORD_STRA 字段时用全部输入河线；无候选时退回最近河道像元并标记 O3_FALLBACK。
          同距时取汇流大者。
      "S16_MAX_ACC"：S16 口径（半径内 acc ≥ 门槛的最大汇流像元），用于长江对照 S16 的回归。
    FIXED_CELL=True 的节点（自动派生的分区出口）固定在其原像元。
    """

    def __init__(self, ptr, acc, cfg, river_mask=None, order_raster=None):
        self.ptr, self.acc, self.cfg = ptr, acc, cfg
        self.cell = cfg["grid"]["cell_m"]
        self.cell_km2 = (self.cell / 1000.0) ** 2
        self.min_acc = cfg["snap"]["min_acc_km2"] / self.cell_km2
        self.cache: dict[str, tuple | None] = {}
        self.stream = self.order_ok = None
        if cfg["snap"]["rule"] == "C20_O3":
            from scipy import ndimage
            self.stream = valid_pointer(ptr) & np.isfinite(acc) & (acc * self.cell_km2 >= cfg["snap"]["stream_min_km2"])
            line = (order_raster >= cfg["snap"]["no_area_min_order"]) if order_raster is not None else river_mask
            self.order_ok = (ndimage.binary_dilation(line, structure=np.ones((3, 3), bool)) & self.stream) if line is not None else None

    def snap(self, uid, row, col, area_km2=None, fixed=False, node_type=None):
        if uid in self.cache:
            return self.cache[uid]
        sc = self.cfg["snap"]
        if fixed:
            res = (row, col, float(self.acc[row, col]), 0.0, "FIXED_CELL") if valid_pointer(self.ptr[row:row + 1, col:col + 1])[0, 0] else None
        elif sc["rule"] == "C20_O3":
            has_area = area_km2 is not None and np.isfinite(area_km2) and area_km2 > 0
            res = self._c20_o3(row, col, area_km2 if has_area else None,
                               order_filter=(node_type != "RESERVOIR") or not sc.get("o3_sections_only", True))
        else:
            res = snap_one(self.ptr, self.acc, row, col, sc["radius_m"], self.cell, self.min_acc)
            if res is not None:
                res = res + ("MAX_ACC",)
        self.cache[uid] = res
        return res

    def _c20_o3(self, row0, col0, area_km2, order_filter=True):
        sc = self.cfg["snap"]
        R = sc["c20_radius_m"]
        rad = int(R / self.cell)
        n_rows, n_cols = self.ptr.shape
        rmin, rmax = max(0, row0 - rad), min(n_rows, row0 + rad + 1)
        cmin, cmax = max(0, col0 - rad), min(n_cols, col0 + rad + 1)
        pw, aw = self.ptr[rmin:rmax, cmin:cmax], self.acc[rmin:rmax, cmin:cmax]
        cand = self.stream[rmin:rmax, cmin:cmax]
        rr, cc = np.nonzero(cand)
        if rr.size == 0:
            return None
        dist = np.hypot((rr + rmin - row0) * self.cell, (cc + cmin - col0) * self.cell)
        keep = dist <= R
        rr, cc, dist = rr[keep], cc[keep], dist[keep]
        if rr.size == 0:
            return None
        av = aw[rr, cc]
        order = np.lexsort((cc, rr, -av, dist))  # 最近优先，同距取汇流大者
        rr, cc, dist, av = rr[order], cc[order], dist[order], av[order]

        def out(k, mode):
            return int(rr[k] + rmin), int(cc[k] + cmin), float(av[k]), float(dist[k]), mode
        if area_km2 is not None:
            err = np.abs(av * self.cell_km2 - area_km2) / area_km2
            if err[0] <= sc["area_tol_frac"]:
                return out(0, "C20_NEAREST_OK")
            ok = np.nonzero(err <= sc["area_tol_frac"])[0]
            if ok.size:
                return out(ok[0], "C20_AREA_TOL")
            # 上报面积 < 河道门槛/(1+tol) 时按构造不可能有达标候选（HydroRIVERS 河段门槛同为 10 km²），单独标记
            small = area_km2 * (1 + sc["area_tol_frac"]) < sc["stream_min_km2"]
            return out(0, "C20_SMALL_AREA" if small else "C20_NO_MATCH")
        if order_filter and self.order_ok is not None:
            ok = np.nonzero(self.order_ok[rmin:rmax, cmin:cmax][rr, cc])[0]
            return out(ok[0], "O3_NEAREST") if ok.size else out(0, "O3_FALLBACK")
        return out(0, "NEAREST_STREAM")


def trace_graph(nodes: pd.DataFrame, snapper: NodeSnapper, tracer: Tracer, cfg):
    """对 T1 可吸附节点聚簇并追踪，返回 (snapped, rep_of_cell, members, edges)。"""
    ntype = dict(zip(nodes.NODE_UID, nodes.NODE_TYPE))
    snapped = {}
    for r in nodes.itertuples():
        s = snapper.snap(r.NODE_UID, int(r.ROW), int(r.COL), getattr(r, "AREA_KM2", None), bool(getattr(r, "FIXED_CELL", False)),
                          getattr(r, "NODE_TYPE", None))
        if s is not None:
            snapped[r.NODE_UID] = (s[0], s[1])
    rep_of_cell, members = build_clusters(snapped, ntype)
    lim = cfg["tiers"]["trace_limit_steps"]
    edges = {}
    for cell, rep in rep_of_cell.items():
        st, tgt, steps, er, ec = tracer.trace(cell[0], cell[1], rep_of_cell, rep, lim, ocean_stop=True)
        edges[rep] = {"status": st, "target": tgt, "steps": steps, "end": (er, ec)}
    return snapped, rep_of_cell, members, edges


def auto_dedup(nodes: pd.DataFrame, snapper: NodeSnapper, tracer: Tracer, cfg, zone_scale_km: float):
    """自动降重。返回 (保留节点表, 决策表)。

    规则（每轮先 R-D1/R-D2、后 R-D3，合并后重追，直到无新合并）：
      R-D1 同像元：吸附到同一 D8 像元的节点合并，按身份优先级保留；
      R-D2 近距无增量对：u 的 D8 首达节点为 v，且区间增量面积 ≤ ε：
           · 水库×断面：距离 ≤ D_cross，保留水库（断面若为分区出口则角色迁移）；
           · 自然断面×分区出口：距离 ≤ D_cross，保留自然断面，出口角色迁移；
           · 同类（水库×水库、自然×自然）：距离 ≤ same_site 像元，保留下游；
             name_assisted=True 时，同类且基名一致的对放宽到 D_cross；
      R-D3 出口链：分区出口×分区出口直接对，距离 ≤ D_out = f × 分区尺度；按单链接聚成出口簇，
           整簇并入簇内最下游节点（簇汇），控制角色合并。
    """
    dc = cfg["dedup"]
    cell = cfg["grid"]["cell_m"]
    d_cross = dc["reservoir_section_max_km"] * 1000.0
    d_site = dc["same_site_max_cells"] * cell
    d_out = dc["outlet_chain_frac_of_zone_scale"] * zone_scale_km * 1000.0
    if dc.get("outlet_chain_max_km_cap"):
        d_out = min(d_out, dc["outlet_chain_max_km_cap"] * 1000.0)
    eps = dc["max_incr_area_frac"]

    nodes = nodes.copy()
    nodes["CONTROL"] = [({z} if (t == "ARTIFICIAL_SECTION" and isinstance(z, str) and z) else set())
                        for t, z in zip(nodes.NODE_TYPE, nodes.ZONE)]
    active = nodes.set_index("NODE_UID", drop=False)
    decisions = []
    for rnd in range(1, dc["max_rounds"] + 1):
        snapped, rep_of_cell, members, edges = trace_graph(active.reset_index(drop=True), snapper, tracer, cfg)
        merges: list[tuple] = []  # (dropped, retained, rule, dist_m, incr)
        chain_pairs: list[tuple] = []  # R-D3 候选对 (u, v, dist, incr)
        # R-D1
        for rep, mem in members.items():
            if len(mem) > 1:
                keep = min(mem, key=lambda u: (DEDUP_PRIORITY[active.at[u, "NODE_TYPE"]], u))
                for u in mem:
                    if u != keep:
                        merges.append((u, keep, "R-D1_同像元", _dist(active, u, keep, cell), 0.0))
        # R-D2 / R-D3
        for u, e in edges.items():
            v = e["target"]
            if e["status"] != NODE_REACHED or v is None:
                continue
            au, av = snapper.cache[u][2], snapper.cache[v][2]
            incr = (av - au) / av if av > 0 else 1.0
            if incr > eps:
                continue
            tu, tv = active.at[u, "NODE_TYPE"], active.at[v, "NODE_TYPE"]
            d = _dist(active, u, v, cell)
            pair = {tu, tv}
            rule, drop, keep = None, None, None
            if pair == {"ARTIFICIAL_SECTION"}:
                if d <= d_out:
                    chain_pairs.append((u, v, d, incr))
                continue
            elif "RESERVOIR" in pair and len(pair) == 2:
                if d <= d_cross and _name_ok(active, u, v, dc):
                    rule = "R-D2_水库×断面"
                    keep, drop = (u, v) if tu == "RESERVOIR" else (v, u)
            elif pair == {"NATURAL_SECTION", "ARTIFICIAL_SECTION"}:
                if d <= d_cross:
                    rule = "R-D2_自然断面×出口"
                    keep, drop = (u, v) if tu == "NATURAL_SECTION" else (v, u)
            else:  # 同类水库或同类自然断面
                if d <= d_site:
                    rule, drop, keep = "R-D2_同类同址", u, v
                elif dc.get("name_assisted") and d <= d_cross and \
                        base_name(active.at[u, "NAME"]) == base_name(active.at[v, "NAME"]):
                    rule, drop, keep = "R-D2n_同类同名", u, v
            if rule:
                merges.append((drop, keep, rule, d, incr))
        if not merges and not chain_pairs:
            break
        # 冲突消解：一个节点本轮只参与一次 R-D1/R-D2 合并；按距离升序
        used, applied = set(), []
        for m in sorted(merges, key=lambda m: (m[3], m[0])):
            drop, keep = m[0], m[1]
            if drop in used or keep in used:
                continue
            used.update({drop, keep})
            applied.append(m)
        # R-D3：单链接出口簇 → 并入簇汇
        parent: dict[str, str] = {}

        def find(x):
            while parent.get(x, x) != x:
                x = parent[x]
            return x
        pair_info = {}
        for u, v, d, incr in chain_pairs:
            if u in used or v in used:
                continue
            parent.setdefault(u, u); parent.setdefault(v, v)
            parent[find(u)] = find(v)
            pair_info[u] = (v, d, incr)
        comps: dict[str, list[str]] = {}
        for x in parent:
            comps.setdefault(find(x), []).append(x)
        for mem in comps.values():
            mset = set(mem)
            sinks = [x for x in mem if not (x in pair_info and pair_info[x][0] in mset)]
            assert len(sinks) == 1, f"出口簇汇不唯一 {mem}"
            keep = sinks[0]
            for x in mem:
                if x == keep:
                    continue
                d = _dist(active, x, keep, cell)
                incr = (snapper.cache[keep][2] - snapper.cache[x][2]) / snapper.cache[keep][2]
                applied.append((x, keep, "R-D3_出口链", d, incr))
        if not applied:
            break
        for drop, keep, rule, d, incr in applied:
            active.at[keep, "CONTROL"] = active.at[keep, "CONTROL"] | active.at[drop, "CONTROL"]
            decisions.append({"轮次": rnd, "删除节点": drop, "删除名称": active.at[drop, "NAME"],
                              "删除类型": active.at[drop, "NODE_TYPE"], "保留节点": keep,
                              "保留名称": active.at[keep, "NAME"], "保留类型": active.at[keep, "NODE_TYPE"],
                              "规则": rule, "距离km": round(d / 1000, 3), "区间增量面积比": round(incr, 5)})
        active = active.drop(index=[m[0] for m in applied])
    return active.reset_index(drop=True), pd.DataFrame(decisions)


def _dist(active, u, v, cell):
    return float(np.hypot(active.at[u, "ROW"] - active.at[v, "ROW"], active.at[u, "COL"] - active.at[v, "COL"]) * cell)


def _name_ok(active, u, v, dc):
    if not dc.get("require_name_match"):
        return True
    return base_name(active.at[u, "NAME"]) == base_name(active.at[v, "NAME"])


def assign_tiers(nodes: pd.DataFrame, snapper: NodeSnapper, tracer: Tracer, river_mask, cfg):
    """四档纳回（S16 01 号算法的通用化，直接在最终节点集上追踪，不需要"重路由"补丁）。

    返回 (节点状态表, 边表)。边表每行：SOURCE_UID, TARGET_UID(可空), EDGE_SOURCE, TRACE_STATUS, STEPS, CONFIDENCE。
    """
    from scipy import ndimage

    tc = cfg["tiers"]
    cell = cfg["grid"]["cell_m"]
    t3_steps = int(round(tc["t3_max_path_km"] * 1000 / cell))
    t3_high = int(round(tc["t3_high_conf_path_km"] * 1000 / cell))
    lim = tc["trace_limit_steps"]
    river_dil = ndimage.binary_dilation(river_mask, iterations=tc["t2_river_support_cells"]) if river_mask is not None else None
    ptr, acc = snapper.ptr, snapper.acc
    vptr = valid_pointer(ptr)

    snapped, rep_of_cell, members, t1_edges = trace_graph(nodes, snapper, tracer, cfg)
    meta = nodes.set_index("NODE_UID")
    state, edges = {}, []
    cluster_of = {u: rep for rep, mem in members.items() for u in mem}
    for u in snapped:
        rep = cluster_of[u]
        e = t1_edges[rep]
        if u == rep:
            edges.append({"SOURCE_UID": u, "TARGET_UID": e["target"], "EDGE_SOURCE": "T1_D8",
                          "TRACE_STATUS": e["status"], "STEPS": e["steps"], "CONFIDENCE": "HIGH",
                          "END_ROW": e["end"][0], "END_COL": e["end"][1]})  # R6b：终止像元（内流终端判定用）
            grade = "TIER1_NORMAL" if e["status"] == NODE_REACHED else e["status"]
        else:
            edges.append({"SOURCE_UID": u, "TARGET_UID": rep, "EDGE_SOURCE": "SAME_CELL_MEMBER",
                          "TRACE_STATUS": "SAME_CELL", "STEPS": 0, "CONFIDENCE": "HIGH"})
            grade = "TIER1_NORMAL"
        s = snapper.cache[u]
        state[u] = {"GRADE": grade, "ROUTE_ROW": s[0], "ROUTE_COL": s[1], "ROUTE_ACC": s[2], "SNAP_MODE": s[4], "NOTE": ""}

    def best(row, col):
        return snap_one(ptr, acc, row, col, cfg["snap"]["radius_m"], cell, tc["t2_min_acc_cells"], extra_half=1)

    unresolved = [u for u in nodes.NODE_UID if u not in snapped]
    t2_rejected = []
    for u in unresolved:
        m = meta.loc[u]
        if tc["isolate_outside_zones"] and not (isinstance(m.ZONE, str) and m.ZONE):
            state[u] = {"GRADE": "TIER4_ISOLATED", "ROUTE_ROW": None, "ROUTE_COL": None, "ROUTE_ACC": None,
                        "SNAP_MODE": "", "NOTE": "节点不落在任何分区内（近海/圈外闸门）"}
            continue
        r0, c0 = int(m.ROW), int(m.COL)
        on_river = bool(river_dil[r0, c0]) if river_dil is not None else False
        b = best(r0, c0)
        if not (on_river and b):
            t2_rejected.append(u)
            continue
        st, tgt, steps, er, ec = tracer.trace(b[0], b[1], rep_of_cell, u, lim)
        if st == NODE_REACHED or st in ("SEA_TERMINAL", "D8_SINK"):
            edges.append({"SOURCE_UID": u, "TARGET_UID": tgt, "EDGE_SOURCE": "T2_D8", "TRACE_STATUS": st,
                          "STEPS": steps, "CONFIDENCE": "HIGH", "END_ROW": er, "END_COL": ec})
            state[u] = {"GRADE": "TIER2_LOWACC_REVIEW" if st == NODE_REACHED else st, "ROUTE_ROW": b[0],
                        "ROUTE_COL": b[1], "ROUTE_ACC": b[2], "SNAP_MODE": "T2", "NOTE": f"河流支撑；追踪{steps}步"}
            if st == NODE_REACHED and (b[0], b[1]) not in rep_of_cell:
                rep_of_cell[(b[0], b[1])] = u
        else:
            t2_rejected.append(u)

    succ = {e["SOURCE_UID"]: e["TARGET_UID"] for e in edges if e["TARGET_UID"]}

    def reaches(a, b):
        seen = set()
        while a and a not in seen:
            if a == b:
                return True
            seen.add(a)
            a = succ.get(a)
        return False

    for u in t2_rejected:
        m = meta.loc[u]
        r0, c0 = int(m.ROW), int(m.COL)
        b = best(r0, c0)
        if b:
            sr, sc_, sa = b[0], b[1], b[2]
        elif vptr[r0, c0]:
            sr, sc_, sa = r0, c0, float(acc[r0, c0])
        else:
            state[u] = {"GRADE": "TIER4_ISOLATED", "ROUTE_ROW": None, "ROUTE_COL": None, "ROUTE_ACC": None,
                        "SNAP_MODE": "", "NOTE": "T3无有效起点"}
            continue
        st, tgt, steps, _, _ = tracer.trace(sr, sc_, rep_of_cell, u, t3_steps)
        if st == NODE_REACHED and tgt and not reaches(tgt, u):
            conf = "HIGH" if steps <= t3_high else "LOW"
            edges.append({"SOURCE_UID": u, "TARGET_UID": tgt, "EDGE_SOURCE": "T3_HEADWATER_D8",
                          "TRACE_STATUS": "T3_HEADWATER_REACHED_CLUSTER", "STEPS": steps, "CONFIDENCE": conf})
            succ[u] = tgt
            state[u] = {"GRADE": "TIER3_HEADWATER", "ROUTE_ROW": sr, "ROUTE_COL": sc_, "ROUTE_ACC": sa,
                        "SNAP_MODE": "T3", "NOTE": f"头源追踪{steps}步→{tgt}（{conf}）"}
        else:
            state[u] = {"GRADE": "TIER4_ISOLATED", "ROUTE_ROW": sr, "ROUTE_COL": sc_, "ROUTE_ACC": sa,
                        "SNAP_MODE": "T3", "NOTE": f"T3追踪{st}"}
    st_df = pd.DataFrame([{"NODE_UID": u, **v} for u, v in state.items()])
    return st_df, pd.DataFrame(edges)
