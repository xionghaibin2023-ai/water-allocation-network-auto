"""Area-guided node snapping, iterative node consolidation, and four-tier re-attachment.

Expected node table columns:
  NODE_UID, NODE_TYPE in {RESERVOIR, NATURAL_SECTION, ARTIFICIAL_SECTION}, NAME,
  ZONE (zone identifier; empty string if outside all zones), ROW, COL (grid indices),
  and optional AREA_KM2 (reported upstream drainage area).
ARTIFICIAL_SECTION nodes represent derived zone outlets (CONTROL = set of controlled zones).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .grid import Tracer, build_clusters, snap_one, valid_pointer

DEDUP_PRIORITY = {"RESERVOIR": 0, "NATURAL_SECTION": 1, "ARTIFICIAL_SECTION": 2}
NODE_REACHED = "D8_DOWNSTREAM_NODE_REACHED"


def base_name(name: str) -> str:
    """Normalize facility names by stripping parenthetical notes and generic suffixes."""
    t = re.sub(r"\([^()]*\)", "", str(name or "")).strip()
    lower = t.lower()
    for suf in ("hydropower station", "power station", "hydropower", "reservoir", "dam", "station"):
        if lower.endswith(suf) and len(t) > len(suf):
            t = t[: -len(suf)]
            break
    return t.strip()


class NodeSnapper:
    """Cached Tier-1 node snapper supporting C20_O3 (adopted) and MAX_ACC snapping rules.

    Rules:
      - "C20_O3" (default): candidates are valid D8 stream cells with accumulation >= stream_min_km2
        inside c20_radius_m. Nodes with reported AREA_KM2 take the nearest stream cell if within
        area_tol_frac, else the nearest cell within area_tol_frac (C20_AREA_TOL), else nearest
        stream cell flagged C20_SMALL_AREA or C20_NO_MATCH. Unattributed sections filter to
        Strahler order >= no_area_min_order (dilated by 1 cell) when o3_sections_only=True;
        unattributed reservoirs take the nearest stream cell. Ties break by higher accumulation.
      - "MAX_ACC": highest-accumulation valid D8 cell with accumulation >= min_acc_km2 inside radius_m.
    Nodes with FIXED_CELL=True (derived zone outlets) remain pinned to their exact grid cell.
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
            self.order_ok = (
                (ndimage.binary_dilation(line, structure=np.ones((3, 3), bool)) & self.stream)
                if line is not None
                else None
            )

    def snap(self, uid, row, col, area_km2=None, fixed=False, node_type=None):
        if uid in self.cache:
            return self.cache[uid]
        sc = self.cfg["snap"]
        if fixed:
            res = (
                (row, col, float(self.acc[row, col]), 0.0, "FIXED_CELL")
                if valid_pointer(self.ptr[row : row + 1, col : col + 1])[0, 0]
                else None
            )
        elif sc["rule"] == "C20_O3":
            has_area = area_km2 is not None and np.isfinite(area_km2) and area_km2 > 0
            res = self._c20_o3(
                row,
                col,
                area_km2 if has_area else None,
                order_filter=(node_type != "RESERVOIR") or not sc.get("o3_sections_only", True),
            )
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
        aw = self.acc[rmin:rmax, cmin:cmax]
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
        order = np.lexsort((cc, rr, -av, dist))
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
            small = area_km2 * (1 + sc["area_tol_frac"]) < sc["stream_min_km2"]
            return out(0, "C20_SMALL_AREA" if small else "C20_NO_MATCH")
        if order_filter and self.order_ok is not None:
            ok = np.nonzero(self.order_ok[rmin:rmax, cmin:cmax][rr, cc])[0]
            return out(ok[0], "O3_NEAREST") if ok.size else out(0, "O3_FALLBACK")
        return out(0, "NEAREST_STREAM")


def trace_graph(nodes: pd.DataFrame, snapper: NodeSnapper, tracer: Tracer, cfg):
    """Snap Tier-1 nodes, group same-cell clusters, and trace cluster-to-cluster D8 links."""
    ntype = dict(zip(nodes.NODE_UID, nodes.NODE_TYPE))
    snapped = {}
    for r in nodes.itertuples():
        s = snapper.snap(
            r.NODE_UID,
            int(r.ROW),
            int(r.COL),
            getattr(r, "AREA_KM2", None),
            bool(getattr(r, "FIXED_CELL", False)),
            getattr(r, "NODE_TYPE", None),
        )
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
    """Iteratively consolidate redundant adjacent nodes while transferring zone-control roles.

    Rules applied each round (R-D1 / R-D2 first, then R-D3 outlet chains):
      - R-D1_SAME_CELL: nodes snapping to the same D8 cell merge by type priority.
      - R-D2_RES_SECTION: direct reservoir-section pairs within D_cross and incremental area <= eps
        keep the reservoir and transfer control roles.
      - R-D2_NAT_SECTION_OUTLET: direct natural-section / zone-outlet pairs within D_cross keep
        the natural section.
      - R-D2_SAME_TYPE_SITE (and optional R-D2n_SAME_TYPE_NAME): same-type pairs within D_site
        keep the downstream node.
      - R-D3_OUTLET_CHAIN: direct zone-outlet chains within D_out = f * zone_scale_km merge into
        the single downstream sink of each connected component.

    Returns (retained_nodes_df, merge_decisions_df).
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
    nodes["CONTROL"] = [
        ({z} if (t == "ARTIFICIAL_SECTION" and isinstance(z, str) and z) else set())
        for t, z in zip(nodes.NODE_TYPE, nodes.ZONE)
    ]
    active = nodes.set_index("NODE_UID", drop=False)
    decisions = []
    for rnd in range(1, dc["max_rounds"] + 1):
        snapped, rep_of_cell, members, edges = trace_graph(active.reset_index(drop=True), snapper, tracer, cfg)
        merges: list[tuple] = []
        chain_pairs: list[tuple] = []
        # R-D1: same cell
        for rep, mem in members.items():
            if len(mem) > 1:
                keep = min(mem, key=lambda u: (DEDUP_PRIORITY[active.at[u, "NODE_TYPE"]], u))
                for u in mem:
                    if u != keep:
                        merges.append((u, keep, "R-D1_SAME_CELL", _dist(active, u, keep, cell), 0.0))
        # R-D2 / R-D3: short-distance, low-increment direct pairs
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
                    rule = "R-D2_RES_SECTION"
                    keep, drop = (u, v) if tu == "RESERVOIR" else (v, u)
            elif pair == {"NATURAL_SECTION", "ARTIFICIAL_SECTION"}:
                if d <= d_cross:
                    rule = "R-D2_NAT_SECTION_OUTLET"
                    keep, drop = (u, v) if tu == "NATURAL_SECTION" else (v, u)
            else:
                if d <= d_site:
                    rule, drop, keep = "R-D2_SAME_TYPE_SITE", u, v
                elif (
                    dc.get("name_assisted")
                    and d <= d_cross
                    and base_name(active.at[u, "NAME"]) == base_name(active.at[v, "NAME"])
                ):
                    rule, drop, keep = "R-D2n_SAME_TYPE_NAME", u, v
            if rule:
                merges.append((drop, keep, rule, d, incr))
        if not merges and not chain_pairs:
            break
        # Conflict resolution: each node participates in at most one R-D1/R-D2 merge per round
        used, applied = set(), []
        for m in sorted(merges, key=lambda m: (m[3], m[0])):
            drop, keep = m[0], m[1]
            if drop in used or keep in used:
                continue
            used.update({drop, keep})
            applied.append(m)
        # R-D3: single-linkage outlet chains collapsed into component sink
        parent: dict[str, str] = {}

        def find(x):
            while parent.get(x, x) != x:
                x = parent[x]
            return x

        pair_info = {}
        for u, v, d, incr in chain_pairs:
            if u in used or v in used:
                continue
            parent.setdefault(u, u)
            parent.setdefault(v, v)
            parent[find(u)] = find(v)
            pair_info[u] = (v, d, incr)
        comps: dict[str, list[str]] = {}
        for x in parent:
            comps.setdefault(find(x), []).append(x)
        for mem in comps.values():
            mset = set(mem)
            sinks = [x for x in mem if not (x in pair_info and pair_info[x][0] in mset)]
            assert len(sinks) == 1, f"Non-unique sink in outlet chain component: {mem}"
            keep = sinks[0]
            for x in mem:
                if x == keep:
                    continue
                d = _dist(active, x, keep, cell)
                incr = (snapper.cache[keep][2] - snapper.cache[x][2]) / snapper.cache[keep][2]
                applied.append((x, keep, "R-D3_OUTLET_CHAIN", d, incr))
        if not applied:
            break
        for drop, keep, rule, d, incr in applied:
            active.at[keep, "CONTROL"] = active.at[keep, "CONTROL"] | active.at[drop, "CONTROL"]
            decisions.append(
                {
                    "round": rnd,
                    "removed_node": drop,
                    "removed_name": active.at[drop, "NAME"],
                    "removed_type": active.at[drop, "NODE_TYPE"],
                    "retained_node": keep,
                    "retained_name": active.at[keep, "NAME"],
                    "retained_type": active.at[keep, "NODE_TYPE"],
                    "rule": rule,
                    "distance_km": round(d / 1000, 3),
                    "area_increment_ratio": round(incr, 5),
                }
            )
        active = active.drop(index=[m[0] for m in applied])
    return active.reset_index(drop=True), pd.DataFrame(decisions)


def _dist(active, u, v, cell):
    return float(np.hypot(active.at[u, "ROW"] - active.at[v, "ROW"], active.at[u, "COL"] - active.at[v, "COL"]) * cell)


def _name_ok(active, u, v, dc):
    if not dc.get("require_name_match"):
        return True
    return base_name(active.at[u, "NAME"]) == base_name(active.at[v, "NAME"])


def assign_tiers(nodes: pd.DataFrame, snapper: NodeSnapper, tracer: Tracer, river_mask, cfg):
    """Assign retained nodes into four attachment tiers (T1-T4) and build directed edges.

    Returns (node_states_df, edges_df) where edges_df has columns:
    SOURCE_UID, TARGET_UID, EDGE_SOURCE, TRACE_STATUS, STEPS, CONFIDENCE (and END_ROW/END_COL for T1/T2).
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
            edges.append(
                {
                    "SOURCE_UID": u,
                    "TARGET_UID": e["target"],
                    "EDGE_SOURCE": "T1_D8",
                    "TRACE_STATUS": e["status"],
                    "STEPS": e["steps"],
                    "CONFIDENCE": "HIGH",
                    "END_ROW": e["end"][0],
                    "END_COL": e["end"][1],
                }
            )
            grade = "TIER1_NORMAL" if e["status"] == NODE_REACHED else e["status"]
        else:
            edges.append(
                {
                    "SOURCE_UID": u,
                    "TARGET_UID": rep,
                    "EDGE_SOURCE": "SAME_CELL_MEMBER",
                    "TRACE_STATUS": "SAME_CELL",
                    "STEPS": 0,
                    "CONFIDENCE": "HIGH",
                }
            )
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
            state[u] = {
                "GRADE": "TIER4_ISOLATED",
                "ROUTE_ROW": None,
                "ROUTE_COL": None,
                "ROUTE_ACC": None,
                "SNAP_MODE": "",
                "NOTE": "Node outside all zones (coastal/outside-basin gate)",
            }
            continue
        r0, c0 = int(m.ROW), int(m.COL)
        on_river = bool(river_dil[r0, c0]) if river_dil is not None else False
        b = best(r0, c0)
        if not (on_river and b):
            t2_rejected.append(u)
            continue
        st, tgt, steps, er, ec = tracer.trace(b[0], b[1], rep_of_cell, u, lim)
        if st == NODE_REACHED or st in ("SEA_TERMINAL", "D8_SINK"):
            edges.append(
                {
                    "SOURCE_UID": u,
                    "TARGET_UID": tgt,
                    "EDGE_SOURCE": "T2_D8",
                    "TRACE_STATUS": st,
                    "STEPS": steps,
                    "CONFIDENCE": "HIGH",
                    "END_ROW": er,
                    "END_COL": ec,
                }
            )
            state[u] = {
                "GRADE": "TIER2_LOWACC_REVIEW" if st == NODE_REACHED else st,
                "ROUTE_ROW": b[0],
                "ROUTE_COL": b[1],
                "ROUTE_ACC": b[2],
                "SNAP_MODE": "T2",
                "NOTE": f"River-supported; traced {steps} steps",
            }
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
            state[u] = {
                "GRADE": "TIER4_ISOLATED",
                "ROUTE_ROW": None,
                "ROUTE_COL": None,
                "ROUTE_ACC": None,
                "SNAP_MODE": "",
                "NOTE": "T3 no valid start cell",
            }
            continue
        st, tgt, steps, _, _ = tracer.trace(sr, sc_, rep_of_cell, u, t3_steps)
        if st == NODE_REACHED and tgt and not reaches(tgt, u):
            conf = "HIGH" if steps <= t3_high else "LOW"
            edges.append(
                {
                    "SOURCE_UID": u,
                    "TARGET_UID": tgt,
                    "EDGE_SOURCE": "T3_HEADWATER_D8",
                    "TRACE_STATUS": "T3_HEADWATER_REACHED_CLUSTER",
                    "STEPS": steps,
                    "CONFIDENCE": conf,
                }
            )
            succ[u] = tgt
            state[u] = {
                "GRADE": "TIER3_HEADWATER",
                "ROUTE_ROW": sr,
                "ROUTE_COL": sc_,
                "ROUTE_ACC": sa,
                "SNAP_MODE": "T3",
                "NOTE": f"Headwater trace {steps} steps -> {tgt} ({conf})",
            }
        else:
            state[u] = {
                "GRADE": "TIER4_ISOLATED",
                "ROUTE_ROW": sr,
                "ROUTE_COL": sc_,
                "ROUTE_ACC": sa,
                "SNAP_MODE": "T3",
                "NOTE": f"T3 trace {st}",
            }
    st_df = pd.DataFrame([{"NODE_UID": u, **v} for u, v in state.items()])
    return st_df, pd.DataFrame(edges)
