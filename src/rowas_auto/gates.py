"""Six consecutive topological and hydrological hard gates (G1-G6) for network auditing.

Gate definitions:
  - G1: Top-k highest-accumulation resolved nodes all reach the ocean or data-defined terminal sink.
  - G2: Outside-basin non-ocean terminal leakage from in-basin cells < outside_leak_max_frac * global_max_acc.
  - G3: Maximum non-ocean terminal accumulation < max(non_ocean_abs_cells, non_ocean_rel_frac * global_max_acc).
  - G4: Unresolved node fraction <= max_unresolved_frac.
  - G5: D8_SINK node count <= max(1, floor(max_sink_nodes_frac * n_input)).
  - G6: Unique node UID count equals input node count (full node coverage).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .grid import D8_OFFSET, VALID_CODES


def raster_terminal_metrics(
    ptr,
    acc,
    ocean,
    boundary_mask=None,
    land_valid=None,
    ptr_nodata=-32768,
    ptr_path=None,
    work=None,
    leak_min_frac=0.01,
):
    """Compute raster-level terminal accumulation metrics for Gates G2 and G3.

    A non-ocean terminal is a valid land cell lacking a valid D8 pointer and not 8-adjacent
    to the ocean/terminal mask. When ptr_path and work are provided, G2 evaluates upstream
    in-basin contributing cells for each outside-basin terminal candidate via Whitebox watershed
    so neighboring-basin outflows across the clip edge are not falsely counted as basin leakage.
    """
    from scipy import ndimage

    if land_valid is None:
        land_valid = ptr != ptr_nodata
    ocean_near = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
    term = land_valid & ~np.isin(ptr, VALID_CODES) & ~ocean_near
    a = acc.astype("float64")
    ok = np.isfinite(a) & (a > -30000)
    gmax = float(a[ok].max())
    tv = np.where(term & ok, a, -1.0)
    out = {
        "global_max_acc": gmax,
        "non_ocean_terminal_cells": int(term.sum()),
        "non_ocean_terminal_max_acc": float(max(tv.max(), 0.0)),
    }
    if boundary_mask is not None:
        to = np.where(~boundary_mask, tv, -1.0)
        out["outside_non_ocean_max_acc_raw"] = float(max(to.max(), 0.0))
        cut_edge = ndimage.binary_dilation(~land_valid & ~ocean_near, structure=np.ones((3, 3), bool))
        out["cut_edge_terminal_cells"] = int((term & cut_edge).sum())
        out["outside_non_ocean_max_acc"] = out["outside_non_ocean_max_acc_raw"]
        if ptr_path is not None and work is not None:
            cand = np.argwhere((to >= leak_min_frac * gmax) & (to > 0))
            out["G2_candidate_terminal_count"] = int(len(cand))
            leak = 0.0
            if len(cand):
                import rasterio
                import whitebox

                work = Path(work)
                work.mkdir(parents=True, exist_ok=True)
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
                wbt = whitebox.WhiteboxTools()
                wbt.verbose = False
                assert wbt.watershed(str(ptr_path), str(pp), str(wp), esri_pntr=False) == 0
                with rasterio.open(wp) as s:
                    ws = s.read(1)
                lab = np.where(boundary_mask & (ws > 0) & (ws <= len(cand)), ws, 0).astype("int64")
                cnt = np.bincount(lab.ravel(), minlength=len(cand) + 1)[1:]
                del ws, lab
                out["G2_candidate_in_basin_cells"] = [
                    [int(r), int(c), float(a[r, c]), int(n)] for (r, c), n in zip(cand, cnt)
                ]
                leak = float(cnt.max())
            out["outside_non_ocean_max_acc"] = leak
    return out


def pixel_terminal(ptr, ocean_near, ocean, r, c, max_steps=2_000_000):
    """Trace downstream pixel-by-pixel ignoring nodes; returns SEA_TERMINAL / D8_SINK / OFFGRID / LOOP."""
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
    """Follow the node DAG downstream to its terminal status. edges_by_src maps uid -> (status, target)."""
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
    """Evaluate all six hard gates (G1-G6) and return (all_passed, detail_dict)."""
    gmax = raster["global_max_acc"]
    abs_cells = cfg_g["non_ocean_abs_cells"]
    thr = max(abs_cells, cfg_g["non_ocean_rel_frac"] * gmax)
    detail = {
        "G1_topk_all_terminal": all(s == "SEA_TERMINAL" for _, s in topk_status),
        "G2_outside_non_ocean_leak_frac": (raster.get("outside_non_ocean_max_acc", np.nan) / gmax) if gmax else np.nan,
        "G3_non_ocean_terminal_max_acc": raster["non_ocean_terminal_max_acc"],
        "G3_threshold_cells": thr,
        "G4_unresolved_frac": unresolved / n_input if n_input else np.nan,
        "G5_d8_sink_nodes": d8_sink_nodes,
        "G6_node_coverage": (n_unique == n_input),
    }
    passes = {
        "G1": detail["G1_topk_all_terminal"],
        "G2": (not np.isfinite(detail["G2_outside_non_ocean_leak_frac"]))
        or detail["G2_outside_non_ocean_leak_frac"] < cfg_g["outside_leak_max_frac"],
        "G3": detail["G3_non_ocean_terminal_max_acc"] < thr,
        "G4": detail["G4_unresolved_frac"] <= cfg_g["max_unresolved_frac"],
        "G5": d8_sink_nodes <= max(1, int(cfg_g["max_sink_nodes_frac"] * n_input)),
        "G6": detail["G6_node_coverage"],
    }
    detail["topk"] = topk_status
    detail["per_gate"] = passes
    detail["all_passed"] = all(passes.values())
    return detail["all_passed"], detail


def evaluate_gates(ptr, acc, ocean, nodes, states, edges, boundary_mask, cfg, ptr_path=None, work=None, endo=None):
    """Evaluate Gates G1-G6 on a conditioned D8 grid and resolved network.

    When endo (endorheic terminal sink mask, already merged into ocean) is provided, G1 checks
    whether top-k nodes reach ocean or a data-defined endorheic sink and logs per-node terminal
    types ("ENDO" vs "SEA") in G1_terminal_types.
    """
    from scipy import ndimage

    g = cfg["gates"]
    raster = raster_terminal_metrics(
        ptr,
        acc,
        ocean,
        boundary_mask,
        ptr_path=ptr_path,
        work=work,
        leak_min_frac=g["outside_leak_max_frac"],
    )
    t1 = states[~states.SNAP_MODE.isin(["T2", "T3", ""]) & states.SNAP_MODE.notna()]
    top = t1.sort_values("ROUTE_ACC", ascending=False).head(g["top_k_trunk"])
    on = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
    topk = [(r.NODE_UID, pixel_terminal(ptr, on, ocean, int(r.ROUTE_ROW), int(r.ROUTE_COL))) for r in top.itertuples()]
    n = len(nodes)
    sinks = int((edges.TRACE_STATUS == "D8_SINK").sum())
    cell_km2 = (cfg["grid"]["cell_m"] / 1000) ** 2
    _, detail = gate_verdict(n, nodes.NODE_UID.nunique(), len(t1), n - len(t1), sinks, topk, raster, g, cell_km2)
    detail["raster"] = raster
    if endo is not None:
        e_near = ndimage.binary_dilation(endo, structure=np.ones((3, 3), bool))
        kinds = []
        for r in top.itertuples():
            er, ec = _trace_end(ptr, ocean, int(r.ROUTE_ROW), int(r.ROUTE_COL))
            kinds.append((r.NODE_UID, "ENDO" if e_near[er, ec] else "SEA"))
        detail["G1_terminal_types"] = kinds
    return detail


def _trace_end(ptr, ocean, r, c, max_steps=2_000_000):
    """Trace downstream pixel-by-pixel and return the terminal (row, col) cell for auditing."""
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
