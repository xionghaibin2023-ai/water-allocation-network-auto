"""Core D8 raster primitives: node snapping, same-cell clustering, and step-by-step tracing.

Conventions:
  - Snapping: select valid D8 pointer cells with accumulation >= threshold inside radius R,
    ordered by (-acc, dist, row, col).
  - Clustering: nodes sharing one snapped cell form a cluster whose representative follows
    type priority (RESERVOIR > ARTIFICIAL_SECTION > NATURAL_SECTION) then NODE_UID.
  - Tracing: follow native Whitebox D8 pointers (esri_pntr=False) until hitting another cluster
    or an invalid pointer (classified as SEA_TERMINAL if adjacent to ocean/sink mask, else D8_SINK).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Whitebox native D8 pointer encoding (esri_pntr=False)
D8_OFFSET = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}
VALID_CODES = np.array(list(D8_OFFSET), dtype=np.int16)
CLUSTER_PRIORITY = {"RESERVOIR": 0, "ARTIFICIAL_SECTION": 1, "NATURAL_SECTION": 2}


def valid_pointer(ptr: np.ndarray) -> np.ndarray:
    """Return boolean mask of cells holding a valid Whitebox D8 flow pointer."""
    return np.isin(ptr, VALID_CODES)


def snap_one(ptr, acc, row0, col0, radius_m, cell_m, min_acc, extra_half=0):
    """Snap a single point to the highest-accumulation valid D8 cell within radius_m.

    Returns (row, col, acc, dist_m) or None if no valid candidate exists.
    Window half-width is int(radius_m / cell_m) + extra_half (0 for Tier-1, 1 for Tier-2/3).
    """
    n_rows, n_cols = ptr.shape
    rad = int(radius_m / cell_m) + extra_half
    rmin, rmax = max(0, row0 - rad), min(n_rows, row0 + rad + 1)
    cmin, cmax = max(0, col0 - rad), min(n_cols, col0 + rad + 1)
    if rmin >= rmax or cmin >= cmax:
        return None
    pw = ptr[rmin:rmax, cmin:cmax]
    aw = acc[rmin:rmax, cmin:cmax]
    ok = np.isin(pw, VALID_CODES) & np.isfinite(aw) & (aw >= min_acc)
    rr, cc = np.nonzero(ok)
    if rr.size == 0:
        return None
    dist = np.hypot((rr + rmin - row0) * cell_m, (cc + cmin - col0) * cell_m)
    keep = dist <= radius_m
    if not keep.any():
        return None
    rr, cc, dist = rr[keep], cc[keep], dist[keep]
    av = aw[rr, cc]
    k = np.lexsort((cc, rr, dist, -av))[0]
    return int(rr[k] + rmin), int(cc[k] + cmin), float(av[k]), float(dist[k])


def build_clusters(snapped: dict[str, tuple[int, int]], node_type: dict[str, str]):
    """Group snapped nodes sharing the same cell.

    Parameters
    ----------
    snapped : dict[str, tuple[int, int]]
        Mapping from NODE_UID to (row, col).
    node_type : dict[str, str]
        Mapping from NODE_UID to node type.

    Returns
    -------
    tuple[dict[tuple[int, int], str], dict[str, list[str]]]
        (cell -> representative NODE_UID, representative NODE_UID -> list of member NODE_UIDs).
    """
    order = sorted(snapped, key=lambda u: (CLUSTER_PRIORITY.get(node_type[u], 9), u))
    rep_of_cell: dict[tuple[int, int], str] = {}
    members: dict[str, list[str]] = {}
    for u in order:
        cell = snapped[u]
        if cell not in rep_of_cell:
            rep_of_cell[cell] = u
            members[u] = []
        members[rep_of_cell[cell]].append(u)
    return rep_of_cell, members


class Tracer:
    """Step-by-step D8 downstream tracer across a conditioned pointer grid."""

    def __init__(self, ptr, acc, ocean):
        self.ptr, self.acc, self.ocean = ptr, acc, ocean
        self.ocean_near = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
        self.n_rows, self.n_cols = ptr.shape

    def trace(self, r, c, rep_of_cell, self_uid, max_steps, ocean_stop=False):
        """Trace downstream from (r, c) until hitting another cluster or terminal condition.

        When ocean_stop=True, stepping into an ocean/terminal mask cell terminates immediately
        with status SEA_TERMINAL.
        """
        ptr, ocean = self.ptr, self.ocean
        seen = set()
        for step in range(1, max_steps + 1):
            v = int(ptr[r, c])
            if v not in D8_OFFSET:
                st = "SEA_TERMINAL" if (ocean[r, c] or self.ocean_near[r, c]) else "D8_SINK"
                return st, None, step, r, c
            dr, dc = D8_OFFSET[v]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols):
                st = "SEA_TERMINAL" if (ocean_stop and self.ocean_near[r, c]) else "D8_SINK_OFFGRID"
                return st, None, step, r, c
            if (nr, nc) in seen:
                return "D8_LOOP", None, step, nr, nc
            seen.add((nr, nc))
            r, c = nr, nc
            if ocean_stop and ocean[r, c]:
                return "SEA_TERMINAL", None, step, r, c
            hit = rep_of_cell.get((r, c))
            if hit is not None and hit != self_uid:
                return "D8_DOWNSTREAM_NODE_REACHED", hit, step, r, c
        return "TRACE_LIMIT", None, max_steps, r, c


def path_cells(ptr, r, c, max_steps):
    """Return the sequence of (row, col) cells traced along D8 pointers starting at (r, c)."""
    n_rows, n_cols = ptr.shape
    out = [(r, c)]
    for _ in range(max_steps):
        v = int(ptr[r, c])
        if v not in D8_OFFSET:
            break
        dr, dc = D8_OFFSET[v]
        r, c = r + dr, c + dc
        if not (0 <= r < n_rows and 0 <= c < n_cols):
            break
        out.append((r, c))
    return out
