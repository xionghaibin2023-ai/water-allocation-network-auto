# -*- coding: utf-8 -*-
"""D8 栅格基础操作：节点吸附、聚簇、逐格追踪。

算法口径复刻 S16 `02_吸附追踪.py` 与管线 `01_四档T2T3重算.py`：
- 吸附：以原始像元为中心，半径 R 圆内取合法指针且 acc ≥ 门槛的像元，排序键 (-acc, dist, row, col)；
- 聚簇：同一吸附像元的节点合为一簇，簇代表按身份优先级（水库 > 人为断面 > 自然断面）再按 UID；
- 追踪：沿 Whitebox 原生 D8 指针逐格下行，遇其他簇停止；无效指针处按是否邻海判 SEA_TERMINAL / D8_SINK。
本模块不含任何流域名、节点名或坐标常量。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Whitebox 原生编码（esri_pntr=False）
D8_OFFSET = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}
VALID_CODES = np.array(list(D8_OFFSET), dtype=np.int16)
CLUSTER_PRIORITY = {"RESERVOIR": 0, "ARTIFICIAL_SECTION": 1, "NATURAL_SECTION": 2}


def valid_pointer(ptr: np.ndarray) -> np.ndarray:
    return np.isin(ptr, VALID_CODES)


def snap_one(ptr, acc, row0, col0, radius_m, cell_m, min_acc, extra_half=0):
    """返回 (row, col, acc, dist_m) 或 None。

    窗口半宽 = int(R/cell) + extra_half：S16 的 T1 吸附取 extra_half=0，T2/T3 取 1（两处原实现不同，照搬）。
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
    """snapped: uid -> (row, col)。返回 (cell->rep_uid, uid->cell, rep->members)。"""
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
    """逐格 D8 追踪器（终止语义同 S16 01 号）。"""

    def __init__(self, ptr, acc, ocean):
        self.ptr, self.acc, self.ocean = ptr, acc, ocean
        self.ocean_near = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool))
        self.n_rows, self.n_cols = ptr.shape

    def trace(self, r, c, rep_of_cell, self_uid, max_steps, ocean_stop=False):
        """ocean_stop=True 复刻底座吸附追踪（02 号）：进入海面像元即判 SEA_TERMINAL。"""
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
    """返回从 (r,c) 起沿 D8 的像元序列（含起点）。"""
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
