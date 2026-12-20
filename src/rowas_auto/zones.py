# -*- coding: utf-8 -*-
"""分区出口自动派生与河口区自动掩膜（通用规则）。"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .grid import D8_OFFSET, VALID_CODES


def downstream_index(ptr):
    """返回每个有效指针像元的下游行列（无效处为 -1）。"""
    n_rows, n_cols = ptr.shape
    dr = np.zeros(ptr.shape, np.int8); dc = np.zeros(ptr.shape, np.int8)
    for code, (a, b) in D8_OFFSET.items():
        m = ptr == code
        dr[m], dc[m] = a, b
    rows = np.arange(n_rows, dtype=np.int32)[:, None] + dr
    cols = np.arange(n_cols, dtype=np.int32)[None, :] + dc
    v = np.isin(ptr, VALID_CODES) & (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    return v, rows, cols


def derive_zone_outlets(ptr, acc, zone_raster, min_acc_cells, min_share_of_zone_max, reentry_check_cells=200):
    """R-O1 分区出口：分区内有效像元、其 D8 下游落在本区以外（他区、区外或无效），且 acc ≥ 门槛；
    "最终出口"判定：自出口沿 D8 下行 reentry_check_cells 格内若重新进入本区，则不是最终出口（干流贴边反复穿越）；
    同一分区内取 acc ≥ r × 该区最大出口 acc 的全部最终出口（多出口），按 acc 降序编号，第 1 个为主出口。
    返回 [(zone_id, row, col, acc, rank, down_zone_id)]。"""
    v, rows, cols = downstream_index(ptr)
    rr, cc = np.nonzero(v & (zone_raster > 0) & (acc >= min_acc_cells))
    z = zone_raster[rr, cc]
    dz = zone_raster[rows[rr, cc], cols[rr, cc]]
    exit_ = dz != z
    rr, cc, z, dz = rr[exit_], cc[exit_], z[exit_], dz[exit_]
    final = np.ones(rr.shape, bool)
    for i in range(rr.size):
        r, c, zz = rows[rr[i], cc[i]], cols[rr[i], cc[i]], z[i]
        for _ in range(reentry_check_cells):
            if not v[r, c]:
                break
            r, c = rows[r, c], cols[r, c]
            if zone_raster[r, c] == zz:
                final[i] = False
                break
    rr, cc, z, dz = rr[final], cc[final], z[final], dz[final]
    a = acc[rr, cc]
    out = []
    for zid in np.unique(z):
        m = z == zid
        amax = a[m].max()
        keep = np.nonzero(m & (a >= min_share_of_zone_max * amax))[0]
        keep = keep[np.argsort(-a[keep])]
        for k, i in enumerate(keep, 1):
            out.append((int(zid), int(rr[i]), int(cc[i]), float(a[i]), k, int(dz[i])))
    return out


def estuary_mask(dem, land_valid, ocean, cell_m, max_dist_km, max_elev_m):
    """R-E1 河口/感潮平原区：陆地有效像元中，距海（海面掩膜）欧氏距离 ≤ D 且高程 ≤ H 的部分，
    再只保留与海相连的连通块（避免内陆低地被误纳入）。"""
    dist = ndimage.distance_transform_edt(~ocean) * cell_m / 1000.0
    m = land_valid & (dist <= max_dist_km) & (dem <= max_elev_m)
    lab, n = ndimage.label(m | ocean, structure=np.ones((3, 3), bool))
    sea_labels = np.unique(lab[ocean & (lab > 0)])
    return m & np.isin(lab, sea_labels)
