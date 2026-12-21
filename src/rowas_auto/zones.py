"""Automated zone-outlet derivation and audit-only estuary masking."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .grid import D8_OFFSET, VALID_CODES


def downstream_index(ptr):
    """Return (valid_mask, down_rows, down_cols) for every valid D8 pointer cell."""
    n_rows, n_cols = ptr.shape
    dr = np.zeros(ptr.shape, np.int8)
    dc = np.zeros(ptr.shape, np.int8)
    for code, (a, b) in D8_OFFSET.items():
        m = ptr == code
        dr[m], dc[m] = a, b
    rows = np.arange(n_rows, dtype=np.int32)[:, None] + dr
    cols = np.arange(n_cols, dtype=np.int32)[None, :] + dc
    v = np.isin(ptr, VALID_CODES) & (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    return v, rows, cols


def derive_zone_outlets(ptr, acc, zone_raster, min_acc_cells, min_share_of_zone_max, reentry_check_cells=200):
    """Derive terminal zone outlets (Rule R-O1) from the conditioned D8 flow grid.

    A candidate outlet is a valid cell inside a zone whose D8 downstream neighbor lies outside
    that zone and whose accumulation meets min_acc_cells. Candidates whose downstream path
    re-enters the same zone within reentry_check_cells steps are discarded (boundary meandering).
    Within each zone, all final outlets with accumulation >= min_share_of_zone_max * max_outlet_acc
    are retained and ranked by descending accumulation (rank 1 = primary outlet).

    Returns list of tuples: (zone_id, row, col, acc, rank, down_zone_id).
    """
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
    """Build audit-only estuary/tidal-plain mask (Rule R-E1).

    Selects valid land cells within max_dist_km of the ocean mask and elevation <= max_elev_m,
    keeping only components 8-connected to the ocean mask to exclude inland depressions.
    """
    dist = ndimage.distance_transform_edt(~ocean) * cell_m / 1000.0
    m = land_valid & (dist <= max_dist_km) & (dem <= max_elev_m)
    lab, _ = ndimage.label(m | ocean, structure=np.ones((3, 3), bool))
    sea_labels = np.unique(lab[ocean & (lab > 0)])
    return m & np.isin(lab, sea_labels)
