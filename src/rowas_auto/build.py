"""Unified network builder: build_network(dem, rivers, nodes, units, config) -> derived outputs.

Outputs written to out_dir:
  - nodes.gpkg
  - spill_dag.csv
  - unit_node_shares.csv
  - merge_decisions.csv (when consolidations occur)
  - audit.json (including Gates G1-G6 and four-way pixel conservation)

Core inputs:
  - dem    : DEM path (any CRS; global rasters are read strictly by basin window).
  - rivers : GeoDataFrame with river grade column GRADE (1 = highest) and line geometries.
  - nodes  : DataFrame with NODE_UID, NODE_TYPE, NAME, LON, LAT, and optional AREA_KM2, ZONE.
  - units  : GeoDataFrame with UNIT_CODE, UNIT_NAME, ZONE, and polygon geometries.
  - ocean  : Optional precomputed ocean mask raster aligned with the analysis grid.
"""
from __future__ import annotations

import copy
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
    """Compute least-cost 8-connected path from basin mouth (r0, c0) to the nearest coastal cell.

    Edge weight = step * (1 + mean(max(elev, 0)) / elev_w) to favor low-lying estuarine pathways.
    Returns (path_mask_or_None, audit_dict).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    rad = int(radius_km * 1000.0 / cell)
    r1, r2 = max(0, r0 - rad), min(dem.shape[0], r0 + rad + 1)
    c1, c2 = max(0, c0 - rad), min(dem.shape[1], c0 + rad + 1)
    z = dem[r1:r2, c1:c2]
    oc = ocean[r1:r2, c1:c2]
    ok = np.isfinite(z) & ~oc
    target = ok & ndimage.binary_dilation(oc, structure=np.ones((3, 3), bool))
    if not target.any():
        return None, {"status": "no_coastal_cell_in_radius"}
    h, w = z.shape
    idx = np.full(z.shape, -1, dtype=np.int64)
    idx[ok] = np.arange(int(ok.sum()))
    zc = np.where(ok, np.maximum(z, 0.0), 0.0)
    rows, cols, wts = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a_sl = (slice(0, h - dr), slice(max(0, -dc), w - max(0, dc)))
        b_sl = (slice(dr, h), slice(max(0, dc), w + min(0, dc)))
        m = ok[a_sl] & ok[b_sl]
        step = cell * (np.sqrt(2.0) if dr and dc else 1.0)
        wt = step * (1.0 + 0.5 * (zc[a_sl] + zc[b_sl]) / elev_w)
        ia, ib = idx[a_sl][m], idx[b_sl][m]
        rows += [ia, ib]
        cols += [ib, ia]
        wts += [wt[m], wt[m]]
    n = int(ok.sum())
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    src = int(idx[r0 - r1, c0 - c1])
    dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
    tid = idx[target]
    td = dist[tid]
    if not np.isfinite(td).any():
        return None, {"status": "disconnected_from_coast"}
    k = int(tid[np.argmin(td)])
    path = []
    while k >= 0 and k != src:
        path.append(k)
        k = int(pred[k])
    path.append(src)
    flat = np.flatnonzero(ok)[np.array(path)]
    pr, pc = np.unravel_index(flat, z.shape)
    mask = np.zeros(dem.shape, bool)
    mask[pr + r1, pc + c1] = True
    steps = np.hypot(np.diff(pr), np.diff(pc)).sum() * cell / 1000.0
    return mask, {
        "status": "channel_built",
        "channel_length_km": round(float(steps), 2),
        "channel_max_elev_m": round(float(z[pr, pc].max()), 2),
        "endpoint_rowcol": [int(pr[0] + r1), int(pc[0] + c1)],
        "search_radius_km": radius_km,
    }


def _read_across_antimeridian(src, b):
    """Read and stitch geographic DEM windows crossing the 180-degree antimeridian (+pm=180).

    Drops the duplicate wrap-around column on global grids wider than 360 degrees by one pixel.
    """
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
    """Split a geographic bounding box across the antimeridian when xmin > xmax."""
    if wb[0] <= wb[2]:
        return [wb]
    return [(wb[0], wb[1], 180.0, wb[3]), (-180.0, wb[1], wb[2], wb[3])]


def condition_dem(
    dem_path,
    basin_ll,
    rivers,
    cfg,
    work: Path,
    log=print,
    ocean_path=None,
    grid=None,
    mouth_ll=None,
    terminals=None,
    basin_endorheic=False,
    _probe=False,
    land_paths=None,
):
    """Condition the basin DEM, burn graded rivers, apply boundary wall, and compute D8 flow grids.

    Parameters
    ----------
    terminals : iterable of shapely geometries | None
        Optional endorheic terminal sink geometries (EPSG:4326) merged into the drainage outlet mask.
    _probe : bool
        Internal flag used by tiered estuary-channel search to evaluate candidate channels without
        writing files or invoking WhiteboxTools.
    grid : tuple | None
        Optional explicit (crs, transform, shape) overriding automatic LAEA grid construction.
    mouth_ll : tuple[float, float] | None
        Optional basin mouth (lon, lat) for mouth-wall exemption and mouth-to-sea channel search.
    """
    gc_, cc = cfg["grid"], cfg["conditioning"]
    cell = gc_["cell_m"]
    crs = _laea(basin_ll) if gc_["crs"] == "auto_laea" else CRS.from_user_input(gc_["crs"])
    basin = gpd.GeoSeries([basin_ll], crs="EPSG:4326").to_crs(crs)
    clip = basin.buffer(gc_["buffer_km"] * 1000.0)

    if grid is not None:
        crs, transform, (height, width) = grid
        basin = gpd.GeoSeries([basin_ll], crs="EPSG:4326").to_crs(crs)
        clip = basin.buffer(gc_["buffer_km"] * 1000.0)
        x0, y0 = transform.c, transform.f - height * cell
    else:
        x0, y0, x1, y1 = clip.buffer(2 * gc_["buffer_km"] * 1000.0).total_bounds
        E = cc.get("mouth_clip_extend_km", 0.0)
        if E > 0 and mouth_ll is not None:
            mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
            m = (E + 2 * gc_["buffer_km"]) * 1000.0
            x0, y0, x1, y1 = min(x0, mx[0] - m), min(y0, my[0] - m), max(x1, mx[0] + m), max(y1, my[0] + m)
        x0, y0 = np.floor(x0 / cell) * cell, np.floor(y0 / cell) * cell
        width, height = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
        transform = rasterio.transform.from_origin(x0, y0 + height * cell, cell, cell)

    with rasterio.open(dem_path) as src:
        b = transform_bounds(crs, src.crs, x0, y0, x0 + width * cell, y0 + height * cell, densify_pts=21)
        if b[0] > b[2] and src.crs.is_geographic:
            raw, src_tr, src_crs = _read_across_antimeridian(src, b)
            if src.nodata is not None:
                raw[raw == src.nodata] = np.nan
            raw[np.abs(raw) > 1e6] = np.nan
            log("DEM window crosses antimeridian (180 deg); stitching west/east halves with +pm=180")
        else:
            win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
            raw = src.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
            if src.nodata is not None:
                raw[raw == src.nodata] = np.nan
            raw[np.abs(raw) > 1e6] = np.nan
            src_tr = src.window_transform(win)
            src_crs = src.crs
    log(f"DEM window read: shape={raw.shape} (windowed read, full global raster not loaded)")
    dem = np.full((height, width), np.nan, dtype="float32")
    reproject(
        raw,
        dem,
        src_transform=src_tr,
        src_crs=src_crs,
        dst_transform=transform,
        dst_crs=crs,
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    del raw
    unit = cfg.get("dem_unit_scale", 1.0)
    dem *= unit
    shape = dem.shape
    inside = rasterize([(g, 1) for g in clip], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
    basin_mask = rasterize([(g, 1) for g in basin], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1

    # Extend clip mask around the basin mouth so estuarine land between mouth and ocean remains valid
    clip_extend_cells = 0
    E = cc.get("mouth_clip_extend_km", 0.0)
    if E > 0 and mouth_ll is not None:
        mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
        mr, mc = (my[0] - transform.f) / transform.e, (mx[0] - transform.c) / transform.a
        rr_, cc_ = np.ogrid[: shape[0], : shape[1]]
        disk = np.hypot(rr_ - mr, cc_ - mc) * cell <= E * 1000.0
        clip_extend_cells = int((disk & ~inside).sum())
        inside |= disk
        del disk

    # Ocean mask construction
    if ocean_path:
        with rasterio.open(ocean_path) as s:
            ocean = s.read(1) == 1
    else:
        cand = ~np.isfinite(dem) | (dem <= cc["sea_level_m"])
        lab, _ = ndimage.label(cand, structure=np.ones((3, 3), bool))
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        ocean = np.isin(lab, edge[edge > 0])
        mode = cc.get("sea_mode", "edge")
        if mode == "ocean_anchor":
            nd = ~np.isfinite(dem)
            lab2, _ = ndimage.label(nd, structure=np.ones((3, 3), bool))
            e2 = np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))
            anchor = np.isin(lab2, e2[e2 > 0])
            del lab2
            keep = np.unique(lab[anchor & ocean])
            ocean = np.isin(lab, keep[keep > 0])
        elif mode == "coastline" and land_paths:
            from shapely.geometry import box

            wb = transform_bounds(crs, "EPSG:4326", x0, y0, x0 + width * cell, y0 + height * cell, densify_pts=21)
            land = np.zeros(shape, bool)
            for p in land_paths:
                for wbp in _bbox_parts(wb):
                    lg = gpd.read_file(p, bbox=wbp, engine="pyogrio")
                    if len(lg):
                        lg = gpd.GeoSeries(
                            [g.intersection(box(*wbp).buffer(0.5)) for g in lg.set_crs("EPSG:4326", allow_override=True).geometry],
                            crs="EPSG:4326",
                        ).to_crs(crs)
                        land |= (
                            rasterize(
                                [(g, 1) for g in lg if not g.is_empty],
                                out_shape=shape,
                                transform=transform,
                                fill=0,
                                dtype="uint8",
                            )
                            == 1
                        )
            ocean = ~land
        del lab

    # Endorheic terminal sinks merged into the outlet mask (tracked separately in endo for __ENDO__ labeling)
    endo = None
    if terminals:
        tg = gpd.GeoSeries(list(terminals), crs="EPSG:4326").to_crs(crs)
        tg = tg.where(~tg.geom_type.isin(["Point", "MultiPoint"]), tg.buffer(cell))
        endo = rasterize([(g, 1) for g in tg], out_shape=shape, transform=transform, fill=0, dtype="uint8", all_touched=True) == 1
        inside |= endo
        ocean = ocean | endo

    # Least-cost mouth-to-sea connector channel when mouth lies farther than boundary_wall_sea_exempt_km from ocean
    channel, ch_audit = None, {"triggered": False}
    Rch = cc.get("mouth_channel_max_km", 0.0)
    if Rch > 0 and mouth_ll is not None:
        mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
        r0, c0 = int((my[0] - transform.f) / transform.e), int((mx[0] - transform.c) / transform.a)
        if 0 <= r0 < shape[0] and 0 <= c0 < shape[1] and np.isfinite(dem[r0, c0]) and not ocean[r0, c0]:
            d_sea = float(ndimage.distance_transform_edt(~ocean)[r0, c0]) * cell / 1000.0
            ch_audit["mouth_to_sea_dist_km"] = round(d_sea, 2)
            if d_sea > cc["boundary_wall_sea_exempt_km"]:
                channel, info = _sea_channel(dem, ocean, r0, c0, cell, Rch, cc.get("mouth_channel_elev_weight_m", 1.0))
                ch_audit.update({"triggered": True, **info})
                if channel is not None:
                    inside |= ndimage.binary_dilation(channel, structure=np.ones((3, 3), bool))

    if _probe:
        zs = dem[channel] if channel is not None else None
        return ch_audit, (
            {
                "channel_elev_p95_m": round(float(np.percentile(zs, 95)), 2),
                "channel_elev_mean_m": round(float(zs.mean()), 2),
                "grid_shape": [int(shape[0]), int(shape[1])],
            }
            if zs is not None
            else {"grid_shape": [int(shape[0]), int(shape[1])]}
        )

    # Tiered fallback estuary search when base radius fails to reach ocean
    tiers = sorted(float(t) for t in (cc.get("mouth_channel_tiers_km") or []) if float(t) > Rch)
    if tiers and channel is None and ch_audit.get("triggered"):
        thr = float(cc.get("mouth_channel_tier_max_elev_m", 5.5))
        ladder = []
        for T in tiers:
            sub = copy.deepcopy(cfg)
            sub["conditioning"].update(
                {"mouth_clip_extend_km": max(float(E), T), "mouth_channel_max_km": T, "mouth_channel_tiers_km": []}
            )
            a, st = condition_dem(
                dem_path,
                basin_ll,
                rivers,
                sub,
                work,
                log=log,
                ocean_path=ocean_path,
                grid=grid,
                mouth_ll=mouth_ll,
                terminals=terminals,
                basin_endorheic=basin_endorheic,
                _probe=True,
                land_paths=land_paths,
            )
            ok = a.get("status") == "channel_built" and float(a["channel_max_elev_m"]) <= thr
            ladder.append(
                {
                    "tier_km": T,
                    "clip_extend_km": max(float(E), T),
                    **{k: v for k, v in a.items() if k != "triggered"},
                    **st,
                    "criterion_passed": bool(ok),
                }
            )
            log(f"Tiered estuary search: {T} km -> {ladder[-1]}")
            if ok:
                del dem, inside, basin_mask, ocean
                res = condition_dem(
                    dem_path,
                    basin_ll,
                    rivers,
                    sub,
                    work,
                    log=log,
                    ocean_path=ocean_path,
                    grid=grid,
                    mouth_ll=mouth_ll,
                    terminals=terminals,
                    basin_endorheic=basin_endorheic,
                    land_paths=land_paths,
                )
                res["audit"]["sea_channel"]["tiered_expansion"] = {
                    "base_radius_km": Rch,
                    "max_elev_threshold_m": thr,
                    "tier_probes": ladder,
                    "adopted_tier_km": T,
                    "status": "adopted",
                }
                return res
        fail = "no_coastal_cell_within_max_tier" if all(x.get("status") != "channel_built" for x in ladder) else "channel_max_elev_exceeded"
        ch_audit["tiered_expansion"] = {
            "base_radius_km": Rch,
            "max_elev_threshold_m": thr,
            "tier_probes": ladder,
            "adopted_tier_km": None,
            "status": "not_adopted",
            "failure_mode": fail,
        }

    land = inside & np.isfinite(dem) & ~ocean
    # Fill interior NoData holes by nearest valid neighbor
    holes = inside & ~np.isfinite(dem) & ~ocean
    if holes.any():
        idx = ndimage.distance_transform_edt(~np.isfinite(dem), return_distances=False, return_indices=True)
        dem[holes] = dem[idx[0][holes], idx[1][holes]]
        land |= holes
        del idx

    # Coastal drainage outlets
    near_sea = ndimage.binary_dilation(ocean, structure=np.ones((3, 3), bool)) & land
    drain = near_sea & (dem < cc["edge_outlet_max_elev_m"])

    # Graded stream burning
    burn = np.zeros(shape, dtype="float32")
    river_mask = np.zeros(shape, bool)
    order = None
    if rivers is not None and len(rivers):
        rv = rivers.to_crs(crs)
        if "ORD_STRA" in rv:
            order = np.zeros(shape, dtype="int16")
            for o in sorted(rv.ORD_STRA.dropna().astype(int).unique()):
                m = (
                    rasterize([(g, 1) for g in rv[rv.ORD_STRA == o].geometry], out_shape=shape, transform=transform, fill=0, dtype="uint8")
                    == 1
                )
                order[m] = np.maximum(order[m], o)
        for grade, depth in sorted(cc["burn_depth_by_grade_m"].items(), key=lambda kv: -int(kv[0])):
            sel = rv[rv.GRADE.astype(int) == int(grade)]
            if len(sel):
                m = rasterize([(g, 1) for g in sel.geometry], out_shape=shape, transform=transform, fill=0, dtype="uint8") == 1
                burn[m] = np.maximum(burn[m], depth)
                river_mask |= m
    river_mask &= land
    if channel is not None:
        ch = channel & land & ~drain
        burn[ch] = np.maximum(burn[ch], float(cc["burn_depth_by_grade_m"]["1"]))
        river_mask |= ch

    # Optional straight-line river-tip-to-coast connector (disabled by default)
    n_conn, conn_cells = 0, 0
    if cc.get("mouth_connect_max_km", 0) > 0 and rivers is not None and len(rivers) and drain.any():
        from rasterio.transform import rowcol
        from scipy.spatial import cKDTree

        dr = np.argwhere(drain)
        tree = cKDTree(dr)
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
            rr = np.round(np.linspace(r, tr_, n)).astype(int)
            cc_ = np.round(np.linspace(c, tc_, n)).astype(int)
            m = land[rr, cc_] & ~drain[rr, cc_]
            depth = float(cc["burn_depth_by_grade_m"].get(str(gr), 6.0))
            burn[rr[m], cc_[m]] = np.maximum(burn[rr[m], cc_[m]], depth)
            river_mask[rr[m], cc_[m]] = True
            n_conn += 1
            conn_cells += int(m.sum())

    est = estuary_mask(
        np.nan_to_num(dem, nan=1e9),
        land,
        ocean,
        cell,
        cc["estuary_max_dist_to_sea_km"],
        cc["estuary_max_elev_m"],
    )
    out = np.where(land, dem - burn * river_mask, -32768.0).astype("float32")
    out[drain] = -1000.0

    # Basin boundary wall (1-cell ring outside basin, exempted near sea, mouth, and sea channel)
    wall_cells = mouth_exempt = 0
    if cc.get("boundary_wall_m", 0) > 0:
        ring = ndimage.binary_dilation(basin_mask, structure=np.ones((3, 3), bool)) & ~basin_mask & land & ~drain
        k = max(1, int(round(cc["boundary_wall_sea_exempt_km"] * 1000.0 / cell)))
        near = ndimage.binary_dilation(ocean | drain, structure=np.ones((3, 3), bool), iterations=k)
        ring &= ~near
        mouth_exempt = 0
        R = cc.get("boundary_wall_mouth_exempt_km", 0.0)
        if R > 0 and mouth_ll is not None:
            mx, my = rtf("EPSG:4326", crs, [mouth_ll[0]], [mouth_ll[1]])
            mr, mc = (my[0] - transform.f) / transform.e, (mx[0] - transform.c) / transform.a
            rr_, cc2 = np.nonzero(ring)
            hit = np.hypot(rr_ - mr, cc2 - mc) * cell <= R * 1000.0
            ring[rr_[hit], cc2[hit]] = False
            mouth_exempt = int(hit.sum())
        if channel is not None:
            ch_d = ndimage.binary_dilation(channel, structure=np.ones((3, 3), bool))
            ch_audit["channel_wall_exempt_pixels"] = int((ring & ch_d).sum())
            ring &= ~ch_d
        out[ring] += cc["boundary_wall_m"]
        wall_cells = int(ring.sum())
        del ring, near

    prof = {
        "driver": "GTiff",
        "height": shape[0],
        "width": shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -32768.0,
        "compress": "lzw",
        "tiled": True,
    }
    work.mkdir(parents=True, exist_ok=True)
    p_dem = work / "dem_conditioned.tif"
    with rasterio.open(p_dem, "w", **prof) as d:
        d.write(out, 1)
    del out

    import whitebox

    wbt = whitebox.WhiteboxTools()
    wbt.verbose = False
    p_fill, p_ptr, p_acc = work / "dem_filled.tif", work / "d8_pointer.tif", work / "acc.tif"
    for p in (p_fill, p_ptr, p_acc):
        if p.exists():
            p.unlink()
    assert wbt.fill_depressions(str(p_dem), str(p_fill), fix_flats=True) == 0
    assert wbt.d8_pointer(str(p_fill), str(p_ptr), esri_pntr=False) == 0
    assert wbt.d8_flow_accumulation(str(p_fill), str(p_acc), out_type="cells") == 0

    audit = {
        "projection": crs.to_proj4(),
        "grid_shape": [int(shape[0]), int(shape[1])],
        "cell_m": cell,
        "valid_land_pixels": int(land.sum()),
        "ocean_pixels": int(ocean.sum()),
        "filled_hole_pixels": int(holes.sum()),
        "coastal_drain_pixels": int(drain.sum()),
        "burned_river_pixels": int(river_mask.sum()),
        "estuary_sea_connector_lines": n_conn,
        "estuary_sea_connector_pixels": conn_cells,
        "boundary_wall_pixels": wall_cells,
        "mouth_exempt_pixels": mouth_exempt,
        "mouth_clip_extend_pixels": clip_extend_cells,
        "sea_channel": ch_audit,
        "estuary_auto_mask_pixels_audit_only": int(est.sum()),
        "dem_elev_range_m": [float(np.nanmin(dem[land])), float(np.nanmax(dem[land]))],
    }
    if endo is not None:
        audit["endorheic_terminals"] = {"sink_count": len(terminals), "sink_pixels": int(endo.sum())}
    if cc.get("sea_mode", "edge") != "edge":
        audit["sea_mode"] = cc["sea_mode"]
    return {
        "ptr": p_ptr,
        "acc": p_acc,
        "ocean": ocean,
        "inside": inside,
        "drain": drain,
        "river_mask": river_mask,
        "basin_mask": basin_mask,
        "order": order,
        "crs": crs,
        "transform": transform,
        "shape": shape,
        "audit": audit,
        "endo": endo,
        "endo_basin": bool(basin_endorheic and endo is not None),
    }


def build_network(
    dem,
    rivers,
    nodes,
    units,
    config=None,
    out_dir="out",
    ocean=None,
    log=print,
    keep_base=False,
    basin_geom=None,
    mouth_ll=None,
    terminals=None,
    basin_endorheic=False,
    land_paths=None,
):
    """Run full DEM conditioning, zone-outlet derivation, network construction, and file export.

    Optional parameters:
      - keep_base: attach the conditioned base dict as res["base"] for reusing across node scenarios.
      - basin_geom: explicit EPSG:4326 basin boundary polygon (avoids dissolving large unit sets).
      - mouth_ll: (lon, lat) basin mouth coordinate for mouth exemption and channel search.
      - terminals: endorheic terminal sink geometries (EPSG:4326).
      - basin_endorheic: True when the primary basin terminal is endorheic (routes isolated/sink nodes to __ENDO__).
    """
    t0 = time.time()
    cfg = config if isinstance(config, dict) else load_config(config)
    out_dir = Path(out_dir)
    work = out_dir / "_base"
    units = units.copy()
    if basin_geom is not None:
        basin_ll = basin_geom
    else:
        basin_ll = units.to_crs("EPSG:4326").union_all() if len(units) < 5000 else None
    assert basin_ll is not None, "Too many computing units for implicit union_all(); pass explicit basin_geom"
    base = condition_dem(
        dem,
        basin_ll,
        rivers,
        cfg,
        work,
        log=log,
        ocean_path=ocean,
        mouth_ll=mouth_ll,
        terminals=terminals,
        basin_endorheic=basin_endorheic,
        land_paths=land_paths,
    )
    log(f"Conditioning complete: {base['audit']}")
    res = network_on_base(base, nodes, units, cfg, out_dir, log=log)
    res["audit"]["total_elapsed_sec"] = round(time.time() - t0, 1)
    write_outputs(res, out_dir)
    if keep_base:
        res["base"] = base
    return res


def network_on_base(base, nodes, units, cfg, out_dir, log=print):
    """Build the water-allocation network on a pre-conditioned base grid without writing output files."""
    t0 = time.time()
    work = Path(out_dir) / "_base"
    nodes = nodes.copy()
    if "ZONE" not in nodes or nodes.ZONE.isna().all():
        nodes["ZONE"] = assign_zones(nodes, units, "ZONE")
    nodes["ZONE"] = nodes.ZONE.fillna("").astype(str)

    if cfg["zone_outlets"]["derive"]:
        with rasterio.open(base["ptr"]) as s:
            ptr = s.read(1)
        with rasterio.open(base["acc"]) as s:
            acc = s.read(1)
        zones = units.to_crs(base["crs"]).dissolve("ZONE").reset_index()
        zid = {z: i + 1 for i, z in enumerate(zones.ZONE)}
        zr = rasterize(
            [(g, zid[z]) for g, z in zip(zones.geometry, zones.ZONE)],
            out_shape=base["shape"],
            transform=base["transform"],
            fill=0,
            dtype="int32",
        )
        cell_km2 = (cfg["grid"]["cell_m"] / 1000) ** 2
        outs = derive_zone_outlets(
            ptr,
            acc,
            zr,
            cfg["zone_outlets"]["min_acc_km2"] / cell_km2,
            cfg["zone_outlets"]["min_share_of_zone_max"],
        )
        inv = {v: k for k, v in zid.items()}
        tr = base["transform"]
        xs = [tr.c + (c + 0.5) * tr.a for _, r, c, *_ in outs]
        ys = [tr.f + (r + 0.5) * tr.e for _, r, c, *_ in outs]
        lon, lat = rtf(base["crs"], "EPSG:4326", xs, ys)
        zo = pd.DataFrame(
            {
                "NODE_UID": [f"ZOUT_{inv[z]}_{k:02d}" for z, _, _, _, k, _ in outs],
                "NODE_TYPE": "ARTIFICIAL_SECTION",
                "NAME": [f"{inv[z]} Outlet ({k})" for z, _, _, _, k, _ in outs],
                "LON": lon,
                "LAT": lat,
                "ZONE": [inv[z] for z, *_ in outs],
                "FIXED_CELL": True,
            }
        )
        nodes = pd.concat([nodes, zo], ignore_index=True)
        log(f"Derived {len(zo)} zone outlets across {len(zid)} zones")
        del ptr, acc, zr

    rows, cols = lonlat_to_rowcol(nodes.LON, nodes.LAT, base["transform"], base["crs"])
    ok = (rows >= 0) & (rows < base["shape"][0]) & (cols >= 0) & (cols < base["shape"][1])
    dropped_outside = nodes.loc[~ok, "NODE_UID"].tolist()
    nodes = nodes[ok].copy()
    nodes["ROW"], nodes["COL"] = rows[ok], cols[ok]
    if "FIXED_CELL" not in nodes:
        nodes["FIXED_CELL"] = False
    nodes["FIXED_CELL"] = nodes.FIXED_CELL.fillna(False).astype(bool)
    res = run_on_grids(
        base["ptr"],
        base["acc"],
        base["ocean"] | base["drain"],
        base["river_mask"],
        nodes.reset_index(drop=True),
        units,
        cfg,
        work,
        boundary_mask=base["basin_mask"],
        dedup=True,
        log=log,
        order_raster=base["order"],
        endo_mask=base.get("endo"),
        endo_basin=base.get("endo_basin", False),
    )
    res["audit"].update(
        {
            "conditioning": base["audit"],
            "offgrid_nodes_excluded": dropped_outside,
            "config": cfg,
            "total_elapsed_sec": round(time.time() - t0, 1),
        }
    )
    return res
