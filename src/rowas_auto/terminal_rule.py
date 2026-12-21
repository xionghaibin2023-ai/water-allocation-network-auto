"""Data-driven endorheic terminal identification and morphology classification.

Rules (relying solely on HydroRIVERS / HydroBASINS / HydroLAKES / DEM fields):
  1. Primary basin terminal reach: HydroRIVERS reach intersecting the basin with NEXT_DOWN = 0
     and maximum UPLAND_SKM.
  2. If ENDORHEIC = 1, the basin is endorheic; its terminal sink is the intersecting HydroLAKES
     polygon within 1 cell (240 m) of the reach endpoint, or the endpoint itself if no lake exists.
  3. If ENDORHEIC = 0, no primary endorheic sink is added (exorheic ocean terminal).
  4. Secondary endorheic sinks: other in-basin reaches with NEXT_DOWN = 0, ENDORHEIC = 1, and
     UPLAND_SKM >= secondary_endorheic_min_up_km2 (57.6 km^2 in production) also act as sinks.
  5. HydroBASINS ENDO=2 trigger: in-basin reaches with NEXT_DOWN = 0 and UPLAND_SKM >= threshold
     whose endpoint falls inside a HydroBASINS polygon with ENDO = 2 (endorheic sink polygon,
     e.g., level 12) also act as terminal sinks regardless of HydroRIVERS ENDORHEIC flag.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import Point

CELL_M = 240.0
COAST_KM = 2.0
CLASSES = ["lake", "desert_disappearing", "karst", "other"]


def end_point(geom):
    ln = geom.geoms[-1] if geom.geom_type == "MultiLineString" else geom
    return ln.coords[-1]


def read_lakes(path, bbox):
    g = gpd.read_file(
        path,
        bbox=tuple(bbox),
        engine="pyogrio",
        columns=["Hylak_id", "Lake_name", "Lake_type", "Lake_area"],
    )
    return g.set_crs("EPSG:4326", allow_override=True)


def lakes_at(points_ll, lakes, laea):
    """Return list of HydroLAKES Hylak_id matches within 1 cell (240 m) for each (lon, lat) point."""
    if not len(lakes):
        return [[] for _ in points_ll]
    lk = lakes.to_crs(laea)
    pts = gpd.GeoSeries([Point(p) for p in points_ll], crs="EPSG:4326").to_crs(laea)
    sidx = lk.sindex
    out = []
    for pt in pts:
        cand = sidx.query(pt.buffer(CELL_M), predicate="intersects")
        out.append(lk.iloc[cand].Hylak_id.astype(int).tolist())
    return out


def coastal_flags(points_ll, dem_path, km=COAST_KM):
    """Check whether DEM cells <= 0 m or NoData exist within km of each endpoint, plus point elevation."""
    flags, elevs = [], []
    with rasterio.open(dem_path) as src:
        nod = src.nodata
        for lon, lat in points_ll:
            dlat = km / 111.0
            dlon = km / (111.0 * max(np.cos(np.radians(lat)), 0.05))
            win = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, transform=src.transform).round_offsets().round_lengths()
            a = src.read(1, window=win, boundless=True, fill_value=np.nan).astype("float64")
            if nod is not None:
                a[a == nod] = np.nan
            a[np.abs(a) > 1e6] = np.nan
            flags.append(bool((~np.isfinite(a)).any() or (a[np.isfinite(a)] <= 0).any()))
            r, c = src.index(lon, lat)
            v = src.read(1, window=((r, r + 1), (c, c + 1)), boundless=True, fill_value=np.nan).astype("float64")[0, 0]
            elevs.append(float(v) if np.isfinite(v) and abs(v) < 1e6 and v != nod else np.nan)
    return flags, elevs


def classify(lake_ids, coastal):
    if lake_ids:
        return "lake"
    if coastal:
        return "other"
    return "desert_disappearing"


def basin_terminal(rivers_ll, basin_geom, lakes, laea, dem_path):
    """Identify the primary basin terminal reach and endorheic sink geometries (EPSG:4326)."""
    outs = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & rivers_ll.intersects(basin_geom.buffer(0.05))]
    m = outs.loc[outs.UPLAND_SKM.idxmax()]
    xy = end_point(m.geometry)
    info = {
        "terminal_hyriv_id": int(m.HYRIV_ID),
        "upland_skm": float(m.UPLAND_SKM),
        "endorheic": int(m.ENDORHEIC),
        "endpoint_lonlat": [round(xy[0], 5), round(xy[1], 5)],
    }
    if int(m.ENDORHEIC) != 1:
        info.update({"is_endorheic": False, "terminal_sink": "sea"})
        return info, None
    ids = lakes_at([xy], lakes, laea)[0]
    coast, elev = coastal_flags([xy], dem_path)
    cls = classify(ids, coast[0])
    if ids:
        geoms = list(lakes[lakes.Hylak_id.astype(int).isin(ids)].geometry)
        info["terminal_lake_hylak_id"] = ids
        info["terminal_lake_names"] = lakes[lakes.Hylak_id.astype(int).isin(ids)].Lake_name.fillna("").tolist()
        info["terminal_lake_area_km2"] = float(lakes[lakes.Hylak_id.astype(int).isin(ids)].Lake_area.sum())
    else:
        geoms = [Point(xy)]
    info.update(
        {
            "is_endorheic": True,
            "morphology": cls,
            "endpoint_gedtm_elev_m": elev[0],
            "coastal_or_le0_within_2km": coast[0],
        }
    )
    return info, geoms


def secondary_terminals(rivers_ll, basin_geom, main_id, lakes_path, laea, min_up_km2=57.6):
    """Collect secondary endorheic sink geometries (NEXT_DOWN = 0, ENDORHEIC = 1, UPLAND_SKM >= min_up_km2)."""
    e = rivers_ll[
        (rivers_ll.NEXT_DOWN == 0)
        & (rivers_ll.ENDORHEIC == 1)
        & (rivers_ll.HYRIV_ID != main_id)
        & (rivers_ll.UPLAND_SKM >= min_up_km2)
    ]
    pts = [end_point(g) for g in e.geometry]
    ok = gpd.GeoSeries([Point(p) for p in pts], crs="EPSG:4326").within(basin_geom).values
    pts = [p for p, k in zip(pts, ok) if k]
    if not pts:
        return [], {"count": 0}
    lakes = read_lakes(lakes_path, basin_geom.bounds)
    ids = lakes_at(pts, lakes, laea)
    geoms, n_lake = [], 0
    for p, i in zip(pts, ids):
        if i:
            geoms += list(lakes[lakes.Hylak_id.astype(int).isin(i)].geometry)
            n_lake += 1
        else:
            geoms.append(Point(p))
    return geoms, {"count": len(pts), "lake_count": n_lake, "endpoint_count": len(pts) - n_lake}


def hybas_endo_terminals(rivers_ll, basin_geom, main_id, hybas_shp, lakes_path, laea, min_up_km2=57.6, exclude_ids=()):
    """Collect secondary terminal sinks triggered by HydroBASINS ENDO = 2 sink polygons."""
    e = rivers_ll[(rivers_ll.NEXT_DOWN == 0) & (rivers_ll.HYRIV_ID != main_id) & (rivers_ll.UPLAND_SKM >= min_up_km2)]
    pts = gpd.GeoSeries([Point(end_point(g)) for g in e.geometry], index=e.index, crs="EPSG:4326")
    k = pts.within(basin_geom).values
    e, pts = e[k], pts[k]
    info = {"hydrobasins": hybas_shp.rsplit("/", 1)[-1], "in_basin_candidate_endpoints": int(len(e))}
    if not len(e):
        info.update({"count": 0})
        return [], info, []
    hb = gpd.read_file(
        hybas_shp,
        bbox=tuple(basin_geom.bounds),
        where="ENDO = 2",
        engine="pyogrio",
        columns=["HYBAS_ID", "NEXT_DOWN", "ENDO"],
    ).set_crs("EPSG:4326", allow_override=True)
    info["endo2_units_bbox"] = int(len(hb))
    if not len(hb):
        info.update({"count": 0})
        return [], info, []
    j = gpd.sjoin(
        gpd.GeoDataFrame(
            {"HYRIV_ID": e.HYRIV_ID.values, "ENDORHEIC": e.ENDORHEIC.values, "UPLAND_SKM": e.UPLAND_SKM.values},
            geometry=pts.values,
            crs="EPSG:4326",
        ),
        hb,
        predicate="within",
        how="inner",
    )
    j = j.drop_duplicates("HYRIV_ID")
    info["endpoints_in_endo2_incl_endorheic1"] = int(len(j))
    j = j[~j.HYRIV_ID.isin(set(int(x) for x in exclude_ids))]
    info.update(
        {
            "count": int(len(j)),
            "endorheic0_count": int((j.ENDORHEIC == 0).sum()),
            "upland_total_km2": float(j.UPLAND_SKM.sum()),
            "virtual_connected_units_next_down_gt0": int((j.NEXT_DOWN > 0).sum()),
        }
    )
    if not len(j):
        return [], info, []
    pts_l = [(g.x, g.y) for g in j.geometry]
    lakes = read_lakes(lakes_path, basin_geom.bounds)
    ids = lakes_at(pts_l, lakes, laea)
    geoms, n_lake = [], 0
    for p, i in zip(pts_l, ids):
        if i:
            geoms += list(lakes[lakes.Hylak_id.astype(int).isin(i)].geometry)
            n_lake += 1
        else:
            geoms.append(Point(p))
    info.update({"lake_count": n_lake, "endpoint_count": len(pts_l) - n_lake})
    return geoms, info, j.HYRIV_ID.astype(int).tolist()


def secondary_ids(rivers_ll, basin_geom, main_id, min_up_km2=57.6):
    """Return HYRIV_ID list selected by secondary_terminals for deduplicating ENDO=2 triggers."""
    e = rivers_ll[
        (rivers_ll.NEXT_DOWN == 0)
        & (rivers_ll.ENDORHEIC == 1)
        & (rivers_ll.HYRIV_ID != main_id)
        & (rivers_ll.UPLAND_SKM >= min_up_km2)
    ]
    ok = gpd.GeoSeries([Point(end_point(g)) for g in e.geometry], crs="EPSG:4326").within(basin_geom).values
    return e.HYRIV_ID[ok].astype(int).tolist()
