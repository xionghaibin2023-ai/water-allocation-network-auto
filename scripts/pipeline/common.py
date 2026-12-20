"""Parameterized I/O and basin-registry helpers for the multi-basin pipeline.

Paths are resolved dynamically from WAN_DATA_ROOT / WAN_WORK_ROOT / WAN_OUTPUT_ROOT
(via PEP 562 __getattr__ and get_paths()), so environment overrides take effect even
if modified after module import. Basin polygons are loaded from WAN_BASINS_GPKG when
supplied, or dissolved automatically from HydroBASINS v1c level-6 polygons by MAIN_BAS.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rowas_auto.paths import DataPaths, resolve_paths

BASINS_CSV = REPO_ROOT / "configs" / "basins_28.csv"


def get_paths() -> DataPaths:
    return resolve_paths()


def __getattr__(name: str):
    p = get_paths()
    dynamic = {
        "PATHS": p,
        "WORK": p.work_root,
        "VERIFY": p.output_root / "verification",
        "RESULT": p.output_root / "results",
        "GEDTM_TIF": p.gedtm_tif,
        "CGAZ_ADM2": p.cgaz_adm2_gpkg,
        "GB_LICENSE_CSV": p.gb_license_csv,
        "HYLAKES_SHP": p.hydrolakes_vsi,
        "GDW_SHP": p.gdw_shp,
        "BASINS_GPKG": Path(os.environ.get("WAN_BASINS_GPKG", p.data_root / "basins_28_boundaries.gpkg")),
        "GRIT_GPKG": Path(os.environ.get("WAN_GRIT_GPKG", p.data_root / "supplementary" / "grit_segments.gpkg")),
        "OSM_GPKG": Path(os.environ.get("WAN_OSM_GPKG", p.data_root / "supplementary" / "osm_canals.gpkg")),
    }
    if name in dynamic:
        return dynamic[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def hyriv_path(region: str) -> str:
    return get_paths().hydrorivers_vsi(region)


def hybas_path(region: str, level: int) -> str:
    return get_paths().hydrobasins_vsi(region, level)


def _dissolve_basin_geom_from_hybas(region: str, main_bas_id: int):
    p = get_paths()
    zp = p.hydrobasins_dir / f"hybas_{region}_lev01-12_v1c.zip"
    if not zp.exists():
        return None
    layer = p.hydrobasins_vsi(region, 6)
    hb = gpd.read_file(layer, where=f"MAIN_BAS = {int(main_bas_id)}", engine="pyogrio")
    if hb.empty:
        return None
    return hb.geometry.union_all()


def basin_table(extra: bool = True, load_geometry: bool = True) -> pd.DataFrame:
    """Load the 28-basin registry from configs/basins_28.csv.

    If load_geometry=True, attaches basin boundary polygons from WAN_BASINS_GPKG when
    present, or falls back to dissolving HydroBASINS level-6 polygons by MAIN_BAS.
    """
    if not BASINS_CSV.exists():
        raise FileNotFoundError(f"Missing basin registry: {BASINS_CSV}")
    df = pd.read_csv(BASINS_CSV)
    df["basin_id"] = df["main_bas_id"].astype("int64")
    df["key"] = df["slug"]
    df["region_hb"] = df["hybas_region"]
    df["plain"] = df["is_plain_canal"].astype(bool)
    df["min_order"] = df["min_strahler_order"].astype(int)
    df["validate"] = df["validate_holdout"].astype(bool)
    df["core"] = df["group"] == "Core"
    if not extra:
        df = df[df["group"] != "Yangtze"].copy()
    if load_geometry:
        p = get_paths()
        bg = Path(os.environ.get("WAN_BASINS_GPKG", p.data_root / "basins_28_boundaries.gpkg"))
        if bg.exists():
            g = gpd.read_file(bg, engine="pyogrio")
            if g.crs is not None and g.crs.to_epsg() != 4326:
                g = g.to_crs("EPSG:4326")
            if "basin_id" in g.columns:
                df = gpd.GeoDataFrame(df.merge(g[["basin_id", "geometry"]], on="basin_id", how="left"), geometry="geometry", crs="EPSG:4326")
        else:
            geoms = [_dissolve_basin_geom_from_hybas(r, bid) for r, bid in zip(df["region_hb"], df["basin_id"])]
            if any(gm is not None for gm in geoms):
                df = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")
    return df.reset_index(drop=True)


def basin_row(key: str):
    b = basin_table(extra=True)
    m = b[(b["key"] == key) | (b["basin_name"].str.lower() == key.lower())]
    if m.empty:
        raise KeyError(f"Unknown basin key: {key}")
    return m.iloc[0]


def laea_for(geom_ll) -> str:
    c = geom_ll.centroid
    return f"+proj=laea +lat_0={c.y:.4f} +lon_0={c.x:.4f} +datum=WGS84 +units=m +no_defs"


def read_bbox(path: str, bbox, **kw) -> gpd.GeoDataFrame:
    g = gpd.read_file(path, bbox=tuple(bbox), engine="pyogrio", **kw)
    if g.crs is None:
        g = g.set_crs("EPSG:4326", allow_override=True)
    elif g.crs.to_epsg() != 4326:
        g = g.to_crs("EPSG:4326")
    return g


PROC = psutil.Process()


def mem_gb() -> float:
    return PROC.memory_info().rss / 1e9


def free_mem() -> None:
    gc.collect()


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def in_dir(b) -> Path:
    return get_paths().work_root / str(b.key)


out_dir = in_dir
