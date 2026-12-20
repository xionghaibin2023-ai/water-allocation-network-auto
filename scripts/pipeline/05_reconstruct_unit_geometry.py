"""Reconstruct computing-unit geometries from published unit_codes.csv (zero HydroSHEDS redistribution).

Usage:
  python 05_reconstruct_unit_geometry.py \
      --unit-codes <basin>/unit_codes.csv \
      --hydrobasins <path/to/hybas_<region>_lev01-12_v1c.zip or .shp> \
      --geoboundaries <path/to/geoBoundariesCGAZ_ADM2.gpkg> \
      --out <output/units.gpkg> [--overwrite]

Algorithm (identical to 01_build_computing_units.py):
  1. Select HydroBASINS polygons at HB_LEVEL whose HYBAS_ID matches ZONE in unit_codes.csv.
  2. Intersect (identity overlay) with geoBoundaries CGAZ ADM2 within the HydroBASINS bounding box
     in a basin-centered Lambert Azimuthal Equal-Area (LAEA) projection; dissolve sliver fragments
     < 5 km^2 into the largest unit of the same HydroBASINS zone.
  3. Collapse any ShareAlike-flagged countries encoded as HBONLY_<ISO3> to one polygon per zone.
  4. Join reconstructed geometries back onto unit_codes.csv by UNIT_CODE and write EPSG:4326
     GeoPackage atomically via a sibling temp file.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon

SLIVER_KM2 = 5.0
BATCH = 200


def polygonal(geom):
    """Keep only polygonal components after overlay / make_valid."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    ps = [p for p in getattr(geom, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    parts = [q for p in ps for q in getattr(p, "geoms", [p])]
    return MultiPolygon(parts) if parts else None


def build_units(hb_ll: gpd.GeoDataFrame, adm_ll: gpd.GeoDataFrame, crs_laea: str) -> gpd.GeoDataFrame:
    """Overlay HydroBASINS zones with geoBoundaries ADM2 in LAEA and absorb < 5 km^2 slivers."""
    hb = hb_ll[["HYBAS_ID", "geometry"]].to_crs(crs_laea)
    adm_cols = [c for c in ("shapeID", "shapeName", "shapeGroup", "shapeType") if c in adm_ll.columns]
    adm = adm_ll[adm_cols + ["geometry"]].to_crs(crs_laea)
    parts = []
    for i in range(0, len(hb), BATCH):
        h = hb.iloc[i : i + BATCH]
        a = adm[adm.intersects(h.union_all().envelope)] if len(adm) else adm
        parts.append(gpd.overlay(h, a, how="identity", keep_geom_type=True))
    u = pd.concat(parts, ignore_index=True)
    u["shapeID"] = u["shapeID"].fillna("NOADM2").astype(str)
    for col in ("shapeName", "shapeGroup", "shapeType"):
        if col not in u.columns:
            u[col] = ""
        u[col] = u[col].fillna("").astype(str)
    u["A"] = u.geometry.area / 1e6
    big = u.sort_values("A", ascending=False).drop_duplicates("HYBAS_ID").set_index("HYBAS_ID")
    agg = u.groupby(["HYBAS_ID", "shapeID"])["A"].sum()
    small_keys = set(agg[agg < SLIVER_KM2].index)
    m = np.array([(h, s) in small_keys for h, s in zip(u["HYBAS_ID"], u["shapeID"])], bool)
    for c in ("shapeID", "shapeName", "shapeGroup", "shapeType"):
        u.loc[m, c] = u.loc[m, "HYBAS_ID"].map(big[c]).values
    u = u.dissolve(
        ["HYBAS_ID", "shapeID"],
        aggfunc={"shapeName": "first", "shapeGroup": "first", "shapeType": "first"},
    ).reset_index()
    u["AREA_KM2"] = u.geometry.area / 1e6
    return u


def _hydrobasins_layer(hybas_path: str | Path, level: int) -> str:
    p = Path(hybas_path)
    if p.suffix.lower() == ".zip":
        target_suffix = f"_lev{level:02d}_v1c.shp"
        with zipfile.ZipFile(p, "r") as zf:
            matches = [n for n in zf.namelist() if n.lower().endswith(target_suffix)]
        if not matches:
            raise ValueError(f"No *{target_suffix} shapefile found inside {p}")
        return f"/vsizip/{p.as_posix()}/{matches[0]}"
    return str(p)


def reconstruct(unit_codes_csv: Path, hydrobasins_path: Path, cgaz_adm2_gpkg: Path) -> tuple[gpd.GeoDataFrame, dict]:
    table = pd.read_csv(
        unit_codes_csv,
        encoding="utf-8-sig",
        dtype={"UNIT_CODE": str, "ZONE": str, "ADM2_ID": str},
    )
    req_cols = {"HB_LEVEL", "ZONE", "UNIT_CODE", "ADM2_ID", "AREA_KM2"}
    if table.empty or not req_cols.issubset(table.columns):
        raise ValueError(f"Invalid unit_codes.csv schema (require {sorted(req_cols)}): {unit_codes_csv}")
    levels = table["HB_LEVEL"].dropna().astype(int).unique().tolist()
    if len(levels) != 1:
        raise ValueError(f"Expected single HB_LEVEL in {unit_codes_csv}, got {levels}")
    level = levels[0]
    zones = set(table["ZONE"].astype(str))
    hb = gpd.read_file(_hydrobasins_layer(hydrobasins_path, level), engine="pyogrio")
    hb = hb[hb["HYBAS_ID"].astype(str).isin(zones)].copy()
    missing_zones = zones - set(hb["HYBAS_ID"].astype(str))
    if missing_zones:
        raise ValueError(f"Missing {len(missing_zones)} HydroBASINS level-{level} zones in {hydrobasins_path}")

    centroid = hb.union_all().centroid
    crs_laea = f"+proj=laea +lat_0={centroid.y:.4f} +lon_0={centroid.x:.4f} +datum=WGS84 +units=m +no_defs"
    adm = gpd.read_file(cgaz_adm2_gpkg, bbox=tuple(hb.total_bounds), engine="pyogrio")
    if adm.crs is None:
        adm = adm.set_crs("EPSG:4326", allow_override=True)
    elif adm.crs.to_epsg() != 4326:
        adm = adm.to_crs("EPSG:4326")
    adm["geometry"] = adm.geometry.make_valid()
    adm = adm[adm.geometry.notna() & ~adm.geometry.is_empty]

    u = build_units(hb, adm, crs_laea)
    sa_iso = {
        s.split("HBONLY_", 1)[1]
        for s in table["ADM2_ID"].astype(str)
        if s.startswith("HBONLY_")
    }
    if sa_iso:
        m = u["shapeGroup"].isin(sa_iso)
        u.loc[m, "shapeID"] = "HBONLY_" + u.loc[m, "shapeGroup"]
        u["geometry"] = u.geometry.make_valid()
        u = u.dissolve(["HYBAS_ID", "shapeID"], aggfunc={"shapeGroup": "first"}).reset_index()

    u["UNIT_CODE"] = u["HYBAS_ID"].astype(str) + "_" + u["shapeID"].astype(str)
    g = gpd.GeoDataFrame(u[["UNIT_CODE"]], geometry=u.geometry, crs=crs_laea)
    g["AREA_KM2_REBUILT"] = g.geometry.area / 1e6
    g = g.to_crs("EPSG:4326")
    g["geometry"] = [polygonal(x) for x in g.geometry.make_valid()]

    out = gpd.GeoDataFrame(table.merge(g, on="UNIT_CODE", how="left"), geometry="geometry", crs="EPSG:4326")
    missing_units = int(out.geometry.isna().sum())
    extra_units = int(len(set(g["UNIT_CODE"]) - set(table["UNIT_CODE"])))
    rel_err = np.abs(out["AREA_KM2_REBUILT"] - out["AREA_KM2"]) / np.maximum(out["AREA_KM2"], 1e-6)
    stats = {
        "unit_count_table": int(len(table)),
        "unit_count_rebuilt": int(len(g)),
        "missing_units": missing_units,
        "extra_units": extra_units,
        "max_rel_area_diff": float(np.nanmax(rel_err)) if len(rel_err) else 0.0,
    }
    return out, stats


def _validate_out_path(out_path: Path, inputs: list[Path], overwrite: bool) -> Path:
    resolved_out = out_path.resolve()
    if resolved_out.is_dir():
        raise IsADirectoryError(f"--out points to an existing directory, not a .gpkg file: {resolved_out}")
    if resolved_out.suffix.lower() != ".gpkg":
        raise ValueError(f"--out must end with .gpkg, got: {out_path}")
    for inp in inputs:
        if resolved_out == inp.resolve():
            raise ValueError(f"Refusing to write --out over input file: {inp}")
    if resolved_out.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists (pass --overwrite to replace): {resolved_out}")
    return resolved_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct computing-unit polygons from published unit_codes.csv.")
    ap.add_argument("--unit-codes", required=True, type=Path, help="Path to basin unit_codes.csv")
    ap.add_argument("--hydrobasins", required=True, type=Path, help="Path to hybas_<region>_lev01-12_v1c.zip or lev shapefile")
    ap.add_argument("--geoboundaries", required=True, type=Path, help="Path to geoBoundariesCGAZ_ADM2.gpkg")
    ap.add_argument("--out", required=True, type=Path, help="Output GeoPackage path (.gpkg)")
    ap.add_argument("--overwrite", action="store_true", help="Allow atomic replacement of an existing --out file")
    args = ap.parse_args()

    out_path = _validate_out_path(args.out, [args.unit_codes, args.hydrobasins, args.geoboundaries], args.overwrite)
    gdf, stats = reconstruct(args.unit_codes, args.hydrobasins, args.geoboundaries)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_rebuilt_", suffix=".gpkg", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.unlink(missing_ok=True)
        gdf.to_file(tmp_path, layer="units", driver="GPKG")
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(json.dumps(stats, indent=2))
    if stats["missing_units"] != 0 or stats["extra_units"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
