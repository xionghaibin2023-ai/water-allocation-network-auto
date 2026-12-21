"""Stage 01: Build basin computing units by intersecting HydroBASINS(L) with geoBoundaries CGAZ ADM2.

Level-selection rule:
  Among candidate HydroBASINS levels L in {5, 6, 7, 8}, select the level whose mean HydroBASINS
  polygon area is closest to the Yangtze benchmark unit mean area (or WAN_TARGET_UNIT_MEAN_KM2).
  Computing units are formed via identity overlay of HydroBASINS level-L polygons and geoBoundaries
  CGAZ ADM2 (unmatched areas retain ADM2_ID = NOADM2), with ZONE = HYBAS_ID. Sliver polygons
  smaller than SLIVER_KM2 (5.0 km^2) are absorbed into the largest unit within the same ZONE.

License isolation:
  Each ADM feature is joined by (shapeGroup, shapeType) against the geoBoundaries source-license
  table. Countries carrying ShareAlike source licenses (ODbL / CC BY-SA: AUT, BEL, LUX, IND, LIE)
  are collapsed to HBONLY_<ISO3> in the CC BY 4.0 Main Data Layer (`units`) and kept uncollapsed
  strictly in the license-isolated Supplementary Layer C (`units_full`).

Usage:
  python scripts/pipeline/01_build_computing_units.py [basin_slug ...]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon

import common as C

LEVELS = [5, 6, 7, 8]
SLIVER_KM2 = 5.0  # ~87 cells at 240 m; smaller fragments are boundary-misalignment slivers
BATCH = 200
DEFAULT_TARGET_MEAN_KM2 = 6025.8  # Yangtze reference computing-unit mean area (298 units)


def polygonal(g):
    """Keep only polygonal components after make_valid() / overlay."""
    if g is None or g.is_empty:
        return g
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    ps = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    parts = [q for p in ps for q in getattr(p, "geoms", [p])]
    return MultiPolygon(parts) if parts else g


def target_unit_mean_km2() -> float:
    """Resolve target mean polygon area from optional reference shapefile or default benchmark."""
    ref_shp = os.environ.get("WAN_TARGET_UNITS_SHP", "").strip()
    if ref_shp and Path(ref_shp).exists():
        u = gpd.read_file(ref_shp)
        return float(u.area.mean() / 1e6)
    return float(os.environ.get("WAN_TARGET_UNIT_MEAN_KM2", DEFAULT_TARGET_MEAN_KM2))


def license_table() -> pd.DataFrame:
    """Load per-country/per-level geoBoundaries source license table keyed by (ISO3, ADM_LEVEL)."""
    t = pd.read_csv(C.GB_LICENSE_CSV)
    col_map = {}
    for src_c, dst_c in (
        ("ISO3", "ISO3"),
        ("ISO", "ISO3"),
        ("ADM_LEVEL", "ADM_LEVEL"),
        ("LEVEL", "ADM_LEVEL"),
        ("GB_LICENSE", "GB_LICENSE"),
        ("LICENSE", "GB_LICENSE"),
        ("SHARE_ALIKE", "SHARE_ALIKE"),
    ):
        if src_c in t.columns and dst_c not in col_map.values():
            col_map[src_c] = dst_c
    t = t.rename(columns=col_map)
    req = ["ISO3", "ADM_LEVEL", "GB_LICENSE", "SHARE_ALIKE"]
    missing = [c for c in req if c not in t.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {C.GB_LICENSE_CSV}")
    return t[req].drop_duplicates(["ISO3", "ADM_LEVEL"])


def build_units(hb: gpd.GeoDataFrame, adm: gpd.GeoDataFrame, crs: str) -> gpd.GeoDataFrame:
    hb = hb[["HYBAS_ID", "geometry"]].to_crs(crs)
    adm = adm[["shapeID", "shapeName", "shapeGroup", "shapeType", "geometry"]].to_crs(crs)
    parts = []
    for i in range(0, len(hb), BATCH):
        h = hb.iloc[i : i + BATCH]
        a = adm[adm.intersects(h.union_all().envelope)] if len(adm) else adm
        parts.append(gpd.overlay(h, a, how="identity", keep_geom_type=True))
    u = pd.concat(parts, ignore_index=True)
    u["shapeID"] = u.shapeID.fillna("NOADM2")
    u["shapeName"] = u.shapeName.fillna("")
    u["shapeGroup"] = u.shapeGroup.fillna("")
    u["shapeType"] = u.shapeType.fillna("")
    u["A"] = u.area / 1e6

    # Absorb < SLIVER_KM2 fragments into the largest unit sharing the same HYBAS_ID
    big = u.sort_values("A", ascending=False).drop_duplicates("HYBAS_ID").set_index("HYBAS_ID")
    agg = u.groupby(["HYBAS_ID", "shapeID"]).A.sum()
    small_keys = set(agg[agg < SLIVER_KM2].index)
    m = np.array([(h, s) in small_keys for h, s in zip(u.HYBAS_ID, u.shapeID)], bool)
    n_sliver = int(m.sum())
    for c in ("shapeID", "shapeName", "shapeGroup", "shapeType"):
        u.loc[m, c] = u.loc[m, "HYBAS_ID"].map(big[c]).values
    u = u.dissolve(
        ["HYBAS_ID", "shapeID"],
        aggfunc={"shapeName": "first", "shapeGroup": "first", "shapeType": "first"},
    ).reset_index()
    u["AREA_KM2"] = u.area / 1e6
    u.attrs["n_sliver_merged"] = n_sliver
    return u


def main(keys: list[str]) -> None:
    target_mean = target_unit_mean_km2()
    print(f"Reference computing-unit mean area: {target_mean:.1f} km^2", flush=True)
    lic = license_table()
    bt = C.basin_table(extra=True)
    if keys:
        bt = bt[bt.key.isin(keys)]
    rows = []
    for b in bt.itertuples():
        t0 = time.time()
        geom = b.geometry
        crs = C.laea_for(geom)
        bbox = geom.bounds
        adm = C.read_bbox(str(C.CGAZ_ADM2), bbox)
        adm["geometry"] = adm.geometry.make_valid()
        adm = adm[adm.geometry.notna() & ~adm.geometry.is_empty]
        hbs = {}
        for L in LEVELS:
            hb = C.read_bbox(C.hybas_path(b.region_hb, L), bbox)
            main_l = int(str(b.basin_id)[0] + f"{L:02d}" + str(b.basin_id)[3:])
            hbs[L] = hb[hb.MAIN_BAS == main_l]
        hb_mean = {L: float(h.SUB_AREA.mean()) for L, h in hbs.items()}
        best = min(hb_mean, key=lambda L: abs(hb_mean[L] - target_mean))
        u = build_units(hbs[best], adm, crs)
        for L, h in hbs.items():
            rows.append(
                {
                    "basin_id": b.basin_id,
                    "basin": b.key,
                    "hb_level": L,
                    "hb_polygons": len(h),
                    "hb_mean_area_km2": round(hb_mean[L], 1),
                    "diff_from_target_km2": round(abs(hb_mean[L] - target_mean), 1),
                    "selected": L == best,
                    "unit_count": len(u) if L == best else None,
                    "overlay_mean_area_km2": round(float(u.AREA_KM2.mean()), 1) if L == best else None,
                    "slivers_merged": u.attrs["n_sliver_merged"] if L == best else None,
                    "basin_area_km2": round(float(h.SUB_AREA.sum()), 1),
                }
            )
            print(f"{b.key} L{L}: {len(h)} HydroBASINS polygons, mean {hb_mean[L]:.0f} km^2", flush=True)
        del hbs

        u = u.merge(lic, left_on=["shapeGroup", "shapeType"], right_on=["ISO3", "ADM_LEVEL"], how="left")
        fill = pd.Series(
            np.select(
                [u.shapeID == "NOADM2", u.shapeType == "DISP"],
                [
                    "No ADM2 (HydroBASINS only)",
                    "Disputed area: replaced per U.S. Department of State CGAZ definition (Public Domain, U.S. Government work 17 U.S.C. 105)",
                ],
                "No gbOpen license record for this country/level (unverified)",
            ),
            index=u.index,
        )
        u["GB_LICENSE"] = u.GB_LICENSE.fillna(fill)
        u["SHARE_ALIKE"] = u.SHARE_ALIKE.fillna(False).astype(bool)
        out = gpd.GeoDataFrame(
            {
                "UNIT_CODE": u.HYBAS_ID.astype(str) + "_" + u.shapeID.astype(str),
                "UNIT_NAME": u.shapeName.astype(str),
                "ZONE": u.HYBAS_ID.astype(str),
                "HB_LEVEL": best,
                "ADM2_ID": u.shapeID,
                "ISO3": u.shapeGroup,
                "ADM_LEVEL": u.shapeType,
                "GB_LICENSE": u.GB_LICENSE,
                "SHARE_ALIKE": u.SHARE_ALIKE,
                "AREA_KM2": u.AREA_KM2.round(3),
            },
            geometry=u.geometry,
            crs=crs,
        ).to_crs("EPSG:4326")
        assert out.UNIT_CODE.is_unique

        # Main Data Layer units: collapse ShareAlike countries to HBONLY_<ISO3> per HydroBASINS zone
        main_df = out.copy()
        sa = main_df.SHARE_ALIKE
        main_df.loc[sa, "ADM2_ID"] = "HBONLY_" + main_df.loc[sa, "ISO3"]
        main_df.loc[sa, "UNIT_NAME"] = ""
        main_df.loc[sa, "GB_LICENSE"] = "ADM2 omitted (ShareAlike source license); HydroBASINS only"
        main_df.loc[sa, "SHARE_ALIKE"] = False
        main_df["UNIT_CODE"] = main_df.ZONE + "_" + main_df.ADM2_ID
        if sa.any():
            main_df = main_df.to_crs(crs)
            main_df["geometry"] = main_df.geometry.make_valid()
            main_df = main_df.dissolve("UNIT_CODE", aggfunc="first").reset_index()
            main_df["AREA_KM2"] = (main_df.area / 1e6).round(3)
            main_df = main_df.to_crs("EPSG:4326")[out.columns]
        for g_ in (main_df, out):
            g_["geometry"] = [polygonal(x) for x in g_.geometry.make_valid()]

        p = C.WORK / b.key / "units.gpkg"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()
        main_df.to_file(p, layer="units", driver="GPKG")
        out.to_file(p, layer="units_full", driver="GPKG")
        for r in rows:
            if r["basin_id"] == b.basin_id and r["selected"]:
                r["main_layer_units"] = len(main_df)
                r["share_alike_units_full"] = int(sa.sum())
        print(
            f"==> {b.key} selected L{best}: {len(out)} full units "
            f"(main={len(main_df)}, ShareAlike={int(sa.sum())}), "
            f"{out.ZONE.nunique()} zones, {time.time() - t0:.0f} s",
            flush=True,
        )
        del adm, u, out, main_df
        C.free_mem()

    df = pd.DataFrame(rows)
    C.VERIFY.mkdir(parents=True, exist_ok=True)
    p = C.VERIFY / "stage01_hb_level_candidates.csv"
    if p.exists() and keys:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.basin_id.isin(df.basin_id)], df], ignore_index=True)
    df.to_csv(p, index=False, encoding="utf-8")
    print(f"Target mean area {target_mean:.1f} km^2; summary written to {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
