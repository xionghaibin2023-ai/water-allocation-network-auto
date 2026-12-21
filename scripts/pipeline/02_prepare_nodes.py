"""Stage 02: Prepare gauge validation sets (stratified 20% hold-out) and GDW reservoir nodes.

Gauge catalog integration and quality control:
  1. GSIM: reported catchment area (USGS gauges converted from sq mi via *2.589988; missing BoM/USGS
     areas filled from CAMELS-AUS / USGS NWIS), >= 10 years available days (>= 3652.5 days).
  2. GRDC official catalog: area > 0, effective record >= 10 years, deduplicated against GSIM.
  3. ADHI: Catchment > 0, record span >= 10 years, deduplicated against GSIM and GRDC.
  Deduplication: any existing gauge within 0.05 deg having relative area diff < 20% (or missing area).
  Coordinate QC: valid lon/lat, non-(0,0), and not listed in GSIM_suspect_coordinates_stations.csv.

Hold-out stratification:
  Stratify basin gauges at 5,000 km^2 (<5,000 vs >=5,000 km^2), sort by NODE_UID, and randomly draw
  round(20%) per stratum using numpy.random.default_rng([20261029, basin_id]). Basins with
  validate_holdout=False (e.g., Indus) hold out 0 gauges.

Reservoirs:
  GDW v1.0 barriers inside basin boundary; default network threshold CAP_MCM >= 10 million m^3
  (sensitivity thresholds >= 1 and >= 100), AREA_KM2 = CATCH_SKM (> 0).

Usage:
  python scripts/pipeline/02_prepare_nodes.py [basin_slug ...]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import common as C

SEED = 20261029
HOLD_FRAC = 0.20
STRATUM_KM2 = 5000.0
REC10_DAYS = 10 * 365.25
SQMI_KM2 = 2.589988
CAP_DEFAULT = 10.0


def _stations_dir() -> Path:
    return Path(os.environ.get("WAN_STATIONS_DIR", C.get_paths().data_root / "stations"))


def _station_cache() -> Path:
    return C.WORK / "_stations_catalog_qc.pkl"


def dup_flag(ref, ref_area, q, lon, lat, q_area):
    """Flag query gauges within 0.05 deg of a reference gauge with < 20% relative area difference."""
    tree = cKDTree(ref[["longitude", "latitude"]].to_numpy())
    near = tree.query_ball_point(q[[lon, lat]].to_numpy(), r=0.05)
    ra_all = ref[ref_area].to_numpy(dtype=float)
    out = np.zeros(len(q), dtype=bool)
    for i, (js, qa) in enumerate(zip(near, q[q_area].to_numpy(dtype=float))):
        if js:
            ra = ra_all[js]
            out[i] = (not qa > 0) or bool((~(ra > 0) | (np.abs(ra - qa) / qa < 0.2)).any())
    return out


def load_stations() -> pd.DataFrame:
    cache = _station_cache()
    if cache.exists():
        return pd.read_pickle(cache)
    dl = _stations_dir()
    cat = dl / "GSIM" / "GSIM_metadata" / "GSIM_metadata" / "GSIM_catalog"
    g = pd.read_csv(cat / "GSIM_metadata.csv", low_memory=False)
    sus = pd.read_csv(cat / "GSIM_suspect_coordinates_stations.csv")
    g.loc[g["reference.db"] == "usgs", "area"] *= SQMI_KM2
    g["has_area"] = g["area"] > 0
    g["rec10"] = g["number.available.days"] >= REC10_DAYS
    g["suspect_xy"] = g["gsim.no"].isin(sus.iloc[:, 0])
    ref = g["reference.no"].astype(str).str.strip()
    aus = pd.read_excel(
        dl / "CAMELS-AUS" / "CAMELS-AUS_v2_BoM_station_area.xlsx",
        sheet_name="all_561",
        dtype={"station_id": str},
    ).set_index("station_id")["catchment_area_km2"]
    us = pd.concat(
        [
            pd.read_excel(dl / "USGS" / "USGS_drainage_area_Mississippi_Sacramento.xlsx", sheet_name=s)
            for s in ["Mississippi", "Sacramento"]
        ]
        + [pd.read_excel(dl / "USGS" / "USGS_drainage_area_rest_of_US.xlsx", sheet_name="all_other_regions")]
    )
    us = us.assign(sid=us.site_no.astype(str).str.zfill(8)).drop_duplicates("sid").set_index("sid")["drain_area_km2"]
    fill = pd.Series(np.nan, index=g.index)
    m = (g["reference.db"] == "bom") & ~g["has_area"]
    fill[m] = ref[m].map(aus)
    m = (g["reference.db"] == "usgs") & ~g["has_area"]
    fill[m] = ref[m].str.zfill(8).map(us)
    g["has_fill"] = fill > 0
    g["area_rep"] = g["area"].where(g["has_area"], fill)
    gq = g[(g["has_area"] | g["has_fill"]) & g["rec10"]]
    s_gsim = pd.DataFrame(
        {
            "NODE_UID": "GSIM_" + gq["gsim.no"].astype(str),
            "SRC": "GSIM",
            "NAME": gq["river"].astype(str),
            "LON": gq.longitude,
            "LAT": gq.latitude,
            "AREA_KM2": gq.area_rep,
            "AREA_SRC": np.where(gq.has_area, "GSIM_reported", "CAMELS_AUS_USGS_filled"),
            "SUSPECT_XY": gq.suspect_xy,
        }
    )

    grdc_xlsx = Path(os.environ.get("WAN_GRDC_CATALOG_XLSX", dl / "GRDC" / "GRDC_Stations.xlsx"))
    x = pd.read_excel(grdc_xlsx, sheet_name="station_catalogue", keep_default_na=False, na_values=[""])
    for c in ["area", "d_yrs", "d_miss", "m_yrs", "m_miss", "t_yrs"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    eff = np.fmax(x["d_yrs"] * (1 - x["d_miss"] / 100), x["m_yrs"] * (1 - x["m_miss"] / 100))
    x["has_area"] = x["area"] > 0
    x["rec10"] = eff >= 10
    x["dup_gsim"] = dup_flag(gq, "area_rep", x, "long", "lat", "area")
    xq = x[x["has_area"] & x["rec10"] & ~x["dup_gsim"]]
    s_grdc = pd.DataFrame(
        {
            "NODE_UID": "GRDC_" + xq.grdc_no.astype(str),
            "SRC": "GRDC",
            "NAME": xq.river.astype(str),
            "LON": xq["long"],
            "LAT": xq["lat"],
            "AREA_KM2": xq["area"],
            "AREA_SRC": "GRDC_reported",
            "SUSPECT_XY": False,
        }
    )

    a = pd.read_csv(dl / "ADHI" / "ADHI_stations.csv")
    a["has_area"] = a["Catchment"] > 0
    a["rec10"] = (a["Ending_yea"] - a["Starting_y"] + 1) >= 10
    xr = xq.rename(columns={"long": "longitude", "lat": "latitude"})
    a["dup"] = dup_flag(gq, "area_rep", a, "Longitude", "Latitude", "Catchment") | dup_flag(
        xr, "area", a, "Longitude", "Latitude", "Catchment"
    )
    aq = a[a["has_area"] & a["rec10"] & ~a["dup"]]
    s_adhi = pd.DataFrame(
        {
            "NODE_UID": "ADHI_" + aq["ID"].astype(str),
            "SRC": "ADHI",
            "NAME": aq["ID"].astype(str),
            "LON": aq.Longitude,
            "LAT": aq.Latitude,
            "AREA_KM2": aq.Catchment,
            "AREA_SRC": "ADHI_reported",
            "SUSPECT_XY": False,
        }
    )
    s = pd.concat([s_gsim, s_grdc, s_adhi], ignore_index=True)
    s["XY_OK"] = s.LON.between(-180, 180) & s.LAT.between(-90, 90) & ~((s.LON == 0) & (s.LAT == 0)) & ~s.SUSPECT_XY
    assert s.NODE_UID.is_unique
    cache.parent.mkdir(parents=True, exist_ok=True)
    s.to_pickle(cache)
    return s


def holdout(df: pd.DataFrame, basin_id: int) -> pd.Series:
    rng = np.random.default_rng([SEED, int(basin_id)])
    hold = pd.Series(False, index=df.index)
    for big in (False, True):
        sub = df[(df.AREA_KM2 >= STRATUM_KM2) == big].sort_values("NODE_UID")
        k = int(round(HOLD_FRAC * len(sub)))
        if k:
            hold[rng.choice(sub.index.to_numpy(), size=k, replace=False)] = True
    return hold


def main(keys: list[str]) -> None:
    sta = load_stations()
    print(
        f"Global gauge catalog: {len(sta)} gauges ({sta.SRC.value_counts().to_dict()}); "
        f"invalid/suspect coords: {int((~sta.XY_OK).sum())}",
        flush=True,
    )
    sg = gpd.GeoDataFrame(sta, geometry=gpd.points_from_xy(sta.LON, sta.LAT), crs="EPSG:4326")
    bt = C.basin_table(extra=True)
    if keys:
        bt = bt[bt.key.isin(keys)]
    stats = []
    for b in bt.itertuples():
        geom = b.geometry
        s = sg[sg.within(geom)].drop(columns="geometry").copy()
        n_all = len(s)
        s = s[s.XY_OK].copy()
        s["STRATUM"] = np.where(s.AREA_KM2 >= STRATUM_KM2, ">=5000", "<5000")
        s["HOLDOUT"] = holdout(s, b.basin_id) if b.validate else False
        s["NODE_TYPE"] = "NATURAL_SECTION"
        d = C.WORK / b.key
        d.mkdir(parents=True, exist_ok=True)
        s.to_csv(d / "stations.csv", index=False, encoding="utf-8")

        w = C.read_bbox(
            str(C.GDW_SHP),
            geom.bounds,
            columns=["GDW_ID", "DAM_NAME", "RES_NAME", "CAP_MCM", "CATCH_SKM", "INSTREAM", "HYRIV_ID", "LAKE_CTRL", "HYLAK_ID"],
        )
        w = w[w.within(geom)]
        r = pd.DataFrame(
            {
                "NODE_UID": "GDW_" + w.GDW_ID.astype(str),
                "NODE_TYPE": "RESERVOIR",
                "NAME": w.DAM_NAME.fillna(w.RES_NAME).fillna("").astype(str),
                "LON": w.geometry.x,
                "LAT": w.geometry.y,
                "AREA_KM2": pd.to_numeric(w.CATCH_SKM, errors="coerce").where(lambda v: v > 0),
                "CAP_MCM": pd.to_numeric(w.CAP_MCM, errors="coerce").where(lambda v: v > 0),
                "INSTREAM": w.INSTREAM.astype(str),
                "HYRIV_ID": w.HYRIV_ID,
                "LAKE_CTRL": w.LAKE_CTRL.astype(str),
                "HYLAK_ID": w.HYLAK_ID,
            }
        )
        r.to_csv(d / "reservoirs.csv", index=False, encoding="utf-8")

        # HydroLAKES v1.0 reservoir pour points (Lake_type = 2; include Lake_type in columns for pyogrio where filter)
        lk = C.read_bbox(
            C.HYLAKES_SHP,
            geom.bounds,
            where="Lake_type = 2",
            columns=["Hylak_id", "Lake_type", "Lake_name", "Vol_total", "Wshd_area", "Pour_long", "Pour_lat", "Grand_id"],
        )
        lk = pd.DataFrame(lk.drop(columns="geometry"))
        lk = lk[gpd.GeoSeries(gpd.points_from_xy(lk.Pour_long, lk.Pour_lat), crs="EPSG:4326").within(geom).values]
        gdw_lak = set(r.HYLAK_ID[r.HYLAK_ID > 0].astype(int))
        hl = pd.DataFrame(
            {
                "NODE_UID": "HL_" + lk.Hylak_id.astype(str),
                "NODE_TYPE": "RESERVOIR",
                "NAME": lk.Lake_name.fillna("").astype(str),
                "LON": lk.Pour_long,
                "LAT": lk.Pour_lat,
                "AREA_KM2": pd.to_numeric(lk.Wshd_area, errors="coerce").where(lambda v: v > 0),
                "VOL_MCM": pd.to_numeric(lk.Vol_total, errors="coerce"),
                "GRAND_ID": lk.Grand_id,
                "IN_GDW": lk.Hylak_id.astype(int).isin(gdw_lak).values,
            }
        )
        lak2gdw = dict(zip(r.HYLAK_ID[r.HYLAK_ID > 0].astype(int), r.NODE_UID[r.HYLAK_ID > 0]))
        hl["GDW_UID"] = lk.Hylak_id.astype(int).map(lak2gdw).values
        hl.to_csv(d / "hydrolakes.csv", index=False, encoding="utf-8")
        stats.append(
            {
                "basin": b.key,
                "basin_id": b.basin_id,
                "gauges_in_basin": n_all,
                "gauges_qc": len(s),
                "gauges_gsim": int((s.SRC == "GSIM").sum()),
                "gauges_grdc": int((s.SRC == "GRDC").sum()),
                "gauges_adhi": int((s.SRC == "ADHI").sum()),
                "holdout_lt5000": int((s.HOLDOUT & (s.STRATUM == "<5000")).sum()),
                "holdout_ge5000": int((s.HOLDOUT & (s.STRATUM == ">=5000")).sum()),
                "build_gauges": int((~s.HOLDOUT).sum()),
                "gdw_all": len(r),
                "gdw_with_catch": int(r.AREA_KM2.notna().sum()),
                "gdw_cap_ge1": int((r.CAP_MCM >= 1).sum()),
                "gdw_cap_ge10": int((r.CAP_MCM >= CAP_DEFAULT).sum()),
                "gdw_cap_ge100": int((r.CAP_MCM >= 100).sum()),
                "gdw_cap_ge10_offstream": int(((r.CAP_MCM >= CAP_DEFAULT) & (r.INSTREAM != "Instream")).sum()),
                "hydrolakes_reservoirs": len(hl),
                "hydrolakes_in_gdw": int(hl.IN_GDW.sum()),
                "hydrolakes_unmatched_ge10": int((~hl.IN_GDW & (hl.VOL_MCM >= CAP_DEFAULT)).sum()),
            }
        )
        print(stats[-1], flush=True)

    df = pd.DataFrame(stats)
    C.VERIFY.mkdir(parents=True, exist_ok=True)
    p = C.VERIFY / "stage02_node_summary.csv"
    if p.exists() and keys:
        old = pd.read_csv(p)
        df = pd.concat([old[~old["basin"].isin(df["basin"])], df], ignore_index=True)
    df.to_csv(p, index=False, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
