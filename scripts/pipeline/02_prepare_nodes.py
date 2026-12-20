# -*- coding: utf-8 -*-
"""s02 节点准备：站点质控 + 分层留出验证站 + GDW 水库。

站点源与合并去重沿用 D1（`数据-全球站点与水库节点密度及典型流域筛选/3_代码/s03_basin_density.py` 的 load_points，
即 D1 严格口径"验证站"）：
  1. GSIM：上报面积（USGS 站平方英里 ×2.589988 换算），缺面积的 BoM / USGS 站用 CAMELS-AUS / USGS NWIS 补上报面积；
     有效日数 ≥ 3652.5；
  2. GRDC 官方目录：area > 0，有效年数 max(d_yrs·(1−d_miss/100), m_yrs·(1−m_miss/100)) ≥ 10，与 GSIM 严格口径站去重；
  3. ADHI：Catchment > 0，首末年跨度 ≥ 10，与 GSIM、GRDC 新增站去重。
  去重：0.05° 内任一已计入站满足面积相对差 < 20%（或任一方无面积）即判重（D1 dup_flag 原样复制）。
本任务追加的质控："坐标有效"= 经纬度在合法范围、非 (0,0)，且 GSIM 站不在 GSIM_suspect_coordinates_stations 名单中。
Caravan、HYSETS、CAMELS 各国、LamaH 在 D1 中只用于补面积或单位核验，不单独计站（与 D1 站数口径一致）。

留出：每个流域按上报面积 < 5,000 / ≥ 5,000 km² 分两层，每层随机抽 round(20%) 作验证站（不作建网节点）；
随机数发生器 numpy.random.default_rng([SEED, basin_id])，SEED = 20261029；层内先按 NODE_UID 排序再抽样。
印度河只演示拓扑：不留出，全部站点作建网节点。

水库：GDW v1.0 落在流域面内的全部坝点；CAP_MCM ≥ 10 作默认建网节点（敏感性 ≥ 1、≥ 100）；AREA_KM2 = CATCH_SKM（>0）。

用法：python s02_节点准备.py [流域key ...]
输出（只在 2_工作数据，含 GRDC 等站点元数据，不进入 5_结果）：
  2_工作数据/_站点总表_D1口径.pkl（全球，首次运行生成）
  2_工作数据/<流域>/stations.csv（流域内质控后站点 + HOLDOUT 标记）、reservoirs.csv（流域内全部 GDW）
  4_验证/s02_节点统计.csv
"""
from __future__ import annotations

import sys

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
STA_CACHE = C.WORK / "_站点总表_D1口径.pkl"


def dup_flag(ref, ref_area, q, lon, lat, q_area):
    """D1 s03.dup_flag 原样复制。"""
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
    if STA_CACHE.exists():
        return pd.read_pickle(STA_CACHE)
    DL = C.D1DL
    cat = DL / "GSIM/GSIM_metadata/GSIM_metadata/GSIM_catalog"
    g = pd.read_csv(cat / "GSIM_metadata.csv", low_memory=False)
    sus = pd.read_csv(cat / "GSIM_suspect_coordinates_stations.csv")
    g.loc[g["reference.db"] == "usgs", "area"] *= SQMI_KM2
    g["has_area"] = g["area"] > 0
    g["rec10"] = g["number.available.days"] >= REC10_DAYS
    g["suspect_xy"] = g["gsim.no"].isin(sus.iloc[:, 0])
    ref = g["reference.no"].astype(str).str.strip()
    aus = pd.read_excel(DL / "CAMELS-AUS/CAMELS-AUS_v2_BoM_station_area.xlsx", sheet_name="all_561",
                        dtype={"station_id": str}).set_index("station_id")["catchment_area_km2"]
    us = pd.concat([pd.read_excel(DL / "USGS/USGS_drainage_area_Mississippi_Sacramento.xlsx", sheet_name=s)
                    for s in ["Mississippi", "Sacramento"]]
                   + [pd.read_excel(DL / "USGS/USGS_drainage_area_rest_of_US.xlsx", sheet_name="all_other_regions")])
    us = us.assign(sid=us.site_no.astype(str).str.zfill(8)).drop_duplicates("sid").set_index("sid")["drain_area_km2"]
    fill = pd.Series(np.nan, index=g.index)
    m = (g["reference.db"] == "bom") & ~g["has_area"]
    fill[m] = ref[m].map(aus)
    m = (g["reference.db"] == "usgs") & ~g["has_area"]
    fill[m] = ref[m].str.zfill(8).map(us)
    g["has_fill"] = fill > 0
    g["area_rep"] = g["area"].where(g["has_area"], fill)
    gq = g[(g["has_area"] | g["has_fill"]) & g["rec10"]]  # D1 严格口径（含可疑坐标站，用于去重，与 D1 一致）
    s_gsim = pd.DataFrame({"NODE_UID": "GSIM_" + gq["gsim.no"].astype(str), "SRC": "GSIM",
                           "NAME": gq["river"].astype(str), "LON": gq.longitude, "LAT": gq.latitude,
                           "AREA_KM2": gq.area_rep, "AREA_SRC": np.where(gq.has_area, "GSIM上报", "CAMELS-AUS/USGS补"),
                           "SUSPECT_XY": gq.suspect_xy})

    x = pd.read_excel(DL / "GRDC/GRDC_Stations_official_2026-10-26.xlsx", sheet_name="station_catalogue",
                      keep_default_na=False, na_values=[""])
    for c in ["area", "d_yrs", "d_miss", "m_yrs", "m_miss", "t_yrs"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    eff = np.fmax(x["d_yrs"] * (1 - x["d_miss"] / 100), x["m_yrs"] * (1 - x["m_miss"] / 100))
    x["has_area"] = x["area"] > 0
    x["rec10"] = eff >= 10
    x["dup_gsim"] = dup_flag(gq, "area_rep", x, "long", "lat", "area")
    xq = x[x["has_area"] & x["rec10"] & ~x["dup_gsim"]]
    s_grdc = pd.DataFrame({"NODE_UID": "GRDC_" + xq.grdc_no.astype(str), "SRC": "GRDC", "NAME": xq.river.astype(str),
                           "LON": xq["long"], "LAT": xq["lat"], "AREA_KM2": xq["area"], "AREA_SRC": "GRDC上报",
                           "SUSPECT_XY": False})

    a = pd.read_csv(DL / "ADHI/ADHI_stations.csv")
    a["has_area"] = a["Catchment"] > 0
    a["rec10"] = (a["Ending_yea"] - a["Starting_y"] + 1) >= 10
    xr = xq.rename(columns={"long": "longitude", "lat": "latitude"})
    a["dup"] = (dup_flag(gq, "area_rep", a, "Longitude", "Latitude", "Catchment")
                | dup_flag(xr, "area", a, "Longitude", "Latitude", "Catchment"))
    aq = a[a["has_area"] & a["rec10"] & ~a["dup"]]
    s_adhi = pd.DataFrame({"NODE_UID": "ADHI_" + aq["ID"].astype(str), "SRC": "ADHI", "NAME": aq["ID"].astype(str),
                           "LON": aq.Longitude, "LAT": aq.Latitude, "AREA_KM2": aq.Catchment, "AREA_SRC": "ADHI上报",
                           "SUSPECT_XY": False})
    s = pd.concat([s_gsim, s_grdc, s_adhi], ignore_index=True)
    s["XY_OK"] = s.LON.between(-180, 180) & s.LAT.between(-90, 90) & ~((s.LON == 0) & (s.LAT == 0)) & ~s.SUSPECT_XY
    assert s.NODE_UID.is_unique
    STA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    s.to_pickle(STA_CACHE)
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


def main(keys):
    sta = load_stations()
    print(f"站点总表（D1 严格口径）{len(sta)}：{sta.SRC.value_counts().to_dict()}；坐标无效/可疑 {int((~sta.XY_OK).sum())}", flush=True)
    sg = gpd.GeoDataFrame(sta, geometry=gpd.points_from_xy(sta.LON, sta.LAT), crs="EPSG:4326")
    bt = C.basin_table(extra="长江" in keys)
    if keys:
        bt = bt[bt.key.isin(keys)]
    stats = []
    for b in bt.itertuples():
        geom = b.geometry
        s = sg[sg.within(geom)].drop(columns="geometry").copy()
        n_all = len(s)
        s = s[s.XY_OK].copy()
        s["STRATUM"] = np.where(s.AREA_KM2 >= STRATUM_KM2, "≥5000", "<5000")
        s["HOLDOUT"] = holdout(s, b.basin_id) if b.validate else False
        s["NODE_TYPE"] = "NATURAL_SECTION"
        d = C.WORK / b.key
        d.mkdir(parents=True, exist_ok=True)
        s.to_csv(d / "stations.csv", index=False, encoding="utf-8-sig")

        w = C.read_bbox(str(C.GDW_SHP), geom.bounds,
                        columns=["GDW_ID", "DAM_NAME", "RES_NAME", "CAP_MCM", "CATCH_SKM", "INSTREAM", "HYRIV_ID", "LAKE_CTRL", "HYLAK_ID"])
        w = w[w.within(geom)]
        r = pd.DataFrame({"NODE_UID": "GDW_" + w.GDW_ID.astype(str), "NODE_TYPE": "RESERVOIR",
                          "NAME": w.DAM_NAME.fillna(w.RES_NAME).fillna("").astype(str),
                          "LON": w.geometry.x, "LAT": w.geometry.y,
                          "AREA_KM2": pd.to_numeric(w.CATCH_SKM, errors="coerce").where(lambda v: v > 0),
                          "CAP_MCM": pd.to_numeric(w.CAP_MCM, errors="coerce").where(lambda v: v > 0),
                          "INSTREAM": w.INSTREAM.astype(str), "HYRIV_ID": w.HYRIV_ID, "LAKE_CTRL": w.LAKE_CTRL.astype(str),
                          "HYLAK_ID": w.HYLAK_ID})
        r.to_csv(d / "reservoirs.csv", index=False, encoding="utf-8-sig")
        # HydroLAKES v1.0 水库（Lake_type = 2；where 用到的字段必须在 columns 中，否则 pyogrio 静默返回 0 行）出口点（Pour_long/Pour_lat，建在 HydroSHEDS 河网上；挂接方法见 D2 节点挂接检验.md）
        lk = C.read_bbox(C.HYLAKES_SHP, geom.bounds, where="Lake_type = 2",
                         columns=["Hylak_id", "Lake_type", "Lake_name", "Vol_total", "Wshd_area", "Pour_long", "Pour_lat", "Grand_id"])
        lk = pd.DataFrame(lk.drop(columns="geometry"))
        lk = lk[gpd.GeoSeries(gpd.points_from_xy(lk.Pour_long, lk.Pour_lat), crs="EPSG:4326").within(geom).values]
        gdw_lak = set(r.HYLAK_ID[r.HYLAK_ID > 0].astype(int))
        hl = pd.DataFrame({"NODE_UID": "HL_" + lk.Hylak_id.astype(str), "NODE_TYPE": "RESERVOIR",
                           "NAME": lk.Lake_name.fillna("").astype(str), "LON": lk.Pour_long, "LAT": lk.Pour_lat,
                           "AREA_KM2": pd.to_numeric(lk.Wshd_area, errors="coerce").where(lambda v: v > 0),
                           "VOL_MCM": pd.to_numeric(lk.Vol_total, errors="coerce"), "GRAND_ID": lk.Grand_id,
                           "IN_GDW": lk.Hylak_id.astype(int).isin(gdw_lak).values})
        lak2gdw = dict(zip(r.HYLAK_ID[r.HYLAK_ID > 0].astype(int), r.NODE_UID[r.HYLAK_ID > 0]))
        hl["GDW_UID"] = lk.Hylak_id.astype(int).map(lak2gdw).values  # 一个湖可对应多座坝时取其一（字典后写覆盖）
        hl.to_csv(d / "hydrolakes.csv", index=False, encoding="utf-8-sig")
        stats.append({"流域": b.key, "basin_id": b.basin_id, "站点_流域内D1口径": n_all, "站点_质控后": len(s),
                      "站点_GSIM": int((s.SRC == "GSIM").sum()), "站点_GRDC": int((s.SRC == "GRDC").sum()),
                      "站点_ADHI": int((s.SRC == "ADHI").sum()),
                      "留出_<5000": int((s.HOLDOUT & (s.STRATUM == "<5000")).sum()),
                      "留出_≥5000": int((s.HOLDOUT & (s.STRATUM == "≥5000")).sum()),
                      "建网站点": int((~s.HOLDOUT).sum()), "D1推荐表验证站数": b.n_st_val,
                      "GDW_全部": len(r), "GDW_有CATCH": int(r.AREA_KM2.notna().sum()),
                      "GDW_CAP≥1": int((r.CAP_MCM >= 1).sum()), "GDW_CAP≥10": int((r.CAP_MCM >= CAP_DEFAULT).sum()),
                      "GDW_CAP≥100": int((r.CAP_MCM >= 100).sum()),
                      "GDW_CAP≥10_Offstream": int(((r.CAP_MCM >= CAP_DEFAULT) & (r.INSTREAM != "Instream")).sum()),
                      "HydroLAKES水库": len(hl), "HydroLAKES已关联GDW": int(hl.IN_GDW.sum()),
                      "HydroLAKES新增(Vol≥10,未关联)": int((~hl.IN_GDW & (hl.VOL_MCM >= CAP_DEFAULT)).sum())})
        print(stats[-1], flush=True)
    df = pd.DataFrame(stats)
    p = C.VERIFY / "s02_节点统计.csv"
    if p.exists() and keys:
        old = pd.read_csv(p)
        df = pd.concat([old[~old["流域"].isin(df["流域"])], df], ignore_index=True)
    df.to_csv(p, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main(sys.argv[1:])
