# -*- coding: utf-8 -*-
"""s01 计算单元：HydroBASINS(L) × geoBoundaries CGAZ ADM2，逐流域选层级。

层级选择规则（任务书："取单元平均面积最接近长江口径的 HydroBASINS 层级"）：候选 L = 5–8，取 HydroBASINS L 级面的
平均面积最接近长江口径（三级区套地市 298 单元，实测平均面积）的层级。解释说明：若改用"与 ADM2 叠加后的单元
平均面积"，因各国 ADM2 普遍小于长江单元，12 个流域都会选到最粗的 L5，波河、湄南河只剩 1 个分区（2026-10-29 实测，
见 4_验证/s01_层级候选_叠加口径试算.csv），分区出口失去意义，故按 HydroBASINS 面本身的平均面积选层级（用户 2026-10-30 确认）。
单元 = HydroBASINS L 级面 ∩ ADM2（identity 叠加，ADM2 未覆盖的部分保留为 NOADM2），ZONE = 所在 L 级 HYBAS_ID
（对应长江"三级区"的角色）。面积 < SLIVER_KM2 的碎片并入同一 ZONE 内面积最大的单元。
许可：按 CGAZ 要素的国家（shapeGroup）与实际层级（shapeType）关联 geoBoundaries gbOpen 源许可，ODbL / ShareAlike 标为补充层 C。
  2026-10-30 修正：原先只按 ADM2 许可关联，列支敦士登在 CGAZ ADM2 中实为 ADM1（源许可 ODbL，来自 OSM）而被漏标；
  争议区（shapeType = DISP，CGAZ 按美国国务院定义替换）单独标注。

用法：python s01_计算单元.py [流域key ...]（缺省 = 全部 12 个，按面积升序）
输出：2_工作数据/<流域>/units.gpkg、4_验证/s01_层级候选.csv（逐流域 × 候选层级）
内存：逐流域、逐候选层级处理；ADM2 只按流域 bbox 读取；叠加按 ZONE 分批（每批 200 个面）。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_SRC = _P(__file__).resolve().parents[2] / 'src'
if str(_SRC) not in _sys.path:
    _sys.path.insert(0, str(_SRC))


import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd

import common as C

LEVELS = [5, 6, 7, 8]
SLIVER_KM2 = 5.0   # ≈ 87 个 240 m 像元；更小的碎片多为边界错位
BATCH = 200


def polygonal(g):
    """make_valid 可能返回含线、点的 GeometryCollection，只保留面部分。"""
    from shapely.geometry import MultiPolygon
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    ps = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
    parts = [q for p in ps for q in getattr(p, "geoms", [p])]
    return MultiPolygon(parts) if parts else g


def yangtze_mean_km2() -> float:
    u = gpd.read_file(C.YZ_UNITS_SHP)
    return float(u.area.mean() / 1e6)  # 原文件为 Albers 等积投影（米）


def license_table() -> pd.DataFrame:
    """gbOpen 逐国 × 层级源许可（键：ISO3 + 层级）。"""
    t = pd.read_csv(C.GB_LICENSE_CSV)[["ISO", "级别", "许可", "要求相同方式共享"]].drop_duplicates(["ISO", "级别"])
    return t.rename(columns={"ISO": "ISO3", "级别": "ADM_LEVEL", "许可": "GB_LICENSE", "要求相同方式共享": "SHARE_ALIKE"})


def build_units(hb: gpd.GeoDataFrame, adm: gpd.GeoDataFrame, crs: str) -> gpd.GeoDataFrame:
    hb = hb[["HYBAS_ID", "geometry"]].to_crs(crs)
    adm = adm[["shapeID", "shapeName", "shapeGroup", "shapeType", "geometry"]].to_crs(crs)
    parts = []
    for i in range(0, len(hb), BATCH):
        h = hb.iloc[i:i + BATCH]
        a = adm[adm.intersects(h.union_all().envelope)] if len(adm) else adm
        parts.append(gpd.overlay(h, a, how="identity", keep_geom_type=True))
    u = pd.concat(parts, ignore_index=True)
    u["shapeID"] = u.shapeID.fillna("NOADM2")
    u["shapeName"] = u.shapeName.fillna("")
    u["shapeGroup"] = u.shapeGroup.fillna("")
    u["shapeType"] = u.shapeType.fillna("")
    u["A"] = u.area / 1e6
    # 碎片并入同 ZONE 内面积最大的单元（只改归属键，再按键融合）
    big = u.sort_values("A", ascending=False).drop_duplicates("HYBAS_ID").set_index("HYBAS_ID")
    agg = u.groupby(["HYBAS_ID", "shapeID"]).A.sum()
    small_keys = set(agg[agg < SLIVER_KM2].index)
    m = [(h, s) in small_keys for h, s in zip(u.HYBAS_ID, u.shapeID)]
    m = np.array(m, bool)
    n_sliver = int(m.sum())
    for c in ("shapeID", "shapeName", "shapeGroup", "shapeType"):
        u.loc[m, c] = u.loc[m, "HYBAS_ID"].map(big[c]).values
    u = u.dissolve(["HYBAS_ID", "shapeID"], aggfunc={"shapeName": "first", "shapeGroup": "first", "shapeType": "first"}).reset_index()
    u["AREA_KM2"] = u.area / 1e6
    u.attrs["n_sliver_merged"] = n_sliver
    return u


def main(keys):
    yz = yangtze_mean_km2()
    print(f"长江三级区套地市平均单元面积 {yz:.1f} km²", flush=True)
    lic = license_table()
    bt = C.basin_table("ext")  # R6b：只处理扩展 15 流域（回归流域的单元与节点直接读 R3）
    if keys:
        bt = bt[bt.key.isin(keys)]
    rows = []
    for b in bt.itertuples():
        t0 = time.time()
        geom = b.geometry
        crs = C.laea_for(geom)
        bbox = geom.bounds
        adm = C.read_bbox(str(C.CGAZ_ADM2), bbox)
        adm["geometry"] = adm.geometry.make_valid()  # 单要素级
        adm = adm[adm.geometry.notna() & ~adm.geometry.is_empty]
        hbs = {}
        for L in LEVELS:
            hb = C.read_bbox(C.hybas_path(b.region_hb, L), bbox)
            # MAIN_BAS 在各层级的编码 = basin_id 第 2–3 位换成层级号（已核对波河、密西西比河 L5–L8 面积与 lev06 一致）
            main_l = int(str(b.basin_id)[0] + f"{L:02d}" + str(b.basin_id)[3:])
            hbs[L] = hb[hb.MAIN_BAS == main_l]
        hb_mean = {L: float(h.SUB_AREA.mean()) for L, h in hbs.items()}
        best = min(hb_mean, key=lambda L: abs(hb_mean[L] - yz))
        u = build_units(hbs[best], adm, crs)
        for L, h in hbs.items():
            rows.append({"basin_id": b.basin_id, "流域": b.key, "层级": L, "HB面数": len(h),
                         "HB平均面积km2": round(hb_mean[L], 1), "与长江差km2": round(abs(hb_mean[L] - yz), 1),
                         "选中": L == best, "单元数": len(u) if L == best else None,
                         "叠加后单元平均面积km2": round(float(u.AREA_KM2.mean()), 1) if L == best else None,
                         "碎片并入数": u.attrs["n_sliver_merged"] if L == best else None,
                         "流域面积km2": round(float(h.SUB_AREA.sum()), 1)})
            print(f"{b.key} L{L}: HB {len(h)}，平均 {hb_mean[L]:.0f} km²", flush=True)
        del hbs
        u = u.merge(lic, left_on=["shapeGroup", "shapeType"], right_on=["ISO3", "ADM_LEVEL"], how="left")
        fill = pd.Series(np.select([u.shapeID == "NOADM2", u.shapeType == "DISP"],
                                   ["无 ADM2（仅 HydroBASINS）", "争议区：CGAZ 按美国国务院定义替换（公有领域，美国政府作品 17 U.S.C. §105；按 LSIB 推定）"],
                                   "gbOpen 无此国该层级记录（待确认）"), index=u.index)
        u["GB_LICENSE"] = u.GB_LICENSE.fillna(fill)
        u["SHARE_ALIKE"] = u.SHARE_ALIKE.fillna(False).astype(bool)
        out = gpd.GeoDataFrame({
            "UNIT_CODE": u.HYBAS_ID.astype(str) + "_" + u.shapeID.astype(str),
            "UNIT_NAME": u.shapeName.astype(str),
            "ZONE": u.HYBAS_ID.astype(str), "HB_LEVEL": best, "ADM2_ID": u.shapeID, "ISO3": u.shapeGroup, "ADM_LEVEL": u.shapeType,
            "GB_LICENSE": u.GB_LICENSE, "SHARE_ALIKE": u.SHARE_ALIKE, "AREA_KM2": u.AREA_KM2.round(3),
        }, geometry=u.geometry, crs=crs).to_crs("EPSG:4326")
        assert out.UNIT_CODE.is_unique
        # 主数据层单元（units）：ADM2 源许可要求相同方式共享（ODbL / CC BY-SA）的国家不细分 ADM2，
        # 该国部分在每个 ZONE 内合为一个"仅 HydroBASINS"单元（ADM2_ID = HBONLY_<ISO3>）；
        # 完整 ADM2 细分版（units_full）只用于补充层 C。无 ShareAlike 国家的流域两层相同。
        main = out.copy()
        sa = main.SHARE_ALIKE
        main.loc[sa, "ADM2_ID"] = "HBONLY_" + main.loc[sa, "ISO3"]
        main.loc[sa, "UNIT_NAME"] = ""
        main.loc[sa, "GB_LICENSE"] = "不使用 ADM2（源许可要求相同方式共享），仅 HydroBASINS"
        main.loc[sa, "SHARE_ALIKE"] = False
        main["UNIT_CODE"] = main.ZONE + "_" + main.ADM2_ID
        if sa.any():
            main = main.to_crs(crs)
            main["geometry"] = main.geometry.make_valid()  # 单要素级，投影往返后的自相交
            main = main.dissolve("UNIT_CODE", aggfunc="first").reset_index()
            main["AREA_KM2"] = (main.area / 1e6).round(3)
            main = main.to_crs("EPSG:4326")[out.columns]
        for g_ in (main, out):  # 单要素级 make_valid：投影回 EPSG:4326 后可能自相交，管线按 ZONE dissolve 时会报拓扑错误
            g_["geometry"] = [polygonal(x) for x in g_.geometry.make_valid()]
        p = C.WORK / b.key / "units.gpkg"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()
        main.to_file(p, layer="units", driver="GPKG")
        out.to_file(p, layer="units_full", driver="GPKG")
        for r in rows:
            if r["basin_id"] == b.basin_id and r["选中"]:
                r["主数据层单元数"] = len(main)
                r["ShareAlike单元数(完整版)"] = int(sa.sum())
        print(f"==> {b.key} 选 L{best}：{len(out)} 单元（主数据层 {len(main)}，ShareAlike {int(sa.sum())}），"
              f"{out.ZONE.nunique()} 分区，用时 {time.time()-t0:.0f} s", flush=True)
        del adm, u, out, main
        C.free_mem()
    df = pd.DataFrame(rows)
    p = C.VERIFY / "s01_层级候选.csv"
    if p.exists() and keys:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.basin_id.isin(df.basin_id)], df], ignore_index=True)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"长江口径 {yz:.1f} km²；结果写入 {p}")


if __name__ == "__main__":
    main(sys.argv[1:])
