# -*- coding: utf-8 -*-
"""s04 汇总与打包：读取 s03 逐流域输出，生成 5_结果 下的验证表、结构指标、地貌汇总与分层网络成品。

输入：2_工作数据/<流域>/{运行记录_*.json, 验证_*_留出站点.csv, 验证_*_水库.csv, 建网节点吸附诊断.csv, <底座>_<方案>/}
      4_验证/峰值内存记录.jsonl（run_guard 记录）、common.basin_table()（D1 地貌判读）
输出（5_结果）：
  站点面积验证_留出.csv、水库面积验证.csv、建网节点吸附诊断.csv、网络结构指标.csv、库容门槛敏感性.csv、
  地貌类型汇总.csv、面积误差分层统计.csv、
  网络_主数据层/<流域>/、网络_补充层/<流域>/{A_GRIT,B_OSM,C_ADM2}/ + 差异表.csv、网络_站点节点版_内部/<流域>/
发布约束：站点表不输出坐标、名称与上报面积（GRDC 只发匹配 ID 与误差）；主数据层只含 GDW、自动分区出口与 HydroSHEDS/GEDTM 派生。
"""
from __future__ import annotations

import json
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

import common as C

BIN_ORDER = ["≤5%", "5–10%", "10–20%", ">20%", "未匹配"]
NET_FILES = ["nodes.gpkg", "弃水DAG.csv", "河网分支.csv", "审计.json", "降重决策.csv"]


def peaks():
    rows = [json.loads(l) for l in (C.VERIFY / "峰值内存记录.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out, full = {}, {}
    for r in rows:  # 正式运行（不带 --tag 的敏感性运行）中，同一流域取最后一次成功运行；含补充层底座（--bases 含逗号）的运行优先
        c = r["命令"].split()
        if c[0].startswith("s03_") and r["退出码"] == 0 and "--tag" not in c:
            out[c[1]] = r
            if "--bases" in c and "," in c[c.index("--bases") + 1]:
                full[c[1]] = r
    return {**out, **full}


def bin_share(df, col="ERR_BIN"):
    n = len(df)
    c = df[col].value_counts()
    d = {f"n_{b}": int(c.get(b, 0)) for b in BIN_ORDER}
    m = df[col] != "未匹配"
    d.update({"n": n, "匹配数": int(m.sum()),
              "≤5%占比": (df[col] == "≤5%").sum() / n if n else np.nan,
              "≤10%占比": df[col].isin(["≤5%", "5–10%"]).sum() / n if n else np.nan,
              "≤20%占比": df[col].isin(["≤5%", "5–10%", "10–20%"]).sum() / n if n else np.nan})
    return d


def copy_net(src, dst, extra_units=None, layer="units"):
    dst.mkdir(parents=True, exist_ok=True)
    for f in NET_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    if extra_units is not None:
        # 2026-10-30：单元不再随成品分发几何（HydroBASINS 适用 HydroSHEDS v1 许可，不能以 CC BY 4.0 再授权），
        # 只发编码表；几何由用户自行下载 HydroBASINS 与 CGAZ 后用 3_代码/s07_重建单元几何.py 重建
        u = gpd.read_file(extra_units, layer=layer, ignore_geometry=True)
        u[UNIT_COLS].to_csv(dst / "单元表.csv", index=False, encoding="utf-8-sig")


UNIT_COLS = ["UNIT_CODE", "UNIT_NAME", "ZONE", "HB_LEVEL", "ADM2_ID", "ISO3", "ADM_LEVEL", "GB_LICENSE", "SHARE_ALIKE", "AREA_KM2"]


def edge_agree(a, b):
    """同一节点集两套网络的弃水逐边一致率（以 a 为基准，比较 UP_UID → DOWN_UID）。"""
    da = pd.read_csv(a / "弃水DAG.csv"); db = pd.read_csv(b / "弃水DAG.csv")
    m = da.merge(db[["UP_UID", "DOWN_UID"]], on="UP_UID", how="left", suffixes=("", "_B"))
    return float((m.DOWN_UID == m.DOWN_UID_B).mean()), int(len(m))


# HydroSHEDS v1 许可附件 B 规定的署名声明（原文照录，HydroSHEDS_TechDoc_v1_4.pdf 第 29 页）
HYDROSHEDS_NOTICE = ("This product [R3 core-12 configuration-semantic river networks] incorporates data from the HydroSHEDS version 1 "
                     "database which is © World Wildlife Fund, Inc. (2006-2022) and has been used herein under license. WWF has not "
                     "evaluated the data as altered and incorporated within [R3 core-12 configuration-semantic river networks], and "
                     "therefore gives no warranty regarding its accuracy, completeness, currency or suitability for any particular purpose. "
                     "Portions of the HydroSHEDS v1 database incorporate data which are the intellectual property rights of © USGS "
                     "(2006-2008), NASA (2000-2005), ESRI (1992-1998), CIAT (2004-2006), UNEP-WCMC (1993), WWF (2004), Commonwealth of "
                     "Australia (2007), and Her Royal Majesty and the British Crown and are used under license. The HydroSHEDS v1 database "
                     "and more information are available at https://www.hydrosheds.org.")

# 2026-11-05：第 2 条与署名清单补记 HydroBASINS lev12 ENDO 字段用途（用户 2026-11-05 批准）。
# 2026-11-04：同步 2026-11-03 按 HydroSHEDS 书面授权更新后的文本（原由 R3 4_验证/许可更新前备份_20261103/lic_update.py 手工改写成品），原地重跑不再回退
LICENSE_MAIN = f"""R3 主数据层成品（核心 12 流域配置语义网络）许可说明（2026-11-03 按 HydroSHEDS 书面授权更新；2026-10-30 按许可核对结果修订）

1. 本目录不含 HydroSHEDS（HydroRIVERS / HydroBASINS）的几何。单元只给编码表 单元表.csv（ZONE = HydroBASINS HYBAS_ID，
   ADM2_ID = geoBoundaries CGAZ shapeID）；几何请自行下载 HydroBASINS v1c 与 geoBoundaries CGAZ 后，用代码仓库中的
   s07_重建单元几何.py 重建。
2. 网络（nodes.gpkg、弃水DAG.csv、河网分支.csv、降重决策.csv、审计.json）由 GEDTM（CC BY 4.0）条件化底座派生，
   底座在条件化时烧切了 HydroRIVERS 河线；节点为 GDW v1.0 坝点（CC BY 4.0）与底座派生的分区出口。
   2026-11-03 起：海面取 HydroBASINS lev01 陆地面之外为海（coastline）；内流流域与次级内流末端（HydroRIVERS ENDORHEIC 判定）的
   终端汇取自 HydroLAKES 湖面（CC BY 4.0）或末端点。以上 HydroSHEDS / HydroLAKES 数据只用于条件化，不随本目录分发。
   2026-11-04 起：次级终端汇另按 HydroBASINS v1c lev12 的 ENDO 字段判定（末端点落在 ENDO = 2，即内流区汇单元内的 HydroRIVERS 末端），
   同样只用于条件化，不随本目录分发。
3. 发布许可：本目录按 CC BY 4.0（https://creativecommons.org/licenses/by/4.0/）发布。HydroSHEDS v1 许可
   （HydroSHEDS_TechDoc_v1_4.pdf 附录 A）本身不允许以 CC BY 再授权其许可材料；本目录中的 HydroSHEDS 衍生部分按 CC BY 4.0 发布，
   依据是 WWF / HydroSHEDS 团队（Dr. B. Lehner）2026-11-03 的书面同意（回信原文存档：R3 任务
   1_需求与资料/许可原文/HydroSHEDS授权回信_20261103.md）。该同意不包括再分发 HydroSHEDS 原始栅格或矢量层；
   使用者须自行获取 HydroSHEDS 产品并遵守其许可。按授权条件，逐字附上 HydroSHEDS 附件 B（Exhibit B）署名声明：

{HYDROSHEDS_NOTICE}

The scientific citation for the HydroSHEDS version 1 database is: Lehner, B., Verdin, K., Jarvis, A. (2008): New global hydrography derived from spaceborne elevation data. Eos, Transactions, AGU, 89(10): 93-94.
HydroRIVERS / HydroBASINS: Lehner, B., Grill, G. (2013): Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. Hydrological Processes, 27(15): 2171-2186. doi:10.1002/hyp.9740

4. 其他上游数据署名与逐国 ADM2 源许可见同目录 署名清单.md；许可核对依据见 4_验证/许可核对表.csv（阅读结论，不构成法律意见）。
"""


def attribution(units_gpkg, layer="units"):
    u = gpd.read_file(units_gpkg, layer=layer, ignore_geometry=True)
    lic = u.groupby(["ISO3", "GB_LICENSE"]).size().reset_index(name="单元数")
    lines = ["# 署名清单（上游数据）", "",
             "| 数据 | 用途 | 引用 / DOI | 许可（2026-10-30 核对） |", "|---|---|---|---|",
             "| GEDTM v1.2（240 m） | DEM 条件化底座 | Ho et al. 2025, PeerJ, doi:10.7717/peerj.19673；数据 doi:10.5281/zenodo.18887460 | CC BY 4.0 |",
             "| HydroRIVERS v1.0 | 河流烧切与分级（ORD_STRA、ORD_CLAS、MAIN_RIV）、出口点 | Lehner & Grill 2013, Hydrol. Process., doi:10.1002/hyp.9740 | HydroSHEDS v1 License Agreement；衍生网络经 HydroSHEDS 团队 2026-11-03 书面同意按 CC BY 4.0 发布，须逐字附附件 B 署名声明（见 LICENSE.txt） |",
             "| HydroBASINS v1c | 分区（ZONE）与单元编码；lev01 陆地面用于海面判定（coastline，只用于条件化）；lev12 ENDO 字段用于次级终端汇判定（ENDO = 2 内流区汇，2026-11-04 起，只用于条件化）；几何不随本目录分发 | 同上 | 同上 |",
             "| HydroLAKES v1.0 | 内流终端湖面（只用于条件化） | Messager et al. 2016, Nat. Commun. 7:13603, doi:10.1038/ncomms13603 | CC BY 4.0（R3 许可核对表第 5 行，原文 HydroLAKES_TechDoc_v10.pdf §4.1） |",
             "| GDW v1.0 | 水库节点（CATCH_SKM、CAP_MCM） | Lehner et al. 2024, Sci. Data 11:1069, doi:10.1038/s41597-024-03752-9 | CC BY 4.0 |",
             "| geoBoundaries CGAZ | 单元的行政细分编码（ShareAlike 国家除外） | Runfola et al. 2020, PLOS ONE, doi:10.1371/journal.pone.0231866 | 合成层 CC BY 4.0；逐国源许可见下表 |",
             "", "## 单元编码涉及的逐国 ADM 源许可", "", "| ISO3 | 源许可 | 单元数 |", "|---|---|---|"]
    lines += [f"| {r.ISO3 or '—'} | {r.GB_LICENSE} | {r.单元数} |" for r in lic.itertuples()]
    lines += ["", "逐国结论（4_验证/许可核对表.csv）：Etalab 2.0 原文明示兼容 CC BY；swisstopo（须注明 ©swisstopo）、"
              "DL-DE-BY 2.0（须按 dl-de/by-2-0 格式注记来源并注明改动）、OGL-Canada 2.0（须加其署名声明）、"
              "CC BY 3.0 / 3.0 IGO（改编作品须保留原署名并标注改动）均只有署名义务，按阅读结论视为兼容；"
              "源许可要求相同方式共享的国家（AUT、BEL、LUX、IND、LIE）不在本层细分。",
              "", "swisstopo 署名：©swisstopo。DL-DE 署名：© BKG (Bundesamt für Kartographie und Geodäsie)，dl-de/by-2-0，数据已裁剪与重组。"
              "OGL-Canada 署名：Contains information licensed under the Open Government Licence – Canada。"]
    return "\n".join(lines) + "\n"


def main():
    bt = C.basin_table()
    pk = peaks()
    hold_all, res_all, diag_all, struct_rows, sens_rows, strata_rows = [], [], [], [], [], []
    R = C.RESULT
    for b in bt.itertuples():
        d = C.WORK / b.key
        if not (d / "运行记录_HR.json").exists():
            print(f"跳过 {b.key}：未运行"); continue
        rec = json.loads((d / "运行记录_HR.json").read_text(encoding="utf-8"))
        # ---- 验证表 ----
        if (d / "验证_HR_留出站点.csv").exists():
            h = pd.read_csv(d / "验证_HR_留出站点.csv")
            hold_all.append(h)
        rv = pd.read_csv(d / "验证_HR_水库.csv"); res_all.append(rv)
        dg = pd.read_csv(d / "建网节点吸附诊断.csv"); diag_all.append(dg)
        # ---- 结构指标（main 一行，附 sta 关键项） ----
        m, s = rec["方案"]["main"], rec["方案"].get("sta", {})
        cond = rec["条件化"]
        p = pk.get(b.key, {})
        row = {"流域": b.key, "basin_id": b.basin_id, "流域面积km2": b.sub_area_km2, "HB层级": None,
               "网格行列": "×".join(map(str, cond["网格"])), "有效陆地像元": cond["有效陆地像元"],
               "HydroRIVERS纳入阈值": rec["河流"]["纳入阈值ORD_STRA≥"], "河段数": rec["河流"]["HydroRIVERS段数"],
               "加墙像元": cond["流域边界加墙像元"], "出口豁免像元": cond.get("出口豁免像元"),
               **{f"main_{k}": (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v) for k, v in m.items()},
               **{f"sta_{k}": s.get(k) for k in ("输入节点数", "保留节点数", "解析率", "DAG无环", "DAG出度≤1", "像元守恒",
                                                 "逐单元守恒", "入海终点数", "内陆汇终点数", "门槛全部通过")},
               "出口_最大汇流面积/HydroRIVERS": rec["出口核对"]["面积比"], "出口_距HydroRIVERS出口末端km": rec["出口核对"]["距HydroRIVERS出口末端km"],
               "HR底座总耗时秒": rec["总耗时秒"], "峰值内存GB_整流域进程": p.get("峰值GB"), "进程耗时秒_含补充层": p.get("耗时秒"),
               "磁盘GB_HR": sum(rec["磁盘GB_本底座目录"].values())}
        u = gpd.read_file(d / "units.gpkg", layer="units", columns=["HB_LEVEL"], ignore_geometry=True)
        row["HB层级"] = int(u.HB_LEVEL.iloc[0])
        for bn in ("GRIT", "OSM"):
            f = d / f"运行记录_{bn}.json"
            row[f"磁盘GB_{bn}"] = sum(json.loads(f.read_text(encoding="utf-8"))["磁盘GB_本底座目录"].values()) if f.exists() else None
        struct_rows.append(row)
        for sc in ("cap1", "main", "cap100"):
            if sc in rec["方案"]:
                x = rec["方案"][sc]
                th = {"cap1": 1, "main": 10, "cap100": 100}[sc]
                rs = rv[(rv.CAP_MCM >= th) & (rv.INSTREAM == "Instream")]
                sens_rows.append({"流域": b.key, "库容门槛MCM": th, "建网输入节点数": x["输入节点数"], "保留节点数": x["保留节点数"],
                                  "解析率": x["解析率"], "DAG无环": x["DAG无环"], "像元守恒": x["像元守恒"],
                                  "门槛全部通过": x["门槛全部通过"], "河网分支数": x["河网分支数"],
                                  "水库验证n(Instream)": len(rs), **{f"水库{k}": v for k, v in bin_share(rs).items() if "占比" in k}})
        # ---- 打包：主数据层 ----
        dst = R / "网络_主数据层" / b.key
        copy_net(d / "HR_main", dst, d / "units.gpkg", "units")
        (dst / "LICENSE.txt").write_text(LICENSE_MAIN, encoding="utf-8")
        (dst / "署名清单.md").write_text(attribution(d / "units.gpkg"), encoding="utf-8")
        # ---- 打包：补充层 + 差异表 ----
        diffs = []
        sup = R / "网络_补充层" / b.key
        hm = pd.read_csv(d / "验证_HR_留出站点.csv") if (d / "验证_HR_留出站点.csv").exists() else None
        for bn, sub, lic in (("GRIT", "A_GRIT", "CC BY-NC 4.0（GRIT v1.0，Wortmann et al. 2025, doi:10.5281/zenodo.17435232）；只限非商业使用"),
                             ("OSM", "B_OSM", "ODbL 1.0（© OpenStreetMap contributors）；派生数据库须以 ODbL 共享")):
            if not (d / f"运行记录_{bn}.json").exists():
                continue
            r2 = json.loads((d / f"运行记录_{bn}.json").read_text(encoding="utf-8"))
            copy_net(d / f"{bn}_main", sup / sub, d / "units.gpkg", "units")
            (sup / sub / "LICENSE.txt").write_text(f"补充层 {sub}：主数据层四件套之外叠加 {bn} 线要素烧切后重建的网络。\n许可：{lic}。\n"
                                                    "其余上游数据署名同 ../../../网络_主数据层/<流域>/署名清单.md；HydroSHEDS 衍生部分"
                                                    "（单元编码、HydroRIVERS 烧切）的许可与署名声明同主数据层 LICENSE.txt 第 1–3 条。\n",
                                                    encoding="utf-8")
            agree, n = edge_agree(d / "HR_main", d / f"{bn}_main")
            dd = {"补充层": sub, "弃水逐边一致率(相对主数据层)": agree, "比较边数": n}
            for k in ("解析率", "门槛全部通过", "像元守恒", "河网分支数", "入海终点数"):
                dd[f"主_{k}"], dd[f"补_{k}"] = m[k], r2["方案"]["main"][k]
            dd["主_出口面积比"], dd["补_出口面积比"] = rec["出口核对"]["面积比"], r2["出口核对"]["面积比"]
            if hm is not None and (d / f"验证_{bn}_留出站点.csv").exists():
                hs = pd.read_csv(d / f"验证_{bn}_留出站点.csv")
                for tag, df in (("主", hm), ("补", hs)):
                    bs = bin_share(df)
                    dd[f"{tag}_留出≤10%占比"], dd[f"{tag}_留出≤20%占比"] = bs["≤10%占比"], bs["≤20%占比"]
                    dd[f"{tag}_留出|误差|中位数"] = float(df.REL_ERR.abs().median())
                mm = hm[["NODE_UID", "REL_ERR"]].merge(hs[["NODE_UID", "REL_ERR"]], on="NODE_UID", suffixes=("_主", "_补"))
                dd["留出站|误差|变小数"] = int((mm.REL_ERR_补.abs() < mm.REL_ERR_主.abs() - 1e-9).sum())
                dd["留出站|误差|变大数"] = int((mm.REL_ERR_补.abs() > mm.REL_ERR_主.abs() + 1e-9).sum())
            rs = pd.read_csv(d / f"验证_{bn}_水库.csv")
            dd["主_水库≤10%占比"] = bin_share(rv)["≤10%占比"]; dd["补_水库≤10%占比"] = bin_share(rs)["≤10%占比"]
            diffs.append(dd)
        if (d / "HR_full").exists():
            copy_net(d / "HR_full", sup / "C_ADM2", d / "units.gpkg", "units_full")
            uf = gpd.read_file(d / "units.gpkg", layer="units_full", ignore_geometry=True)
            sa = uf[uf.SHARE_ALIKE].groupby(["ISO3", "GB_LICENSE"]).size()
            (sup / "C_ADM2" / "LICENSE.txt").write_text(
                "补充层 C：主数据层节点 + 完整 geoBoundaries ADM2 细分单元重算的河网分支。\n"
                "含源许可要求相同方式共享的国家：\n" + "\n".join(f"  {i} {l}：{n} 个单元" for (i, l), n in sa.items()) +
                "\n本层沿用对应国家的源许可（相同方式共享）。单元只给编码表 单元表.csv（不含几何）；"
                "HydroSHEDS 衍生部分的许可与署名声明同主数据层 LICENSE.txt 第 1–3 条。\n", encoding="utf-8")
            agree, n = edge_agree(d / "HR_main", d / "HR_full")
            f = rec["方案"]["full"]
            diffs.append({"补充层": "C_ADM2", "弃水逐边一致率(相对主数据层)": agree, "比较边数": n,
                          "主_河网分支数": m["河网分支数"], "补_河网分支数": f["河网分支数"],
                          "主_单元数": m["单元数"], "补_单元数": f["单元数"], "主_像元守恒": m["像元守恒"], "补_像元守恒": f["像元守恒"]})
        if diffs:
            sup.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(diffs).to_csv(sup / "差异表.csv", index=False, encoding="utf-8-sig")
        # ---- 站点节点版（内部）：去掉站点名称、坐标与上报面积 ----
        if (d / "HR_sta").exists():
            dst = R / "网络_站点节点版_内部" / b.key
            copy_net(d / "HR_sta", dst)
            n = gpd.read_file(dst / "nodes.gpkg")
            st = n.NODE_TYPE == "NATURAL_SECTION"
            n.loc[st, ["NAME"]] = ""
            if "AREA_KM2" in n:
                n.loc[st, "AREA_KM2"] = np.nan
            n = n.drop(columns="geometry")
            n.loc[st, ["LON", "LAT"]] = np.nan
            (dst / "nodes.gpkg").unlink()
            n.to_csv(dst / "nodes.csv", index=False, encoding="utf-8-sig")
            (dst / "README.txt").write_text("内部文件，不对外发布：节点含 GSIM/GRDC/ADHI 站点 ID（GRDC 禁止再分发其目录）。\n"
                                            "站点行已去掉名称、坐标与上报面积；网络拓扑见 弃水DAG.csv / 河网分支.csv。\n", encoding="utf-8")
    # ---- 汇总表 ----
    H = pd.concat(hold_all, ignore_index=True)
    H.drop(columns=["AREA_KM2"]).to_csv(R / "站点面积验证_留出.csv", index=False, encoding="utf-8-sig")
    rv = pd.concat(res_all, ignore_index=True)
    for th in (1, 10, 100):
        rv[f"CAP≥{th}"] = rv.CAP_MCM >= th
    rv.to_csv(R / "水库面积验证.csv", index=False, encoding="utf-8-sig")
    pd.concat(diag_all, ignore_index=True).to_csv(R / "建网节点吸附诊断.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(struct_rows).to_csv(R / "网络结构指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sens_rows).to_csv(R / "库容门槛敏感性.csv", index=False, encoding="utf-8-sig")
    # 分层统计：逐流域 × 分层（含"全部"），留出站 主口径与 MAXACC 对照
    for (k, stt), df in list(H.groupby(["流域", "STRATUM"])) + [((k, "全部"), df) for k, df in H.groupby("流域")]:
        r = {"流域": k, "分层": stt, **bin_share(df), "|误差|中位数": float(df.REL_ERR.abs().median()),
             "吸附距离中位数m": float(df.SNAP_DIST_M.median()), "吸附距离P90m": float(df.SNAP_DIST_M.quantile(0.9)),
             "MAXACC_≤10%占比": bin_share(df, "ERR_BIN_MAXACC")["≤10%占比"],
             "MAXACC_吸附距离中位数m": float(df.SNAP_DIST_M_MAXACC.median())}
        strata_rows.append(r)
    for stt, df in list(H.groupby("STRATUM")) + [("全部", H)]:
        strata_rows.append({"流域": "合计(11流域)", "分层": stt, **bin_share(df), "|误差|中位数": float(df.REL_ERR.abs().median()),
                            "吸附距离中位数m": float(df.SNAP_DIST_M.median()), "吸附距离P90m": float(df.SNAP_DIST_M.quantile(0.9)),
                            "MAXACC_≤10%占比": bin_share(df, "ERR_BIN_MAXACC")["≤10%占比"],
                            "MAXACC_吸附距离中位数m": float(df.SNAP_DIST_M_MAXACC.median())})
    pd.DataFrame(strata_rows).to_csv(R / "面积误差分层统计.csv", index=False, encoding="utf-8-sig")
    # ---- 地貌类型汇总 ----
    typ = {}
    for b in bt.itertuples():
        rec_s = str(b.recommended)
        typ[b.key] = {"三角洲": b.delta == "是", "平原运河": b.canal_plain == "是", "山区": "山区" in rec_s,
                      "干旱区": (b.arid_flag == "是") or ("干旱" in rec_s)}
    S = pd.DataFrame(struct_rows).set_index("流域")
    rows = []
    groups = {t: [k for k, v in typ.items() if v[t]] for t in ("三角洲", "平原运河", "山区", "干旱区")}
    groups["三角洲且平原运河"] = [k for k, v in typ.items() if v["三角洲"] and v["平原运河"]]
    groups["其余(非三角洲且非平原运河)"] = [k for k, v in typ.items() if not v["三角洲"] and not v["平原运河"]]
    rv10 = rv[rv["CAP≥10"] & (rv.INSTREAM == "Instream")]
    for g, ks in groups.items():
        h = H[H["流域"].isin(ks)]
        r_ = rv10[rv10["流域"].isin(ks)]
        rr = {"地貌类型": g, "流域": "、".join(ks), "流域数": len(ks),
              "留出站数": len(h), **{f"留出{k}": v for k, v in bin_share(h).items() if "占比" in k},
              "留出|误差|中位数": float(h.REL_ERR.abs().median()) if len(h) else np.nan,
              "留出_<5000_≤10%占比": bin_share(h[h.STRATUM == "<5000"])["≤10%占比"],
              "留出_≥5000_≤10%占比": bin_share(h[h.STRATUM == "≥5000"])["≤10%占比"],
              "水库数(CAP≥10,Instream)": len(r_), **{f"水库{k}": v for k, v in bin_share(r_).items() if "占比" in k},
              "解析率均值": float(S.loc[[k for k in ks if k in S.index], "main_解析率"].mean()),
              "门槛全过流域数": int(S.loc[[k for k in ks if k in S.index], "main_门槛全部通过"].sum())}
        rows.append(rr)
    G = pd.DataFrame(rows)
    # 检验：三角洲且平原运河 vs 其余，留出站 |相对误差|（匹配站），Mann–Whitney U 单侧（前者更大）
    a = H[H["流域"].isin(groups["三角洲且平原运河"]) & H.MATCHED].REL_ERR.abs()
    c = H[H["流域"].isin(groups["其余(非三角洲且非平原运河)"]) & H.MATCHED].REL_ERR.abs()
    u = stats.mannwhitneyu(a, c, alternative="greater")
    G["检验"] = ""
    G.loc[G["地貌类型"] == "三角洲且平原运河", "检验"] = (f"Mann–Whitney U 单侧（|误差| 大于'其余'组）：U={u.statistic:.0f}, "
                                                    f"p={u.pvalue:.3g}, n={len(a)} vs {len(c)}")
    G.to_csv(R / "地貌类型汇总.csv", index=False, encoding="utf-8-sig")
    print(G.to_string())
    C.dump_json({"地貌判读": typ, "检验": {"U": float(u.statistic), "p": float(u.pvalue), "n_a": len(a), "n_c": len(c)}},
                C.VERIFY / "s04_地貌检验.json")


if __name__ == "__main__":
    main()
