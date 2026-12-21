"""Stage 04: Aggregate per-basin validation tables, structural metrics, landscape summaries, and license-isolated packages.

Reads outputs produced by 03_build_and_audit_network.py and writes summary tables plus
license-isolated network bundles (Main Data Layer CC BY 4.0; Supplementary Layers A/B/C;
internal gauge-node evaluation copy with restricted gauge coordinates/names stripped).

Usage:
  python scripts/pipeline/04_summarize_and_package.py
"""
from __future__ import annotations

import json
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

import common as C

BIN_ORDER = ["<=5%", "5-10%", "10-20%", ">20%", "unmatched"]
NET_FILES = ["nodes.gpkg", "spill_dag.csv", "unit_node_shares.csv", "audit.json", "merge_decisions.csv"]
UNIT_COLS = [
    "UNIT_CODE",
    "UNIT_NAME",
    "ZONE",
    "HB_LEVEL",
    "ADM2_ID",
    "ISO3",
    "ADM_LEVEL",
    "GB_LICENSE",
    "SHARE_ALIKE",
    "AREA_KM2",
]

# Verbatim HydroSHEDS v1 Exhibit B statement (HydroSHEDS_TechDoc_v1_4.pdf, Appendix A, p. 29)
HYDROSHEDS_NOTICE = (
    "This product [Global Automated Water-Allocation Networks (27 Non-Chinese Basins, v1.0.1)] "
    "incorporates data from the HydroSHEDS version 1 database which is © World Wildlife Fund, "
    "Inc. (2006-2022) and has been used herein under license. WWF has not evaluated the data as "
    "altered and incorporated within [Global Automated Water-Allocation Networks (27 Non-Chinese "
    "Basins, v1.0.1)], and therefore gives no warranty regarding its accuracy, completeness, "
    "currency or suitability for any particular purpose. Portions of the HydroSHEDS v1 database "
    "incorporate data which are the intellectual property rights of © USGS (2006-2008), NASA "
    "(2000-2005), ESRI (1992-1998), CIAT (2004-2006), UNEP-WCMC (1993), WWF (2004), Commonwealth "
    "of Australia (2007), and Her Royal Majesty and the British Crown and are used under license. "
    "The HydroSHEDS v1 database and more information are available at https://www.hydrosheds.org."
)

LICENSE_MAIN = f"""Main Data Layer License and Attribution Statement

1. Non-Redistribution of Source Geometries:
   This directory distributes derived semantic water-allocation networks only (nodes.gpkg,
   spill_dag.csv, unit_node_shares.csv, merge_decisions.csv, audit.json, and geometry-free
   unit_codes.csv). No original HydroSHEDS (HydroRIVERS / HydroBASINS / HydroLAKES) or
   geoBoundaries polygon geometries are redistributed here. Users may reconstruct unit polygons
   locally from user-downloaded HydroBASINS v1c and geoBoundaries CGAZ ADM2 via
   scripts/pipeline/05_reconstruct_unit_geometry.py.

2. Conditioning Inputs (Not Redistributed):
   Networks are derived from a 240 m GEDTM30 v1.2.0 DEM conditioned with HydroRIVERS v1.0,
   HydroBASINS v1c level-1 coastline and level-12 ENDO=2 sink flags, and HydroLAKES v1.0
   endorheic terminal polygons, with GDW v1.0 in-channel reservoirs (>= 10 million m^3) and
   derived zone outlets as control nodes.

3. Release License (CC BY 4.0 under Written HydroSHEDS Permission):
   Derived network files and unit-code tables in this Main Data Layer are released under CC BY 4.0
   (https://creativecommons.org/licenses/by/4.0/) pursuant to written permission from the WWF /
   HydroSHEDS team (Dr. Bernhard Lehner, 3 November 2026). Verbatim Exhibit B statement:

{HYDROSHEDS_NOTICE}

Required scientific citations:
- Lehner, B., Verdin, K., & Jarvis, A. (2008). New global hydrography derived from spaceborne
  elevation data. Eos, Transactions, American Geophysical Union, 89(10), 93-94.
  https://doi.org/10.1029/2008EO100001
- Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: Baseline data
  and new approaches to study the world's large river systems. Hydrological Processes,
  27(15), 2171-2186. https://doi.org/10.1002/hyp.9740

4. Upstream attribution and per-country ADM2 source licenses are listed in ATTRIBUTION.md.
"""


def peaks() -> dict:
    log_path = C.VERIFY / "peak_memory_log.jsonl"
    if not log_path.exists():
        return {}
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out, full = {}, {}
    for r in rows:
        c = r.get("command", "").split()
        if len(c) >= 2 and c[0].endswith("03_build_and_audit_network.py") and r.get("exit_code") == 0 and "--tag" not in c:
            out[c[1]] = r
            if "--bases" in c and "," in c[c.index("--bases") + 1]:
                full[c[1]] = r
    return {**out, **full}


def bin_share(df, col="ERR_BIN"):
    n = len(df)
    c = df[col].value_counts()
    d = {f"n_{b}": int(c.get(b, 0)) for b in BIN_ORDER}
    m = df[col] != "unmatched"
    d.update(
        {
            "n": n,
            "matched": int(m.sum()),
            "share_le5": (df[col] == "<=5%").sum() / n if n else np.nan,
            "share_le10": df[col].isin(["<=5%", "5-10%"]).sum() / n if n else np.nan,
            "share_le20": df[col].isin(["<=5%", "5-10%", "10-20%"]).sum() / n if n else np.nan,
        }
    )
    return d


def copy_net(src, dst, extra_units=None, layer="units"):
    dst.mkdir(parents=True, exist_ok=True)
    for f in NET_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    if extra_units is not None:
        u = gpd.read_file(extra_units, layer=layer, ignore_geometry=True)
        u[UNIT_COLS].to_csv(dst / "unit_codes.csv", index=False, encoding="utf-8")


def edge_agree(a, b):
    """Compare edge-by-edge UP_UID -> DOWN_UID agreement between two spill_dag.csv tables."""
    da = pd.read_csv(a / "spill_dag.csv", dtype=str)
    db = pd.read_csv(b / "spill_dag.csv", dtype=str)
    m = da.merge(db[["UP_UID", "DOWN_UID"]], on="UP_UID", how="left", suffixes=("", "_B"))
    return float((m.DOWN_UID == m.DOWN_UID_B).mean()), int(len(m))


def attribution(units_gpkg, layer="units"):
    u = gpd.read_file(units_gpkg, layer=layer, ignore_geometry=True)
    lic = u.groupby(["ISO3", "GB_LICENSE"]).size().reset_index(name="unit_count")
    lines = [
        "# Upstream Attribution Summary",
        "",
        "| Dataset | Role | Citation / DOI | License |",
        "|---|---|---|---|",
        "| GEDTM30 v1.2 (240 m) | Base DEM for conditioning | Ho et al. (2025), PeerJ, doi:10.7717/peerj.19673; doi:10.5281/zenodo.18887460 | CC BY 4.0 |",
        "| HydroRIVERS v1.0 | Graded stream burning and basin mouth identification | Lehner & Grill (2013), Hydrol. Process., doi:10.1002/hyp.9740 | HydroSHEDS v1 (derived networks under CC BY 4.0 per 2026-11-03 permission; Exhibit B in LICENSE.txt) |",
        "| HydroBASINS v1c | Zones, unit codes, level-1 coastline, level-12 ENDO=2 sinks (geometries not redistributed) | Lehner & Grill (2013) | Same as above |",
        "| HydroLAKES v1.0 | Endorheic terminal lake sinks (conditioning only) | Messager et al. (2016), Nat. Commun. 7:13603, doi:10.1038/ncomms13603 | CC BY 4.0 |",
        "| GDW v1.0 | Reservoir nodes (CATCH_SKM, CAP_MCM) | Lehner et al. (2024), Sci. Data 11:1069, doi:10.1038/s41597-024-03752-9 | CC BY 4.0 |",
        "| geoBoundaries CGAZ | Administrative unit codes (ShareAlike countries omitted from Main Layer) | Runfola et al. (2020), PLOS ONE, doi:10.1371/journal.pone.0231866 | Composite CC BY 4.0; per-country terms below |",
        "",
        "## Per-Country ADM Source Licenses",
        "",
        "| ISO3 | Source License | Units |",
        "|---|---|---|",
    ]
    lines += [f"| {r.ISO3 or '-'} | {r.GB_LICENSE} | {r.unit_count} |" for r in lic.itertuples()]
    lines += [
        "",
        "Attribution notices: swisstopo (©swisstopo); DL-DE-BY 2.0 (© BKG, dl-de/by-2-0, modified); "
        "OGL-Canada 2.0 (Contains information licensed under the Open Government Licence - Canada). "
        "Countries with ShareAlike ADM2 source licenses (AUT, BEL, LUX, IND, LIE) are omitted from the "
        "Main Data Layer and isolated in Supplementary Layer C.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    bt = C.basin_table(extra=True, load_geometry=False)
    pk = peaks()
    hold_all, res_all, diag_all, struct_rows, sens_rows, strata_rows = [], [], [], [], [], []
    R = C.RESULT
    R.mkdir(parents=True, exist_ok=True)

    for b in bt.itertuples():
        d = C.WORK / b.key
        if not (d / "run_record_HR.json").exists():
            print(f"Skipping {b.key}: run_record_HR.json not found")
            continue
        rec = json.loads((d / "run_record_HR.json").read_text(encoding="utf-8"))
        if (d / "validation_HR_holdout_gauges.csv").exists():
            hold_all.append(pd.read_csv(d / "validation_HR_holdout_gauges.csv"))
        rv = pd.read_csv(d / "validation_HR_reservoirs.csv")
        res_all.append(rv)
        diag_all.append(pd.read_csv(d / "build_node_snapping_diagnostics.csv"))

        m, s = rec["scenarios"]["main"], rec["scenarios"].get("sta", {})
        cond = rec["conditioning"]
        p = pk.get(b.key, {})
        row = {
            "basin": b.key,
            "basin_id": b.basin_id,
            "basin_area_km2": b.area_km2,
            "hb_level": None,
            "grid_shape": "x".join(map(str, cond["grid_shape"])),
            "valid_land_pixels": cond["valid_land_pixels"],
            "min_strahler_order": rec["rivers"]["min_strahler_order"],
            "river_segments": rec["rivers"]["hydrorivers_segments"],
            "boundary_wall_pixels": cond["boundary_wall_pixels"],
            "mouth_exempt_pixels": cond.get("mouth_exempt_pixels"),
            **{f"main_{k}": (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v) for k, v in m.items()},
            **{
                f"sta_{k}": s.get(k)
                for k in (
                    "input_node_count",
                    "retained_node_count",
                    "resolved_rate",
                    "dag_acyclic",
                    "dag_out_deg_le1",
                    "pixel_conserved",
                    "per_unit_conserved",
                    "sea_terminal_count",
                    "sink_terminal_count",
                    "all_gates_passed",
                )
            },
            "outlet_area_ratio": rec["outlet_check"]["area_ratio"],
            "outlet_dist_to_hydrorivers_km": rec["outlet_check"]["dist_to_hydrorivers_mouth_km"],
            "hr_total_elapsed_sec": rec["total_elapsed_sec"],
            "peak_memory_gb": p.get("peak_gb"),
            "process_elapsed_sec": p.get("elapsed_sec"),
            "disk_gb_hr": sum(rec["disk_gb_base_dirs"].values()),
        }
        u = gpd.read_file(d / "units.gpkg", layer="units", columns=["HB_LEVEL"], ignore_geometry=True)
        row["hb_level"] = int(u.HB_LEVEL.iloc[0])
        for bn in ("GRIT", "OSM"):
            f = d / f"run_record_{bn}.json"
            row[f"disk_gb_{bn.lower()}"] = sum(json.loads(f.read_text(encoding="utf-8"))["disk_gb_base_dirs"].values()) if f.exists() else None
        struct_rows.append(row)

        for sc in ("cap1", "main", "cap100"):
            if sc in rec["scenarios"]:
                x = rec["scenarios"][sc]
                th = {"cap1": 1, "main": 10, "cap100": 100}[sc]
                rs = rv[(rv.CAP_MCM >= th) & (rv.INSTREAM == "Instream")]
                sens_rows.append(
                    {
                        "basin": b.key,
                        "capacity_threshold_mcm": th,
                        "input_node_count": x["input_node_count"],
                        "retained_node_count": x["retained_node_count"],
                        "resolved_rate": x["resolved_rate"],
                        "dag_acyclic": x["dag_acyclic"],
                        "pixel_conserved": x["pixel_conserved"],
                        "all_gates_passed": x["all_gates_passed"],
                        "river_branch_count": x["river_branch_count"],
                        "reservoir_eval_n_instream": len(rs),
                        **{f"reservoir_{k}": v for k, v in bin_share(rs).items() if k.startswith("share_")},
                    }
                )

        # Package Main Data Layer
        dst = R / "main_data_layer" / b.key
        copy_net(d / "HR_main", dst, d / "units.gpkg", "units")
        (dst / "LICENSE.txt").write_text(LICENSE_MAIN, encoding="utf-8")
        (dst / "ATTRIBUTION.md").write_text(attribution(d / "units.gpkg"), encoding="utf-8")

        # Package Supplementary Diagnostic Layers + comparison table
        diffs = []
        sup = R / "supplementary_layers" / b.key
        hm = pd.read_csv(d / "validation_HR_holdout_gauges.csv") if (d / "validation_HR_holdout_gauges.csv").exists() else None
        for bn, sub, lic in (
            ("GRIT", "Layer_A_GRIT", "CC BY-NC 4.0 (GRIT v1.0, Wortmann et al., 2025, doi:10.5281/zenodo.17435232); non-commercial use only"),
            ("OSM", "Layer_B_OSM", "ODbL 1.0 (© OpenStreetMap contributors); share-alike obligations apply"),
        ):
            if not (d / f"run_record_{bn}.json").exists():
                continue
            r2 = json.loads((d / f"run_record_{bn}.json").read_text(encoding="utf-8"))
            copy_net(d / f"{bn}_main", sup / sub, d / "units.gpkg", "units")
            (sup / sub / "LICENSE.txt").write_text(
                f"Supplementary diagnostic layer {sub}: network rebuilt with {bn} vectors added during conditioning.\n"
                f"License: {lic}.\n"
                "Must remain isolated from the CC BY 4.0 Main Data Layer. Verbatim HydroSHEDS Exhibit B attribution\n"
                "and upstream citations match the Main Data Layer LICENSE.txt.\n",
                encoding="utf-8",
            )
            agree, n = edge_agree(d / "HR_main", d / f"{bn}_main")
            dd = {"layer": sub, "spill_edge_agreement_vs_main": agree, "edges_compared": n}
            for k in ("resolved_rate", "all_gates_passed", "pixel_conserved", "river_branch_count", "sea_terminal_count"):
                dd[f"main_{k}"], dd[f"supp_{k}"] = m[k], r2["scenarios"]["main"][k]
            dd["main_outlet_area_ratio"] = rec["outlet_check"]["area_ratio"]
            dd["supp_outlet_area_ratio"] = r2["outlet_check"]["area_ratio"]
            if hm is not None and (d / f"validation_{bn}_holdout_gauges.csv").exists():
                hs = pd.read_csv(d / f"validation_{bn}_holdout_gauges.csv")
                for tag, df in (("main", hm), ("supp", hs)):
                    bs = bin_share(df)
                    dd[f"{tag}_holdout_le10"], dd[f"{tag}_holdout_le20"] = bs["share_le10"], bs["share_le20"]
                    dd[f"{tag}_holdout_median_abs_err"] = float(df.REL_ERR.abs().median())
                mm = hm[["NODE_UID", "REL_ERR"]].merge(hs[["NODE_UID", "REL_ERR"]], on="NODE_UID", suffixes=("_main", "_supp"))
                dd["holdout_improved_count"] = int((mm.REL_ERR_supp.abs() < mm.REL_ERR_main.abs() - 1e-9).sum())
                dd["holdout_degraded_count"] = int((mm.REL_ERR_supp.abs() > mm.REL_ERR_main.abs() + 1e-9).sum())
            rs = pd.read_csv(d / f"validation_{bn}_reservoirs.csv")
            dd["main_reservoir_le10"] = bin_share(rv)["share_le10"]
            dd["supp_reservoir_le10"] = bin_share(rs)["share_le10"]
            diffs.append(dd)

        if (d / "HR_full").exists():
            copy_net(d / "HR_full", sup / "Layer_C_ShareAlike_ADM", d / "units.gpkg", "units_full")
            uf = gpd.read_file(d / "units.gpkg", layer="units_full", ignore_geometry=True)
            sa = uf[uf.SHARE_ALIKE].groupby(["ISO3", "GB_LICENSE"]).size()
            (sup / "Layer_C_ShareAlike_ADM" / "LICENSE.txt").write_text(
                "Supplementary diagnostic layer C: Main Data Layer nodes with full geoBoundaries ADM2 subdivisions.\n"
                "Countries carrying ShareAlike source licenses:\n"
                + "\n".join(f"  {i} {l}: {n} units" for (i, l), n in sa.items())
                + "\nMust remain isolated from the CC BY 4.0 Main Data Layer. Geometry-free unit_codes.csv only.\n",
                encoding="utf-8",
            )
            agree, n = edge_agree(d / "HR_main", d / "HR_full")
            f = rec["scenarios"]["full"]
            diffs.append(
                {
                    "layer": "Layer_C_ShareAlike_ADM",
                    "spill_edge_agreement_vs_main": agree,
                    "edges_compared": n,
                    "main_river_branch_count": m["river_branch_count"],
                    "supp_river_branch_count": f["river_branch_count"],
                    "main_unit_count": m["unit_count"],
                    "supp_unit_count": f["unit_count"],
                    "main_pixel_conserved": m["pixel_conserved"],
                    "supp_pixel_conserved": f["pixel_conserved"],
                }
            )
        if diffs:
            sup.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(diffs).to_csv(sup / "layer_comparison.csv", index=False, encoding="utf-8")

        # Internal gauge-node network (strip restricted gauge names, coordinates, and reported areas)
        if (d / "HR_sta").exists():
            dst = R / "internal_gauge_node_networks" / b.key
            copy_net(d / "HR_sta", dst)
            n = gpd.read_file(dst / "nodes.gpkg")
            st = n.NODE_TYPE == "NATURAL_SECTION"
            n.loc[st, ["NAME"]] = ""
            if "AREA_KM2" in n:
                n.loc[st, "AREA_KM2"] = np.nan
            n = n.drop(columns="geometry")
            n.loc[st, ["LON", "LAT"]] = np.nan
            (dst / "nodes.gpkg").unlink()
            n.to_csv(dst / "nodes.csv", index=False, encoding="utf-8")
            (dst / "README.txt").write_text(
                "Internal evaluation archive (not for public redistribution): contains GSIM/GRDC/ADHI gauge IDs.\n"
                "Gauge names, coordinates, and reported areas have been stripped.\n",
                encoding="utf-8",
            )

    if not struct_rows:
        print("No completed basin runs found under", C.WORK)
        return

    H = pd.concat(hold_all, ignore_index=True) if hold_all else pd.DataFrame()
    if len(H):
        H.drop(columns=["AREA_KM2"], errors="ignore").to_csv(R / "holdout_gauge_area_validation.csv", index=False, encoding="utf-8")
    rv_all = pd.concat(res_all, ignore_index=True)
    for th in (1, 10, 100):
        rv_all[f"CAP_GE_{th}"] = rv_all.CAP_MCM >= th
    rv_all.to_csv(R / "reservoir_area_validation.csv", index=False, encoding="utf-8")
    pd.concat(diag_all, ignore_index=True).to_csv(R / "build_node_snapping_diagnostics.csv", index=False, encoding="utf-8")
    pd.DataFrame(struct_rows).to_csv(R / "network_structural_metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(sens_rows).to_csv(R / "reservoir_capacity_sensitivity.csv", index=False, encoding="utf-8")

    if len(H):
        for (k, stt), df in list(H.groupby(["basin", "STRATUM"])) + [((k, "all"), df) for k, df in H.groupby("basin")]:
            strata_rows.append(
                {
                    "basin": k,
                    "stratum": stt,
                    **bin_share(df),
                    "median_abs_err": float(df.REL_ERR.abs().median()),
                    "median_snap_dist_m": float(df.SNAP_DIST_M.median()),
                    "p90_snap_dist_m": float(df.SNAP_DIST_M.quantile(0.9)),
                    "maxacc_share_le10": bin_share(df, "ERR_BIN_MAXACC")["share_le10"],
                    "maxacc_median_snap_dist_m": float(df.SNAP_DIST_M_MAXACC.median()),
                }
            )
        for stt, df in list(H.groupby("STRATUM")) + [("all", H)]:
            strata_rows.append(
                {
                    "basin": "total",
                    "stratum": stt,
                    **bin_share(df),
                    "median_abs_err": float(df.REL_ERR.abs().median()),
                    "median_snap_dist_m": float(df.SNAP_DIST_M.median()),
                    "p90_snap_dist_m": float(df.SNAP_DIST_M.quantile(0.9)),
                    "maxacc_share_le10": bin_share(df, "ERR_BIN_MAXACC")["share_le10"],
                    "maxacc_median_snap_dist_m": float(df.SNAP_DIST_M_MAXACC.median()),
                }
            )
        pd.DataFrame(strata_rows).to_csv(R / "area_error_stratified_summary.csv", index=False, encoding="utf-8")

        typ = {
            b.key: {
                "delta": bool(b.delta_flag),
                "plain_canal": bool(b.is_plain_canal),
                "mountain": bool(b.mountain_flag),
                "arid": bool(b.arid_flag),
            }
            for b in bt.itertuples()
        }
        S = pd.DataFrame(struct_rows).set_index("basin")
        groups = {t: [k for k, v in typ.items() if v[t]] for t in ("delta", "plain_canal", "mountain", "arid")}
        groups["irrigated_delta"] = [k for k, v in typ.items() if v["delta"] and v["plain_canal"]]
        groups["other_basins"] = [k for k, v in typ.items() if not v["delta"] and not v["plain_canal"]]
        rv10 = rv_all[rv_all["CAP_GE_10"] & (rv_all.INSTREAM == "Instream")]
        rows = []
        for g, ks in groups.items():
            h = H[H["basin"].isin(ks)]
            r_ = rv10[rv10["basin"].isin(ks)]
            present = [k for k in ks if k in S.index]
            rows.append(
                {
                    "landscape_group": g,
                    "basins": "; ".join(ks),
                    "basin_count": len(ks),
                    "holdout_gauges": len(h),
                    **{f"holdout_{k}": v for k, v in bin_share(h).items() if k.startswith("share_")},
                    "holdout_median_abs_err": float(h.REL_ERR.abs().median()) if len(h) else np.nan,
                    "holdout_lt5000_le10": bin_share(h[h.STRATUM == "<5000"])["share_le10"],
                    "holdout_ge5000_le10": bin_share(h[h.STRATUM == ">=5000"])["share_le10"],
                    "reservoirs_cap_ge10_instream": len(r_),
                    **{f"reservoir_{k}": v for k, v in bin_share(r_).items() if k.startswith("share_")},
                    "mean_resolved_rate": float(S.loc[present, "main_resolved_rate"].mean()) if present else np.nan,
                    "basins_passing_all_gates": int(S.loc[present, "main_all_gates_passed"].sum()) if present else 0,
                }
            )
        G = pd.DataFrame(rows)
        a = H[H["basin"].isin(groups["irrigated_delta"]) & H.MATCHED].REL_ERR.abs()
        c = H[H["basin"].isin(groups["other_basins"]) & H.MATCHED].REL_ERR.abs()
        u_stat = stats.mannwhitneyu(a, c, alternative="greater") if (len(a) and len(c)) else None
        G["stat_test"] = ""
        if u_stat is not None:
            G.loc[G["landscape_group"] == "irrigated_delta", "stat_test"] = (
                f"One-sided Mann-Whitney U (|err| > other_basins): U={u_stat.statistic:.0f}, "
                f"p={u_stat.pvalue:.3g}, n={len(a)} vs {len(c)}"
            )
        G.to_csv(R / "landscape_type_summary.csv", index=False, encoding="utf-8")
        print(G.to_string())
        C.VERIFY.mkdir(parents=True, exist_ok=True)
        C.dump_json(
            {
                "landscape_flags": typ,
                "mann_whitney_test": (
                    {"U": float(u_stat.statistic), "p": float(u_stat.pvalue), "n_a": len(a), "n_c": len(c)}
                    if u_stat is not None
                    else None
                ),
            },
            C.VERIFY / "stage04_landscape_test.json",
        )


if __name__ == "__main__":
    main()
