"""Audit derived basin networks for DAG acyclicity, out-degree <= 1, four-way pixel conservation
(1:1 unit coverage, allowed KIND set, CELLS/total_cells == SHARE, sum == 1), 6/6 individual gates
(G1-G6), zero ShareAlike leakage, and verbatim HydroSHEDS Exhibit B attribution.

Usage:
  python scripts/evaluation/eval_conservation_audit.py --basins-dir <path/to/basins_27> [--min-basins 27]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ALLOWED_KINDS = {"NODE", "SEA", "ENDO", "SINK"}
ALLOWED_TERMINALS = {"__SEA__", "__ENDO__", "__SINK__"}
REQUIRED_GATES = ("G1", "G2", "G3", "G4", "G5", "G6")
EXHIBIT_B_CLAUSES = (
    "incorporates data from the HydroSHEDS version 1 database which is © World Wildlife Fund, Inc. (2006-2022) and has been used herein under license.",
    "therefore gives no warranty regarding its accuracy, completeness, currency or suitability for any particular purpose.",
    "USGS (2006-2008), NASA (2000-2005), ESRI (1992-1998), CIAT (2004-2006), UNEP-WCMC (1993), WWF (2004), Commonwealth of Australia (2007), and Her Royal Majesty and the British Crown",
    "https://www.hydrosheds.org.",
)


def audit_basin(basin_dir: Path, share_tol: float = 1e-10) -> dict:
    dag_csv = basin_dir / "spill_dag.csv"
    shares_csv = basin_dir / "unit_node_shares.csv"
    codes_csv = basin_dir / "unit_codes.csv"
    audit_json = basin_dir / "audit.json"
    nodes_gpkg = basin_dir / "nodes.gpkg"
    lic_txt = basin_dir / "LICENSE.txt"

    for req in (dag_csv, shares_csv, codes_csv, audit_json, nodes_gpkg, lic_txt):
        if not req.exists():
            raise FileNotFoundError(f"Missing required file {req}")

    # 1. Spill DAG checks (dtype=str, unique UP_UID, zero dangling/invalid targets, acyclic, out-deg <= 1)
    dag = pd.read_csv(dag_csv, encoding="utf-8-sig", dtype=str)
    up_uids = dag["UP_UID"].fillna("").astype(str)
    down_uids = dag["DOWN_UID"].fillna("").astype(str)
    unique_up = bool(up_uids.is_unique)
    node_set = set(up_uids)
    dangling = [v for v in down_uids if v and (v not in ALLOWED_TERMINALS) and (v not in node_set)]
    G = nx.DiGraph()
    G.add_nodes_from(up_uids)
    for u, v in zip(up_uids, down_uids):
        if v and v not in ALLOWED_TERMINALS:
            G.add_edge(u, v)
    is_dag = nx.is_directed_acyclic_graph(G)
    max_out_deg = max((d for _, d in G.out_degree()), default=0)

    # 2. Unit-codes & ShareAlike license boundary check (mandatory SHARE_ALIKE column)
    uc = pd.read_csv(codes_csv, encoding="utf-8-sig", dtype=str)
    if "SHARE_ALIKE" not in uc.columns or "UNIT_CODE" not in uc.columns:
        raise ValueError(f"Missing mandatory columns (UNIT_CODE / SHARE_ALIKE) in {codes_csv}")
    sa_rows = int((uc["SHARE_ALIKE"].str.strip().str.lower() == "true").sum())

    # 3. Four-way pixel conservation check (extra_units=0, ALLOWED_KINDS, CELLS/sum == SHARE, exact pixel total)
    sh = pd.read_csv(shares_csv, encoding="utf-8-sig", dtype={"UNIT_CODE": str, "KIND": str})
    for col in ("UNIT_ID", "UNIT_CODE", "KIND", "CELLS", "SHARE"):
        if col not in sh.columns:
            raise ValueError(f"Missing mandatory column {col!r} in {shares_csv}")
    uc_codes = set(uc["UNIT_CODE"].astype(str))
    sh_codes = set(sh["UNIT_CODE"].astype(str))
    missing_units_in_shares = len(uc_codes - sh_codes)
    extra_units_in_shares = len(sh_codes - uc_codes)
    kinds = set(sh["KIND"].astype(str).unique().tolist())
    invalid_kinds = sorted(kinds - ALLOWED_KINDS)
    cells_num = pd.to_numeric(sh["CELLS"], errors="coerce")
    share_num = pd.to_numeric(sh["SHARE"], errors="coerce")
    non_numeric_rows = int((cells_num.isna() | share_num.isna()).sum())
    non_positive_cells = int((cells_num.fillna(-1) <= 0).sum())

    if len(sh) and non_numeric_rows == 0 and non_positive_cells == 0:
        unit_cells = cells_num.groupby(sh["UNIT_ID"]).transform("sum")
        max_cell_share_mismatch = float(np.max(np.abs((cells_num / unit_cells) - share_num)))
        unit_sums = share_num.groupby(sh["UNIT_ID"]).sum()
        max_share_dev = float(np.max(np.abs(unit_sums - 1.0))) if len(unit_sums) else 1.0
        total_cells = int(cells_num.sum())
    else:
        max_cell_share_mismatch = 1.0
        max_share_dev = 1.0
        total_cells = int(cells_num.fillna(0).sum())

    # 4. Full HydroSHEDS Exhibit B verbatim clause check
    lic_flat = " ".join(lic_txt.read_text(encoding="utf-8").split())
    has_exhibit_b = all(clause in lic_flat for clause in EXHIBIT_B_CLAUSES)

    # 5. Topological gates (explicit 6/6 G1-G6) & exact pixel-total identity against audit.json
    aud = json.loads(audit_json.read_text(encoding="utf-8"))
    cons = aud.get("conservation") or {}
    aud_valid_pixels = cons.get("total_valid_pixels")
    aud_unresolved = cons.get("unresolved_pixels")
    pixel_total_matches_audit = (
        (aud_valid_pixels is not None)
        and (aud_unresolved is not None)
        and (total_cells == int(aud_valid_pixels))
        and (int(aud_unresolved) == 0)
    )

    gates = aud.get("gates") or {}
    gates_passed = bool(gates.get("all_passed", False))
    per_gate = gates.get("per_gate") or {}
    missing_or_failed_gates = [
        g for g in REQUIRED_GATES if not (isinstance(per_gate, dict) and per_gate.get(g) is True)
    ]
    indiv_gates_ok = len(missing_or_failed_gates) == 0

    ok = bool(
        unique_up
        and len(dangling) == 0
        and is_dag
        and max_out_deg <= 1
        and sa_rows == 0
        and extra_units_in_shares == 0
        and pixel_total_matches_audit
        and len(invalid_kinds) == 0
        and non_numeric_rows == 0
        and non_positive_cells == 0
        and max_cell_share_mismatch < share_tol
        and max_share_dev < share_tol
        and has_exhibit_b
        and gates_passed
        and indiv_gates_ok
    )

    return {
        "basin": basin_dir.name,
        "nodes_in_dag": int(len(dag)),
        "unique_up_uid": unique_up,
        "dangling_targets": len(dangling),
        "is_dag": bool(is_dag),
        "max_out_degree": int(max_out_deg),
        "units": int(len(uc)),
        "water_masked_zero_land_units": missing_units_in_shares,
        "extra_units_in_shares": extra_units_in_shares,
        "valid_pixels": total_cells,
        "pixel_total_matches_audit": pixel_total_matches_audit,
        "max_share_dev": max_share_dev,
        "max_cell_share_mismatch": max_cell_share_mismatch,
        "kinds": sorted(kinds),
        "invalid_kinds": invalid_kinds,
        "share_alike_rows": sa_rows,
        "has_exhibit_b": has_exhibit_b,
        "missing_or_failed_gates": missing_or_failed_gates,
        "gates_passed": bool(gates_passed and indiv_gates_ok),
        "ok": ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit published basin networks for conservation, DAG, and license compliance.")
    ap.add_argument("--basins-dir", required=True, type=Path, help="Directory containing published basin folders (e.g., basins_27)")
    ap.add_argument("--min-basins", type=int, default=1, help="Minimum expected basin folders (default 1; pass 27 for full release)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    if not args.basins_dir.is_dir():
        raise FileNotFoundError(f"Basins directory not found: {args.basins_dir}")
    dirs = sorted(
        p for p in args.basins_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in {"__MACOSX", "__pycache__"}
    )
    if len(dirs) < args.min_basins:
        raise ValueError(f"Expected at least {args.min_basins} basin directories under {args.basins_dir}, found {len(dirs)}")

    results = [audit_basin(d) for d in dirs]
    failed = [r for r in results if not r["ok"]]
    summary = {
        "basins_checked": len(results),
        "basins_passed": len(results) - len(failed),
        "total_valid_pixels": sum(r["valid_pixels"] for r in results),
        "max_share_dev_all": max((r["max_share_dev"] for r in results), default=0.0),
        "max_cell_share_mismatch_all": max((r["max_cell_share_mismatch"] for r in results), default=0.0),
        "failed": failed,
        "records": results,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
