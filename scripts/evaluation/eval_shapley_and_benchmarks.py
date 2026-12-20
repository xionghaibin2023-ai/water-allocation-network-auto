"""Exact McNemar tests and two-factor Shapley decomposition (Table 3 & Figure 8).

Computes:
  phi_R = 0.5 * ([f(R1, B0) - f(R0, B0)] + [f(R1, B1) - f(R0, B1)])
  phi_B = 0.5 * ([f(R0, B1) - f(R0, B0)] + [f(R1, B1) - f(R1, B0)])
where R0 = unguided nearest-stream-pixel snapping (3 km search), R1 = 3 km area-guided
oracle diagnostic snapping benchmark (distinct from the 5 km GDW reservoir snapping rule
used during network construction), B0 = this study (240 m), and B1 = benchmark global
hydrography (MERIT Hydro 3" or HydroSHEDS 15").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


def exact_mcnemar(hit_a: pd.Series, hit_b: pd.Series) -> dict:
    n01 = int(((~hit_a) & hit_b).sum())
    n10 = int((hit_a & (~hit_b)).sum())
    n_disc = n01 + n10
    pval = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"n01_b_only": n01, "n10_a_only": n10, "p_value": pval}


def shapley_two_factor(f_r0_b0: float, f_r1_b0: float, f_r0_b1: float, f_r1_b1: float) -> dict:
    total_gap = f_r1_b1 - f_r0_b0
    phi_r = 0.5 * ((f_r1_b0 - f_r0_b0) + (f_r1_b1 - f_r0_b1))
    phi_b = 0.5 * ((f_r0_b1 - f_r0_b0) + (f_r1_b1 - f_r1_b0))
    if abs(total_gap) <= 1e-12:
        raise ValueError("total_gap is zero; percentage Shapley shares are undefined.")
    return {
        "total_gap_pp": round(total_gap, 4),
        "phi_snapping_pp": round(phi_r, 4),
        "phi_base_pp": round(phi_b, 4),
        "snapping_share_pct": round(100.0 * phi_r / total_gap, 2),
        "base_share_pct": round(100.0 * phi_b / total_gap, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute two-factor Shapley decomposition and McNemar benchmark tests.")
    ap.add_argument("--summary-csv", type=Path, help="Optional CSV with columns [rule, base, pct_le10]")
    args = ap.parse_args()

    if args.summary_csv:
        df = pd.read_csv(args.summary_csv)
        req = {"rule", "base", "pct_le10"}
        if not req.issubset(df.columns):
            raise ValueError(f"--summary-csv must contain columns {sorted(req)}")
        lut = {(str(r["rule"]), str(r["base"])): float(r["pct_le10"]) for _, r in df.iterrows()}
        out = {}
        for b1 in sorted({b for _, b in lut if b != "This study"}):
            if {("Same rule", "This study"), ("Area-guided", "This study"), ("Same rule", b1), ("Area-guided", b1)}.issubset(lut):
                out[f"vs_{b1}"] = shapley_two_factor(
                    lut[("Same rule", "This study")],
                    lut[("Area-guided", "This study")],
                    lut[("Same rule", b1)],
                    lut[("Area-guided", b1)],
                )
        print(json.dumps(out, indent=2))
        return

    # Canonical Table 3 verification (1,173 core hold-out gauges)
    out = {
        "vs_MERIT_Hydro_3arcsec": shapley_two_factor(71.7, 87.4, 78.1, 91.8),
        "vs_HydroSHEDS_15arcsec": shapley_two_factor(71.7, 87.4, 75.1, 90.4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
