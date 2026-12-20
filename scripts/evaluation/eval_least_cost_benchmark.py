"""Mechanistic least-cost unit-to-node mapping benchmark (Zhou et al., 2021) for Figure 6 & Table S5.

Implements the cost function:
    C = (D_path + k * H_path) / ln(U)
where D_path is cumulative horizontal path length (m), H_path is cumulative upward elevation climb (m),
k is the elevation-to-distance weight (default k = 10,000), and U is upstream drainage area (km^2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def compute_cost_surface(d_path_m: np.ndarray, h_path_m: np.ndarray, u_area: np.ndarray, k: float = 10000.0) -> np.ndarray:
    denom = np.log(np.maximum(u_area, np.e))
    return (d_path_m + k * h_path_m) / denom


def paired_sign_test(first_arrival_hit: pd.Series, least_cost_hit: pd.Series) -> dict:
    fa_only = int((first_arrival_hit & (~least_cost_hit)).sum())
    lc_only = int(((~first_arrival_hit) & least_cost_hit).sum())
    n_disc = fa_only + lc_only
    pval = float(binomtest(min(fa_only, lc_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "first_arrival_total": int(first_arrival_hit.sum()),
        "least_cost_total": int(least_cost_hit.sum()),
        "first_arrival_only": fa_only,
        "least_cost_only": lc_only,
        "p_value": pval,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare first-arrival vs least-cost dominant-node agreement.")
    ap.add_argument("--unit-comparison-csv", required=True, type=Path, help="Per-unit comparison CSV")
    args = ap.parse_args()
    df = pd.read_csv(args.unit_comparison_csv, encoding="utf-8-sig")
    if {"first_arrival_match", "least_cost_match"}.issubset(df.columns):
        res = paired_sign_test(df["first_arrival_match"].astype(bool), df["least_cost_match"].astype(bool))
        print(json.dumps(res, indent=2))
    else:
        print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
