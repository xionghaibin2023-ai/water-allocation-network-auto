"""Landscape-type stratification, Mann-Whitney U tests, and catchment-scale error bands (Table 4 & Figure 9).

Usage:
  python scripts/evaluation/eval_landscape_and_scale.py --gauges-csv <holdout_gauges.csv>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


SCALE_BINS = [
    ("<100", 0.0, 100.0),
    ("100-1000", 100.0, 1000.0),
    ("1000-5000", 1000.0, 5000.0),
    (">=5000", 5000.0, float("inf")),
]


def summarize_scale_bands(df: pd.DataFrame, area_col: str = "reported_area_km2", err_col: str = "abs_rel_err") -> list[dict]:
    out = []
    for label, lo, hi in SCALE_BINS:
        sub = df[(df[area_col] >= lo) & (df[area_col] < hi)]
        n = len(sub)
        matched = sub[sub[err_col].notna()]
        pct_le10 = 100.0 * float((matched[err_col] <= 0.10).sum()) / n if n else 0.0
        out.append({"band_km2": label, "n": n, "pct_le10": round(pct_le10, 2)})
    return out


def mann_whitney_group_test(err_a: np.ndarray, err_b: np.ndarray, alternative: str = "greater") -> dict:
    a = np.asarray(err_a, dtype=float)
    b = np.asarray(err_b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    res = mannwhitneyu(a, b, alternative=alternative)
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "median_a_pct": round(float(np.median(a) * 100.0), 3),
        "median_b_pct": round(float(np.median(b) * 100.0), 3),
        "u_stat": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate hold-out gauge errors across landscape types and scale bands.")
    ap.add_argument("--gauges-csv", required=True, type=Path, help="Per-gauge evaluation CSV")
    args = ap.parse_args()
    df = pd.read_csv(args.gauges_csv, encoding="utf-8-sig")
    print(json.dumps(summarize_scale_bands(df), indent=2))


if __name__ == "__main__":
    main()
