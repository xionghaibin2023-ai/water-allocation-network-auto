"""Summarize the 70-run stream-burning depth and scheme sensitivity experiments (Table S3 & Figure S1a).

Usage:
  python scripts/evaluation/eval_burning_sensitivity.py --runs-csv <burning_runs.csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate 7-basin stream-burning sensitivity metrics.")
    ap.add_argument("--runs-csv", required=True, type=Path, help="Per-basin burning experiment CSV")
    ap.add_argument("--group-col", default="scheme", help="Grouping column name")
    args = ap.parse_args()

    df = pd.read_csv(args.runs_csv, encoding="utf-8-sig")
    num_cols = [c for c in df.select_dtypes("number").columns]
    summary = df.groupby(args.group_col, dropna=False)[num_cols].agg(["mean", "min", "max"])
    print(summary.to_string())


if __name__ == "__main__":
    main()
