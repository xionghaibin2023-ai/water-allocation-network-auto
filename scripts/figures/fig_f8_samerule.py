# -*- coding: utf-8 -*-
"""F8: Same-rule hydrography comparison and Shapley gap decomposition (Round-5 M5 labels).

Round-5 refinements:
  - Panel (b) bottom legend:
      * 'MERIT Hydro base' -> 'MERIT Hydro grid'
      * 'HydroSHEDS base'  -> 'HydroSHEDS grid'
  - All numeric values, assertions, and Lock 1 / Theme E colors 100% preserved.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fig_style_v4 import *  # noqa: F403
from matplotlib.patches import Patch, Rectangle

F8A_BIN_COLORS = {
    "bin_le5": BINS[0][1],
    "bin_5_10": BINS[1][1],
    "bin_10_20": BINS[2][1],
    "bin_gt20": BINS[3][1],
    "bin_unmatched": BINS[4][1],
}
F8B_SHAPLEY_COLORS = {
    "snapping_rule": C_SHAPLEY_SNAP,
    "base_merit": C_SHAPLEY_BASE,
    "base_hs": C_SHAPLEY_BASE2,
}
assert len(F8A_BIN_COLORS) == len(set(F8A_BIN_COLORS.values()))
assert len(F8B_SHAPLEY_COLORS) == len(set(F8B_SHAPLEY_COLORS.values()))


def build_figure() -> plt.Figure:
    q_raw = rd(RES_HOLDOUT / "holdout_four_products.csv")
    q = q_raw[q_raw["scope_level"] == "overall"].set_index("scheme")
    n_core = int(q.loc["THIS_NEAREST", "gauge_count"])
    assert n_core == 1173

    rows_same = [
        ("THIS_NEAREST", "This study (240 m)", True),
        ("HS_NEAREST", "HydroSHEDS 15″", False),
        ("IHU_SAME", "MERIT-IHU 30″", False),
        ("MERIT_NEAREST", "MERIT Hydro 3″", False),
    ]
    rows_guided = [
        ("THIS_GUIDED", "This study (240 m)", True),
        ("HS_GUIDED", "HydroSHEDS 15″", False),
        ("MERIT_GUIDED", "MERIT Hydro 3″", False),
    ]
    for k, _, _ in rows_same + rows_guided:
        assert k in q.index and int(q.loc[k, "gauge_count"]) == n_core

    sh = rd(RES_HOLDOUT / "shapley_gap_decomposition.csv")
    for base_name, rng, exp_tot in (("MERIT", "all", 20.1), ("HydroSHEDS", "all", 18.7)):
        sub = sh[(sh["benchmark_base"] == base_name) & (sh["scope"] == rng)]
        assert len(sub) == 1
        r = sub.iloc[0]
        assert abs(float(r["total_gap_pp"]) - exp_tot) < 0.1

    fig = plt.figure(figsize=(W2, 3.68))
    gs_a = fig.add_gridspec(1, 1, left=0.140, right=0.470, top=0.910, bottom=0.220)
    gs_b = fig.add_gridspec(1, 1, left=0.635, right=0.990, top=0.910, bottom=0.220)
    a = fig.add_subplot(gs_a[0, 0])
    b = fig.add_subplot(gs_b[0, 0])

    # ---- Panel (a) ----
    y_same = [7.10, 6.10, 5.10, 4.10]
    y_guided = [2.15, 1.15, 0.15]
    bar_h_a = 0.68
    y_sep_a = 3.30
    a.axhspan(-0.45, y_sep_a, color=C_BAND, alpha=0.85, zorder=0.2)
    a.axhline(y_sep_a, color=C_CONNECTOR, lw=0.85, ls="-", zorder=1.2)

    y_all_a = y_same + y_guided
    rows_all_a = rows_same + rows_guided
    le10_summary: dict[str, float] = {}
    for yy, (k, nm, is_hero) in zip(y_all_a, rows_all_a):
        r = q.loc[k]
        un = float(r["unmatched_count"]) / float(n_core)
        p5, p10, p20 = float(r["share_le5"]), float(r["share_le10"]), float(r["share_le20"])
        parts = [p5, p10 - p5, p20 - p10, 1.0 - p20 - un, un]
        assert all(v >= -1e-9 for v in parts) and abs(sum(parts) - 1.0) < 1e-6
        le10_summary[k] = p10 * 100.0
        left = 0.0
        for v, (_, bc) in zip(parts, BINS):
            w_pct = max(0.0, v) * 100.0
            a.barh(yy, w_pct, left=left, color=bc, height=bar_h_a, edgecolor="white", linewidth=0.55, zorder=2.5)
            left += w_pct
        a.text(
            1.036, yy, f"{p10 * 100.0:.1f}%", transform=a.get_yaxis_transform(), va="center", ha="left",
            fontsize=FS_MIN, fontweight="bold" if is_hero else "normal",
            color=C_THIS_TXT if is_hero else C_TXT, clip_on=False, zorder=4.0,
        )

    a.spines["left"].set_zorder(4.2)
    a.text(0.8, 7.72, "Same snapping rule (nearest stream pixel)", fontsize=6.7, fontweight="bold", color=C_TXT, ha="left", va="bottom", zorder=4.5)
    a.text(0.8, 2.74, "Area-guided (uses reported area)", fontsize=6.7, fontweight="bold", color=C_TXT, ha="left", va="bottom", zorder=4.5)
    a.text(1.036, 7.72, "Error ≤10%", transform=a.get_yaxis_transform(), fontsize=FS_MIN, fontweight="bold", color=C_TXT, ha="left", va="bottom", clip_on=False, zorder=4.5)

    a.set_yticks(y_all_a)
    a.set_yticklabels([r[1] for r in rows_all_a], fontsize=FS_MIN)
    for tick_lbl, (_, _, is_hero) in zip(a.get_yticklabels(), rows_all_a):
        if is_hero:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_THIS_TXT)

    a.set_xlim(0.0, 100.0)
    a.set_xticks([0, 20, 40, 60, 80, 100])
    a.set_ylim(-0.45, 8.38)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Hold-out gauge share (%)", fontsize=7.5, labelpad=4.5)
    a.xaxis.set_label_coords(0.50, -0.125)
    plabel(a, "a", x=-0.03, y=1.040, ha="right")

    bin_handles = [Patch(facecolor=bc, edgecolor="white", linewidth=0.5, label=bn) for bn, bc in BINS]
    a.legend(
        handles=bin_handles, loc="upper center", bbox_to_anchor=(0.50, -0.225), ncol=5, fontsize=FS_MIN,
        handlelength=0.92, handleheight=0.70, handletextpad=0.30, columnspacing=0.68, borderpad=0.0,
    )

    # ---- Panel (b) ----
    x_axis_max, x_lim_max = 25.0, 35.8
    y_merit, y_hs = [6.45, 5.45, 4.45], [2.25, 1.25, 0.25]
    bar_h_b, y_sep_b = 0.64, 3.52

    b.add_patch(Rectangle((0.0, -0.45), x_lim_max, y_sep_b + 0.45, facecolor=C_BAND, edgecolor="none", alpha=0.85, zorder=0.1))
    b.plot([0.0, x_lim_max], [y_sep_b, y_sep_b], color=C_CONNECTOR, lw=0.85, zorder=1.2)
    for gx in (5.0, 10.0, 15.0, 20.0, 25.0):
        b.plot([gx, gx], [-0.45, 7.65], color=C_GRID, lw=float(NEUTRAL["grid_lw"]), zorder=0.4)

    blocks = [
        ("MERIT", F8B_SHAPLEY_COLORS["base_merit"], y_merit, 7.06, "vs. MERIT Hydro 3″ (area-guided)", "white"),
        ("HydroSHEDS", F8B_SHAPLEY_COLORS["base_hs"], y_hs, 2.86, "vs. HydroSHEDS 15″ (area-guided)", C_BAND),
    ]
    ranges = [("all", "All gauges", True), ("<5000", "<5,000 km²", False), ("≥5000", "≥5,000 km²", False)]
    yticks_b, ylabels_b, ybold_b = [], [], []

    for base_key, base_col, ys_blk, hdr_y, hdr_txt, bg_col in blocks:
        b.text(0.40, hdr_y, hdr_txt, fontsize=6.7, fontweight="bold", color=C_TXT, ha="left", va="bottom",
               bbox=text_halo(alpha=0.92, pad=0.4, facecolor=bg_col), zorder=4.5)
        for yy, (rng_k, rng_lbl, is_all) in zip(ys_blk, ranges):
            r = sh[(sh["benchmark_base"] == base_key) & (sh["scope"] == rng_k)].iloc[0]
            rule_pp, base_pp, tot_pp = float(r["phi_snapping_pp"]), float(r["phi_base_pp"]), float(r["total_gap_pp"])
            rule_pct = float(r["snapping_share_frac"]) * 100.0
            b.barh(yy, rule_pp, left=0.0, height=bar_h_b, color=F8B_SHAPLEY_COLORS["snapping_rule"], edgecolor="white", linewidth=0.65, zorder=3.0)
            b.barh(yy, base_pp, left=rule_pp, height=bar_h_b, color=base_col, edgecolor="white", linewidth=0.65, zorder=3.0)
            if rule_pp >= 4.2:
                b.text(0.5 * rule_pp, yy, f"{rule_pp:.1f}", ha="center", va="center", fontsize=FS_MIN,
                       fontweight="bold" if is_all else "normal", color="white", zorder=4.0)
            if base_pp >= 3.0:
                b.text(rule_pp + 0.5 * base_pp, yy, f"{base_pp:.1f}", ha="center", va="center", fontsize=FS_MIN,
                       fontweight="bold" if is_all else "normal", color="white", zorder=4.0)
            b.text(tot_pp + 0.55, yy, f"{tot_pp:.1f} pp ({rule_pct:.0f}% rule)", ha="left", va="center", fontsize=FS_MIN,
                   fontweight="bold" if is_all else "normal", color=C_DIAG_TXT if is_all else C_TXT,
                   bbox=text_halo(alpha=0.94, pad=0.55, facecolor=bg_col), clip_on=False, zorder=4.8)
            yticks_b.append(yy)
            ylabels_b.append(rng_lbl)
            ybold_b.append(is_all)

    b.set_yticks(yticks_b)
    b.set_yticklabels(ylabels_b, fontsize=FS_MIN)
    for tick_lbl, is_all in zip(b.get_yticklabels(), ybold_b):
        if is_all:
            tick_lbl.set_fontweight("bold")

    b.set_xlim(0.0, x_lim_max)
    b.set_xticks([0, 5, 10, 15, 20, 25])
    b.spines["bottom"].set_bounds(0.0, x_axis_max)
    b.spines["left"].set_zorder(4.2)
    b.set_ylim(-0.45, 7.65)
    b.tick_params(axis="x", labelsize=FS_MIN)
    b.set_xlabel("Gap to benchmark (pp)", fontsize=7.5, labelpad=4.5)
    b.xaxis.set_label_coords(0.5 * x_axis_max / x_lim_max, -0.125)
    plabel(b, "b", x=-0.03, y=1.040, ha="right")

    # Round-5 M5 legend labels: 'MERIT Hydro grid' / 'HydroSHEDS grid'
    leg_handles_b = [
        Patch(facecolor=F8B_SHAPLEY_COLORS["snapping_rule"], edgecolor="white", linewidth=0.5, label="Snapping rule"),
        Patch(facecolor=F8B_SHAPLEY_COLORS["base_merit"], edgecolor="white", linewidth=0.5, label="MERIT Hydro grid"),
        Patch(facecolor=F8B_SHAPLEY_COLORS["base_hs"], edgecolor="white", linewidth=0.5, label="HydroSHEDS grid"),
    ]
    b.legend(
        handles=leg_handles_b, loc="upper center", bbox_to_anchor=(0.5 * x_axis_max / x_lim_max, -0.225),
        ncol=3, fontsize=FS_MIN, handlelength=0.92, handleheight=0.70, handletextpad=0.30, columnspacing=0.65, borderpad=0.0,
    )
    print(f"[F8 {STYLE_MODE}] n={n_core}, grid legend labels applied.")
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F8_samerule")
    ap.add_argument("--pdf-name", type=str, default="Figure8")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
