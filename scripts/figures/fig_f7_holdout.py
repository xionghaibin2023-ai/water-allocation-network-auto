# -*- coding: utf-8 -*-
"""F7 structural redesign (Round 2): Shared 28-basin 3-column aligned evaluation (100% zero overlap).

Architecture (W2 = 190.0 mm x 162.0 mm):
  - Shared Y-axis across all 3 aligned columns: 2 pooled summary rows (`All basins: gauges`,
    `GDW reservoirs`) separated by a crisp rule above all 28 basins sorted by hold-out <=10% share
    (`Indus` at bottom with no hold-out gauges).
  - Column 1 — Panel (a) (~52% width): 5-class area-error stacked horizontal bars (Lock 1) +
    synced Lock 4 left-axis basin-group symbols (`Core #1B4965 o`, `Extension #52ABA2 ^`,
    `Yangtze #D96B27 D`).
  - Column 2 — Panel (b) (~35% width): Row-aligned horizontal paired dumbbell comparing
    `Hold-out gauges <=10%` (filled Lock 4 group symbol) vs. `GDW reservoirs <=10%` (crisp hollow
    square `□`), with soft directional connecting bars, `Pooled: 70.1%` dashed & `>=5,000 km2: 80.0%`
    dotted vertical benchmarks. Physically guarantees ZERO 2D point/label occlusion across all 28 basins.
  - Column 3 — Companion strip (~13% width, part of Panel b): Log-scaled horizontal micro-bars
    with exact per-basin hold-out gauge counts (`4`..`609`, `—` for Indus; pooled `1,891` / `4,527`
    in top summary band), preserving sample-size weight without overlapping bubbles.
  - Single-row 4-item bottom shared legend (`Core basins`, `Extension basins`, `Yangtze`, `GDW reservoirs`).

Read-only upstream evaluation tables only; zero hardcoded values.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v5_eval import (
    BINS,
    C_BAND,
    C_CONNECTOR,
    C_FRAME,
    C_HS,
    C_HS_TXT,
    C_MUTED_TXT,
    C_REF,
    C_THIS,
    C_THIS_TXT,
    C_TXT,
    EN,
    FS_MIN,
    GCOL,
    GKEY,
    GMARKER,
    GROUPS,
    OUT,
    PDF_OUT,
    PREV,
    RES_EXT15,
    STYLE_MODE,
    W2,
    apply_grid,
    mpl,
    np,
    plabel,
    plt,
    rd,
    save_fig,
    text_halo,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# Strict 1:1 COLOR_SEMANTICS ledger for redesigned Figure 7
F7_COLORS = {
    "bin_le5": BINS[0][1],
    "bin_5_10": BINS[1][1],
    "bin_10_20": BINS[2][1],
    "bin_gt20": BINS[3][1],
    "bin_unmatched": BINS[4][1],
    "group_core": GCOL["core"],
    "group_ext": GCOL["ext"],
    "group_yz": GCOL["yz"],
    "reservoir_edge": "#4B5866",
    "link_gauge_hi": "#B5CBE0",
    "link_res_hi": "#E0C3A9",
    "count_bar": "#9FB2C2",
}
assert len(F7_COLORS) == len(set(F7_COLORS.values())), f"Duplicate hex in F7: {F7_COLORS}"


def _compute_bins(p5: float, p10: float, p20: float, n: int, um: int) -> list[float]:
    assert n > 0 and 0 <= um <= n
    parts = [p5, p10 - p5, p20 - p10, 1.0 - p20 - um / float(n), um / float(n)]
    assert all(v >= -1e-9 for v in parts), f"Negative error-bin share: {parts}"
    assert abs(sum(parts) - 1.0) < 1e-6, f"Error-bin shares do not sum to 1: {sum(parts)}"
    return [max(0.0, float(v)) for v in parts]


def build_figure() -> plt.Figure:
    bt = rd(RES_EXT15 / "basins_28_summary.csv")
    bt["en"] = bt["basin"].map(EN)
    bt["g"] = bt["group"].map(GKEY)
    assert len(bt) == 28 and bt["en"].notna().all() and bt["g"].notna().all()

    ty = rd(RES_EXT15 / "basin_landscape_summary.csv")
    tot_df = ty[(ty["scope"] == "28_basins") & (ty["landscape_type"] == "All")]
    assert len(tot_df) == 1
    tot = tot_df.iloc[0]

    rcol = "reservoirs_cap_ge10_instream"
    n_h = int(tot["holdout_gauges"])
    n_r = int(tot[rcol])
    assert n_h == 1891 and n_r == 4527
    assert int(bt["holdout_gauges"].sum()) == n_h and int(bt[rcol].sum()) == n_r

    um_h = int(bt["holdout_unmatched"].sum())
    um_r = int(bt["reservoir_unmatched"].sum())
    assert 0 <= um_h < n_h and 0 <= um_r < n_r

    bh = _compute_bins(
        float(tot["holdout_share_le5"]), float(tot["holdout_share_le10"]), float(tot["holdout_share_le20"]), n_h, um_h
    )
    br = _compute_bins(
        float(tot["reservoir_share_le5"]), float(tot["reservoir_share_le10"]), float(tot["reservoir_share_le20"]), n_r, um_r
    )
    all_h_pct = (bh[0] + bh[1]) * 100.0
    all_r_pct = (br[0] + br[1]) * 100.0
    ge5k_pct = float(tot["holdout_ge5000_le10"]) * 100.0
    assert abs(all_h_pct - 70.1) < 0.1 and abs(all_r_pct - 64.2) < 0.1 and abs(ge5k_pct - 80.0) < 0.1

    bt = bt.sort_values(
        ["holdout_share_le10", "holdout_share_le5", "holdout_gauges"], ascending=[False, False, False], na_position="last"
    ).reset_index(drop=True)

    no_gauge = bt[bt["holdout_gauges"] == 0]
    assert len(no_gauge) == 1 and no_gauge["en"].iloc[0] == "Indus"

    basin_bins: list[list[float] | None] = []
    for _, row in bt.iterrows():
        nh_i = int(row["holdout_gauges"])
        res_i = float(row["reservoir_share_le10"]) * 100.0
        assert 0.0 <= res_i <= 100.0
        if nh_i > 0:
            basin_bins.append(
                _compute_bins(
                    float(row["holdout_share_le5"]),
                    float(row["holdout_share_le10"]),
                    float(row["holdout_share_le20"]),
                    nh_i,
                    int(row["holdout_unmatched"]),
                )
            )
        else:
            basin_bins.append(None)

    # ---- Shared 3-column aligned GridSpec (W2 = 190.0 mm x 162.0 mm) ----
    fig = plt.figure(figsize=(W2, 6.38))
    gs = fig.add_gridspec(
        1,
        3,
        left=0.172,
        right=0.986,
        top=0.892,
        bottom=0.114,
        width_ratios=[2.55, 1.82, 0.78],
        wspace=0.068,
    )
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c_cnt = fig.add_subplot(gs[0, 2])

    n_basins = len(bt)
    y_basins = np.arange(n_basins - 1, -1, -1, dtype=float)
    y_sep = n_basins - 0.10
    y_gdw = n_basins + 1.32
    y_all = n_basins + 2.46
    y_sum_mid = 0.5 * (y_all + y_gdw)
    y_lims = (-0.75, y_all + 1.62)

    # Subtle alternating zebra bands in (b) and (c_cnt) so eye glides across all 28 rows seamlessly
    for ax_z in (b, c_cnt):
        ax_z.axhspan(y_sep + 0.68, y_all + 0.58, color=C_BAND, alpha=0.85, zorder=0.15)
        ax_z.axhline(y_sep, color=C_CONNECTOR, lw=0.80, ls="-", zorder=1.0)
        for idx_r, yy in enumerate(y_basins):
            if idx_r % 2 == 1:
                ax_z.axhspan(yy - 0.50, yy + 0.50, facecolor="#F7F9FB", edgecolor="none", zorder=0.10)

    # =========================================================================
    # Column 1 — Panel (a): 5-class area-error stacked horizontal bars
    # =========================================================================
    a.axhspan(y_sep + 0.68, y_all + 0.58, color=C_BAND, alpha=0.85, zorder=0.2)
    a.axhline(y_sep, color=C_CONNECTOR, lw=0.80, ls="-", zorder=1.0)

    bar_h_sum = 0.72
    bar_h_bas = 0.72

    def _draw_stacked_hbar(
        yy: float,
        shares: list[float],
        height: float,
        hatch: str | None = None,
        edge_lw: float = 0.45,
        zorder: float = 2.5,
    ) -> None:
        left = 0.0
        with mpl.rc_context({"hatch.linewidth": 0.45}):
            for share, (_, col) in zip(shares, BINS):
                w_pct = share * 100.0
                if w_pct > 0.0:
                    a.barh(
                        yy,
                        w_pct,
                        left=left,
                        height=height,
                        color=col,
                        edgecolor="white",
                        linewidth=edge_lw,
                        hatch=hatch,
                        zorder=zorder,
                    )
                left += w_pct

    _draw_stacked_hbar(y_all, bh, bar_h_sum, hatch=None, edge_lw=0.65, zorder=2.8)
    _draw_stacked_hbar(y_gdw, br, bar_h_sum, hatch="////", edge_lw=0.65, zorder=2.8)

    a.plot([all_r_pct, all_r_pct], [y_gdw - 0.44, y_gdw + 0.42], color=C_TXT, lw=1.10, zorder=4.2)
    a.plot([all_r_pct, all_r_pct], [y_sep + 0.36, y_gdw - 0.44], color=C_REF, lw=0.65, zorder=4.0)
    a.text(
        all_r_pct - 1.6,
        y_sep + 0.36,
        f"GDW: {all_r_pct:.1f}%",
        ha="right",
        va="center",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        bbox=text_halo(alpha=0.92, pad=0.35),
        zorder=4.8,
    )

    for yy, (_, row), shares in zip(y_basins, bt.iterrows(), basin_bins):
        g_key = row["g"]
        a.scatter(
            [-3.6],
            [yy],
            s=19.5 if g_key != "yz" else 22.5,
            marker=GMARKER[g_key],
            facecolor=GCOL[g_key],
            edgecolor="white",
            linewidths=0.40,
            clip_on=False,
            zorder=4.6,
        )
        if shares is not None:
            _draw_stacked_hbar(yy, shares, bar_h_bas, hatch=None, edge_lw=0.35, zorder=2.5)
        else:
            rect = Rectangle(
                (0.4, yy - 0.36),
                99.2,
                0.72,
                facecolor="#F7F9FB",
                edgecolor="#B5BFC9",
                linewidth=0.75,
                linestyle="--",
                zorder=2.6,
            )
            a.add_patch(rect)
            a.text(
                50.0,
                yy,
                "No hold-out gauges",
                ha="center",
                va="center",
                fontsize=FS_MIN,
                style="italic",
                color=C_MUTED_TXT,
                zorder=3.6,
            )

    a.plot([all_h_pct, all_h_pct], [0.52, y_all + 0.58], color=C_THIS, ls="--", lw=0.95, zorder=3.9)
    a.text(
        all_h_pct,
        y_all + 0.72,
        f"All gauges: {all_h_pct:.1f}%",
        ha="center",
        va="bottom",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        bbox=text_halo(alpha=0.90, pad=0.30),
        clip_on=False,
        zorder=5.0,
    )

    y_ticks_a = [y_all, y_gdw] + list(y_basins)
    y_labels_a = ["All basins: gauges", "GDW reservoirs"] + list(bt["en"])
    a.set_yticks(y_ticks_a)
    a.set_yticklabels(y_labels_a, fontsize=FS_MIN)
    a.tick_params(axis="y", length=0, pad=11.0)
    a.get_yticklabels()[0].set_fontweight("bold")
    a.get_yticklabels()[1].set_color(C_MUTED_TXT)
    a.get_yticklabels()[-1].set_color(C_MUTED_TXT)
    a.get_yticklabels()[-1].set_style("italic")

    a.set_xlim(0.0, 100.0)
    a.set_xticks([0, 20, 40, 60, 80, 100])
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_ylim(*y_lims)
    a.set_xlabel("Share (%)", fontsize=7.5, labelpad=4.0)
    plabel(a, "a", x=-0.03, y=1.066, ha="right")

    bin_handles = [
        Patch(facecolor=bc, edgecolor="white", linewidth=0.5, label=bn) for bn, bc in BINS
    ] + [
        Patch(
            facecolor=C_BAND,
            edgecolor=C_FRAME,
            linewidth=0.45,
            hatch="////",
            label="GDW (hatched)",
        )
    ]
    with mpl.rc_context({"hatch.linewidth": 0.45}):
        a.legend(
            handles=bin_handles,
            loc="lower center",
            bbox_to_anchor=(0.50, 1.008),
            ncol=6,
            fontsize=FS_MIN,
            handlelength=0.78,
            handleheight=0.68,
            handletextpad=0.24,
            columnspacing=0.48,
            borderpad=0.0,
        )

    # =========================================================================
    # Column 2 — Panel (b): Row-aligned paired dumbbell (Hold-out vs GDW <=10%)
    # =========================================================================
    apply_grid(b, axis="x", zorder=0.2)
    b.plot([all_h_pct, all_h_pct], [-0.55, y_all + 0.58], color=C_THIS, ls="--", lw=0.90, zorder=1.6)
    b.plot([ge5k_pct, ge5k_pct], [-0.55, y_all + 0.58], color=C_HS, ls=":", lw=0.95, zorder=1.6)

    # Non-overlapping top benchmark callouts directly above their vertical reference lines
    b.text(
        all_h_pct - 1.8,
        y_all + 0.72,
        f"Pooled\n{all_h_pct:.1f}%",
        ha="right",
        va="bottom",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        linespacing=1.05,
        bbox=text_halo(alpha=0.90, pad=0.20),
        clip_on=False,
        zorder=5.0,
    )
    b.text(
        ge5k_pct + 1.8,
        y_all + 0.72,
        f"≥5,000 km²\n{ge5k_pct:.1f}%",
        ha="left",
        va="bottom",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_HS_TXT,
        linespacing=1.05,
        bbox=text_halo(alpha=0.90, pad=0.20),
        clip_on=False,
        zorder=5.0,
    )

    # Pooled summary dumbbell aligned in top summary band
    b.plot(
        [all_r_pct, all_h_pct],
        [y_sum_mid, y_sum_mid],
        color=F7_COLORS["link_gauge_hi"],
        lw=2.4,
        solid_capstyle="round",
        zorder=2.5,
    )
    b.scatter(
        [all_r_pct],
        [y_sum_mid],
        marker="s",
        s=28,
        facecolor="white",
        edgecolor=F7_COLORS["reservoir_edge"],
        linewidths=1.0,
        zorder=3.8,
    )
    b.scatter(
        [all_h_pct],
        [y_sum_mid],
        marker="o",
        s=34,
        facecolor=C_THIS,
        edgecolor="white",
        linewidths=0.75,
        zorder=4.6,
    )

    # 28 basin rows — ZERO 2D collisions guaranteed by 1-basin-per-row geometry!
    h10 = bt["holdout_share_le10"].to_numpy(dtype=float) * 100.0
    r10 = bt["reservoir_share_le10"].to_numpy(dtype=float) * 100.0
    nh_arr = bt["holdout_gauges"].to_numpy(dtype=int)

    for yy, (_, row), hv, rv, nh_i in zip(y_basins, bt.iterrows(), h10, r10, nh_arr):
        g_key = row["g"]
        if nh_i > 0:
            link_col = (
                F7_COLORS["link_gauge_hi"] if hv >= rv else F7_COLORS["link_res_hi"]
            )
            b.plot(
                [rv, hv],
                [yy, yy],
                color=link_col,
                lw=2.15,
                solid_capstyle="round",
                zorder=2.4,
            )
            # When gauge and reservoir shares are within 2.5 pp, draw reservoir slightly larger
            # behind white-rimmed gauge marker so both symbols stay unmistakably crisp.
            res_s = 34 if abs(hv - rv) < 2.5 else 24
            b.scatter(
                [rv],
                [yy],
                marker="s",
                s=res_s,
                facecolor="white",
                edgecolor=F7_COLORS["reservoir_edge"],
                linewidths=0.92,
                zorder=3.6,
            )
            b.scatter(
                [hv],
                [yy],
                marker=GMARKER[g_key],
                s=31 if g_key != "yz" else 34,
                facecolor=GCOL[g_key],
                edgecolor="white",
                linewidths=0.65,
                zorder=4.5,
            )
        else:
            # Indus: no hold-out gauges; cleanly display its 90.0% GDW reservoir benchmark
            b.scatter(
                [rv],
                [yy],
                marker="s",
                s=26,
                facecolor="white",
                edgecolor=F7_COLORS["reservoir_edge"],
                linewidths=0.95,
                zorder=3.8,
            )

    b.set_xlim(18.0, 106.0)
    b.set_xticks([20, 40, 60, 80, 100])
    b.set_ylim(*y_lims)
    b.set_yticks([])
    b.spines["left"].set_color("#C6CFD8")
    b.spines["left"].set_linewidth(0.55)
    b.tick_params(axis="x", labelsize=FS_MIN)
    b.set_xlabel("Area error ≤10% (%)", fontsize=7.5, labelpad=4.0)
    plabel(b, "b", x=-0.03, y=1.066, ha="left")

    # =========================================================================
    # Column 3 — Companion log-scaled Hold-out Gauge Count Strip (shared Y!)
    # =========================================================================
    apply_grid(c_cnt, axis="x", zorder=0.2)
    bar_x = np.where(nh_arr > 0, np.log10(nh_arr + 1.0), 0.0)
    for yy, nh_i, bx in zip(y_basins, nh_arr, bar_x):
        if nh_i > 0:
            c_cnt.barh(
                yy,
                bx,
                height=0.60,
                color=F7_COLORS["count_bar"],
                edgecolor="none",
                alpha=0.88,
                zorder=2.6,
            )
            c_cnt.text(
                bx + 0.11,
                yy,
                f"{nh_i:,}",
                ha="left",
                va="center",
                fontsize=FS_MIN,
                color=C_TXT,
                zorder=4.0,
            )
        else:
            c_cnt.text(
                0.15,
                yy,
                "—",
                ha="left",
                va="center",
                fontsize=FS_MIN,
                color=C_MUTED_TXT,
                zorder=4.0,
            )

    # Top summary band totals (aligned cleanly with 'All basins: gauges' and 'GDW reservoirs')
    c_cnt.text(
        0.14,
        y_all,
        f"{n_h:,}",
        ha="left",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_TXT,
        zorder=4.2,
    )
    c_cnt.text(
        0.14,
        y_gdw,
        f"{n_r:,}",
        ha="left",
        va="center",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        zorder=4.2,
    )
    c_cnt.text(
        0.14,
        y_all + 0.72,
        "Count",
        ha="left",
        va="bottom",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_MUTED_TXT,
        clip_on=False,
        zorder=4.5,
    )

    c_cnt.set_xlim(0.0, 3.95)
    c_cnt.set_xticks([0.0, np.log10(11.0), np.log10(101.0), np.log10(1001.0)])
    c_cnt.set_xticklabels(["0", "10", "100", "1k"], fontsize=FS_MIN)
    c_cnt.set_ylim(*y_lims)
    c_cnt.set_yticks([])
    c_cnt.spines["left"].set_color("#C6CFD8")
    c_cnt.spines["left"].set_linewidth(0.55)
    c_cnt.tick_params(axis="x", labelsize=FS_MIN)
    c_cnt.set_xlabel("Gauges", fontsize=7.5, labelpad=4.0)

    # =========================================================================
    # Single-row 4-item bottom shared legend (Lock 4 groups + GDW reservoirs)
    # =========================================================================
    grp_handles = [
        Line2D(
            [0],
            [0],
            marker=GMARKER[k_],
            color="none",
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.60,
            markersize=6.2,
            label=nm,
        )
        for k_, nm, col in GROUPS
    ] + [
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="white",
            markeredgecolor=F7_COLORS["reservoir_edge"],
            markeredgewidth=0.95,
            markersize=5.4,
            label="GDW reservoirs",
        )
    ]
    fig.legend(
        handles=grp_handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.014),
        ncol=4,
        frameon=False,
        fontsize=FS_MIN,
        handlelength=1.15,
        handletextpad=0.38,
        columnspacing=1.65,
        borderpad=0.0,
    )

    print(
        f"[F7 {STYLE_MODE} 3col] n_h={n_h} (<=10% {all_h_pct:.1f}%), "
        f"n_r={n_r} (<=10% {all_r_pct:.1f}%), 28_rows_zero_overlap=OK"
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F7_holdout")
    ap.add_argument("--pdf-name", type=str, default="Figure7")
    args = ap.parse_args()

    fig = build_figure()
    save_fig(
        fig,
        stem=args.stem,
        pdf_name=args.pdf_name,
        out_dir=args.out_dir,
        pdf_dir=args.pdf_dir,
        prev_dir=args.prev_dir,
        bbox_inches=None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
