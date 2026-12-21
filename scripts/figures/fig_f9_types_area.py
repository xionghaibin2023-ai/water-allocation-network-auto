# -*- coding: utf-8 -*-
"""F9 structural redesign (Round 3): Balanced 2-row editorial evaluation with golden-ratio Panel (c).

Architecture (W2 = 190.0 mm x 129.5 mm):
  - Top row, Panel (a) (left): Monotonically ranked landscape-type deviation from pooled 70.1%
    (Arid 74.4% -> Mountain 64.5%, Irrigated delta highlighted in exclusive deep crimson #A62639
    with subtle blush row band) paired tightly with an aligned horizontal `Gauges` count micro-bar
    column (35..1,461) eliminating floating size-legend circles.
  - Top row, Panel (b) (right): Horizontal raincloud distribution comparison (Gaussian KDE half-violin
    + IQR box + 10–90th whisker + white-centered median dot + faint raw-gauge rain strip on log
    absolute relative error axis) contrasting Irrigated delta (n=390, median 2.7%) vs. Non-delta,
    non-canal (n=366, median 2.2%, Mann–Whitney one-sided p=0.046 loaded dynamically from JSON).
  - Bottom row, Panel (c) (natural ~1.95:1 golden ratio, left-aligned with Panel a) + clean right
    vertical legend: Catchment-scale mechanism across 1,173 core gauges showing a translucent
    cool-blue snapping-rule gain ribbon bridging `This study (nearest)` to `This study (area-guided)`
    (+60.1 pp hero leap inside the highlighted `<100 km2` fixed 57.6 km2 threshold regime),
    contrasted against warm-amber `MERIT Hydro (nearest)` cleanly offset with zero overlap.

Read-only upstream evaluation tables & Mann-Whitney JSON only; zero hardcoded values.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v5_eval import (
    C_DELTA_FOCUS,
    C_DELTA_TXT,
    C_LANDFORM_OTHER,
    C_MERIT,
    C_MUTED_TXT,
    C_NEITHER,
    C_NEITHER_TXT,
    C_REF,
    C_THIS,
    C_THIS_TXT,
    C_TXT,
    FS_MIN,
    OUT,
    PDF_OUT,
    PREV,
    RES_CORE12,
    RES_EXT15,
    RES_HOLDOUT,
    STYLE_MODE,
    W2,
    apply_grid,
    np,
    pd,
    plabel,
    plt,
    rd,
    save_fig,
    text_halo,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import gaussian_kde

# Strict 1:1 COLOR_SEMANTICS ledger for redesigned Figure 9
F9_COLORS = {
    "irrigated_delta": C_DELTA_FOCUS,       # #A62639 exclusive deep crimson
    "above_pooled": "#4A7FA4",              # Crisp cool steel-blue (> pooled 70.1%)
    "below_pooled": C_LANDFORM_OTHER,       # #8B9BA8 airy slate-blue (< pooled 70.1%)
    "count_bar": "#9FB2C2",                 # Harmonized light slate count strip
    "neither_delta_canal": C_NEITHER,       # #3E4B56 crisp charcoal-slate
    "this_study": C_THIS,                   # #1B4965 deep ocean blue
    "merit_hydro": C_MERIT,                 # #D97228 warm amber
    "gain_ribbon": "#D6E8F4",               # Translucent cool-blue snapping-rule gain ribbon
}
assert len(F9_COLORS) == len(set(F9_COLORS.values())), f"Color collision in F9: {F9_COLORS}"


def build_figure() -> plt.Figure:
    # ---- Load read-only upstream tables & verified Mann-Whitney JSON ----
    ty = rd(RES_EXT15 / "basin_landscape_summary.csv")
    ty = ty[ty["scope"] == "28_basins"].copy()
    all_pct = float(ty[ty["landscape_type"] == "All"]["holdout_share_le10"].iloc[0]) * 100.0
    assert abs(all_pct - 70.1) < 0.1

    landform_names = [
        "Mountain",
        "Arid",
        "Cold",
        "Endorheic",
        "Delta",
        "Plain canal",
        "Irrigated delta",
    ]
    t = ty[ty["landscape_type"].isin(landform_names)].copy()
    t["en"] = t["landscape_type"]
    t["pct"] = t["holdout_share_le10"].astype(float) * 100.0
    t["n_g"] = t["holdout_gauges"].astype(int)
    # Sort monotonically ascending so highest (Arid) sits at top of y-axis (y=6)
    t = t.sort_values("pct", ascending=True).reset_index(drop=True)
    assert len(t) == 7 and t.iloc[-1]["en"] == "Arid" and t.iloc[0]["en"] == "Mountain"

    bt = rd(RES_EXT15 / "basins_28_summary.csv").set_index("basin")
    yz_gauges = rd(RES_EXT15 / "work" / "28_Yangtze" / "validation_HR_holdout_gauges.csv").assign(basin="28_Yangtze")
    st_df = pd.concat(
        [
            rd(RES_CORE12 / "holdout_gauge_area_validation.csv"),
            rd(RES_EXT15 / "holdout_gauge_area_validation.csv"),
            yz_gauges,
        ],
        ignore_index=True,
    )
    st_df = st_df[st_df["MATCHED"].astype(bool)].copy()

    irr_basins = bt.index[bt["irrigated_delta_flag"].astype(bool)]
    nei_basins = bt.index[(~bt["delta_flag"].astype(bool)) & (~bt["is_plain_canal"].astype(bool))]
    e_irr = np.sort(
        st_df[st_df["basin"].isin(irr_basins)]["REL_ERR"].abs().to_numpy(dtype=float) * 100.0
    )
    e_nei = np.sort(
        st_df[st_df["basin"].isin(nei_basins)]["REL_ERR"].abs().to_numpy(dtype=float) * 100.0
    )
    assert len(e_irr) == 390 and len(e_nei) == 366

    # Verified pre-computed Mann-Whitney test JSON (zero recomputation)
    mw_path = RES_EXT15 / "verification" / "stage04_landscape_test.json"
    assert mw_path.exists(), f"Missing verified JSON: {mw_path}"
    mw_json = json.loads(mw_path.read_text(encoding="utf-8"))["irrigated_delta_vs_other"]
    p_mw = float(mw_json["p"])
    med_irr_json = float(mw_json["median_a"]) * 100.0
    med_nei_json = float(mw_json["median_c"]) * 100.0
    assert abs(p_mw - 0.0458) < 0.001
    assert abs(float(np.median(e_irr)) - med_irr_json) < 0.05
    assert abs(float(np.median(e_nei)) - med_nei_json) < 0.05

    irr_le10 = float(np.mean(e_irr <= 10.0) * 100.0)
    nei_le10 = float(np.mean(e_nei <= 10.0) * 100.0)

    q = rd(RES_HOLDOUT / "holdout_four_products.csv")
    bins_ = ["<100", "100–1000", "1000–5000", "≥5000"]
    qa = q[q["scope"].isin(bins_) & (q["scope_level"] != "stratum")].copy()
    d_same = qa[qa["scheme"] == "THIS_NEAREST"].set_index("scope").reindex(bins_)
    d_guided = qa[qa["scheme"] == "THIS_GUIDED"].set_index("scope").reindex(bins_)
    d_merit = qa[qa["scheme"] == "MERIT_NEAREST"].set_index("scope").reindex(bins_)
    y_same = d_same["share_le10"].to_numpy(dtype=float) * 100.0
    y_guided = d_guided["share_le10"].to_numpy(dtype=float) * 100.0
    y_merit = d_merit["share_le10"].to_numpy(dtype=float) * 100.0
    n_core_total = int(d_same["gauge_count"].sum())
    assert n_core_total == 1173
    delta_small = float(y_guided[0] - y_same[0])
    assert abs(delta_small - 60.1) < 0.2

    # ---- Balanced 2-Row Editorial GridSpec (190.0 x 129.5 mm) ----
    # Top row (a)/(b) preserved unchanged; Bottom row (c) narrowed to natural ~1.95:1 golden ratio
    # (90.1 x 46.2 mm) with left y-axis spine aligned strictly to Panel (a) and vertical legend on right.
    fig = plt.figure(figsize=(W2, 5.10))
    gs_a = fig.add_gridspec(
        1, 2, left=0.128, right=0.500, top=0.938, bottom=0.566, width_ratios=[3.05, 1.05], wspace=0.05
    )
    gs_b = fig.add_gridspec(1, 1, left=0.618, right=0.986, top=0.938, bottom=0.566)
    gs_c = fig.add_gridspec(1, 1, left=0.128, right=0.592, top=0.445, bottom=0.088)

    a_main = fig.add_subplot(gs_a[0, 0])
    a_cnt = fig.add_subplot(gs_a[0, 1])
    b = fig.add_subplot(gs_b[0, 0])
    c = fig.add_subplot(gs_c[0, 0])

    # =========================================================================
    # Panel (a): Ranked landscape deviation + aligned horizontal gauge-count strip
    # =========================================================================
    y_pos = np.arange(len(t), dtype=float)
    apply_grid(a_main, axis="x", zorder=0.0)
    apply_grid(a_cnt, axis="x", zorder=0.0)

    # Subtle focal blush row band behind Irrigated delta across both aligned sub-axes
    idx_irr = int(t.index[t["en"] == "Irrigated delta"][0])
    for ax_row in (a_main, a_cnt):
        ax_row.axhspan(idx_irr - 0.44, idx_irr + 0.44, facecolor="#FDF1F2", edgecolor="none", zorder=0.2)

    a_main.axvline(all_pct, color=C_REF, ls="--", lw=0.95, zorder=1.6)
    a_main.text(
        all_pct + 0.35,
        len(t) - 0.18,
        f"All: {all_pct:.1f}%",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        ha="left",
        va="center",
        bbox=text_halo(alpha=0.90, pad=0.30),
        zorder=5.0,
    )

    for yy, row in zip(y_pos, t.itertuples()):
        is_focus = row.en == "Irrigated delta"
        if is_focus:
            col = F9_COLORS["irrigated_delta"]
        elif row.pct >= all_pct:
            col = F9_COLORS["above_pooled"]
        else:
            col = F9_COLORS["below_pooled"]

        # Crisp thick rounded stem + focal dot
        a_main.plot(
            [all_pct, row.pct],
            [yy, yy],
            color=col,
            lw=2.8 if is_focus else 2.2,
            alpha=0.95 if is_focus else 0.78,
            solid_capstyle="round",
            zorder=2.8 if is_focus else 2.2,
        )
        a_main.scatter(
            [row.pct],
            [yy],
            s=46 if is_focus else 36,
            facecolor=col,
            edgecolor="white",
            linewidths=0.80,
            zorder=4.5 if is_focus else 3.8,
        )

        # Clean non-overlapping percentage value beside dot (right if >=all_pct, left if <all_pct)
        if row.pct >= all_pct:
            tx, ha = row.pct + 0.65, "left"
        else:
            tx, ha = row.pct - 0.65, "right"
        a_main.text(
            tx,
            yy,
            f"{row.pct:.1f}%",
            va="center",
            ha=ha,
            fontsize=FS_MIN,
            fontweight="bold" if is_focus else "normal",
            color=C_DELTA_TXT if is_focus else C_TXT,
            bbox=text_halo(facecolor="#FDF1F2" if is_focus else "white", alpha=0.88, pad=0.20),
            zorder=4.8,
        )

        # Aligned gauge count micro-bar in companion right column
        bar_col = "#D48893" if is_focus else F9_COLORS["count_bar"]
        a_cnt.barh(yy, row.n_g, height=0.54, color=bar_col, edgecolor="none", alpha=0.92, zorder=2.6)
        a_cnt.text(
            row.n_g + 65,
            yy,
            f"{row.n_g:,}",
            va="center",
            ha="left",
            fontsize=FS_MIN,
            fontweight="bold" if is_focus else "normal",
            color=C_DELTA_TXT if is_focus else C_TXT,
            zorder=4.2,
        )

    a_main.set_yticks(y_pos)
    a_main.set_yticklabels(list(t["en"]), fontsize=FS_MIN)
    for tick_lbl, en_name in zip(a_main.get_yticklabels(), t["en"]):
        if en_name == "Irrigated delta":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_DELTA_TXT)

    a_main.set_xlim(60.2, 78.6)
    a_main.set_xticks([62, 66, 70, 74, 78])
    a_main.set_ylim(-0.65, len(t) - 0.02)
    a_main.tick_params(axis="x", labelsize=FS_MIN)
    a_main.set_xlabel("Gauges with error ≤10% (%)", fontsize=7.5, labelpad=3.5)
    plabel(a_main, "a", x=-0.03, y=1.040, ha="right")

    a_cnt.set_xlim(0.0, 2320.0)
    a_cnt.set_xticks([0, 1000])
    a_cnt.set_xticklabels(["0", "1k"], fontsize=FS_MIN)
    a_cnt.set_ylim(-0.65, len(t) - 0.02)
    a_cnt.set_yticks([])
    a_cnt.spines["left"].set_color("#C6CFD8")
    a_cnt.spines["left"].set_linewidth(0.55)
    a_cnt.tick_params(axis="x", labelsize=FS_MIN)
    a_cnt.set_xlabel("Gauges", fontsize=7.5, labelpad=3.5)

    # =========================================================================
    # Panel (b): Horizontal raincloud density + IQR box + median shift (log error)
    # =========================================================================
    apply_grid(b, axis="x", zorder=0.0)
    b.axvline(10.0, color=C_REF, ls=":", lw=1.05, zorder=1.6)
    b.text(
        11.6,
        1.88,
        "10% error",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        ha="left",
        va="top",
        bbox=text_halo(alpha=0.88, pad=0.20),
        zorder=4.8,
    )

    x_grid_log = np.linspace(np.log10(0.05), np.log10(200.0), 420)
    x_grid = 10.0 ** x_grid_log
    rng = np.random.default_rng(42)

    tracks = [
        (1.06, e_nei, "Non-delta,\nnon-canal", F9_COLORS["neither_delta_canal"], C_NEITHER_TXT, nei_le10, False),
        (0.00, e_irr, "Irrigated\ndelta", F9_COLORS["irrigated_delta"], C_DELTA_TXT, irr_le10, True),
    ]

    for y0, arr, lbl, col, txt_col, le10_v, is_focus in tracks:
        # Compute KDE on unclamped log10 error (floor only exact zeros at 0.01%) so no artificial
        # boundary pile-up occurs at the right window edge (200%)!
        arr_log_true = np.log10(np.maximum(arr, 0.01))
        kde = gaussian_kde(arr_log_true, bw_method=0.36)
        dens = kde(x_grid_log)
        dens_norm = dens / max(float(dens.max()), 1e-9) * 0.44

        # Upper half-violin density
        y_base_v = y0 + 0.08
        b.fill_between(
            x_grid,
            y_base_v,
            y_base_v + dens_norm,
            facecolor=col,
            alpha=0.26 if not is_focus else 0.24,
            edgecolor="none",
            zorder=2.4,
        )
        b.plot(
            x_grid,
            y_base_v + dens_norm,
            color=col,
            lw=1.25 if is_focus else 1.10,
            zorder=3.2,
        )

        # Faint raw-gauge rain strip strictly inside display window (no artificial right-wall stack)
        in_win = (arr >= 0.05) & (arr <= 200.0)
        arr_vis = arr[in_win]
        jitter_y = y0 - 0.14 - rng.uniform(0.0, 0.14, size=len(arr_vis))
        b.scatter(
            arr_vis,
            jitter_y,
            s=4.0,
            facecolor=col,
            edgecolor="none",
            alpha=0.14,
            rasterized=True,
            zorder=2.0,
        )

        # Exact percentiles (10th, Q1, median, Q3, 90th) computed on raw unclamped arrays
        p10, q1, med, q3, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
        b.plot([max(p10, 0.055), min(p90, 195.0)], [y0, y0], color=col, lw=1.15, zorder=3.6)
        b.add_patch(
            Rectangle(
                (max(q1, 0.055), y0 - 0.055),
                max(q3, 0.06) - max(q1, 0.055),
                0.11,
                facecolor=col,
                edgecolor="white",
                linewidth=0.55,
                alpha=0.92,
                zorder=4.0,
            )
        )
        b.scatter(
            [med],
            [y0],
            s=28,
            marker="o",
            facecolor="white",
            edgecolor=col,
            linewidths=1.35,
            zorder=5.0,
        )

        # Crisp median & <=10% summary positioned cleanly ABOVE the right violin tail (zero touch!)
        b.text(
            188.0,
            y0 + 0.50,
            f"Med. {med:.1f}%",
            ha="right",
            va="center",
            fontsize=FS_MIN,
            fontweight="bold" if is_focus else "normal",
            color=txt_col,
            bbox=text_halo(alpha=0.90, pad=0.18),
            zorder=5.2,
        )
        b.text(
            188.0,
            y0 + 0.31,
            f"≤10%: {le10_v:.1f}%",
            ha="right",
            va="center",
            fontsize=FS_MIN,
            color=txt_col if is_focus else C_MUTED_TXT,
            bbox=text_halo(alpha=0.90, pad=0.18),
            zorder=5.2,
        )

    # Verified dynamic Mann-Whitney one-sided p-value in open top-left sky (zero collision with 10% line!)
    b.text(
        0.020,
        0.982,
        f"Mann–Whitney p = {p_mw:.3f}",
        transform=b.transAxes,
        ha="left",
        va="top",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_DELTA_TXT,
        bbox=text_halo(alpha=0.92, pad=0.22),
        zorder=6.0,
    )

    b.set_xscale("log")
    b.set_xlim(0.05, 200.0)
    b.set_xticks([0.1, 1.0, 10.0, 100.0])
    b.set_xticklabels(["0.1", "1", "10", "100"], fontsize=FS_MIN)
    b.set_ylim(-0.36, 1.94)
    b.set_yticks([0.00, 1.06])
    b.set_yticklabels(["Irrigated\ndelta", "Non-delta,\nnon-canal"], fontsize=FS_MIN)
    b.get_yticklabels()[0].set_fontweight("bold")
    b.get_yticklabels()[0].set_color(C_DELTA_TXT)
    b.tick_params(axis="x", labelsize=FS_MIN)
    b.set_xlabel("Absolute relative area error (%)", fontsize=7.5, labelpad=3.5)
    plabel(b, "b", x=-0.03, y=1.040, ha="right")

    # =========================================================================
    # Panel (c): Golden-ratio catchment-scale mechanism (~1.95:1) + right vertical legend
    # =========================================================================
    x_c = np.arange(4, dtype=float)
    apply_grid(c, axis="y", zorder=0.0)

    # Subtle warm-ivory highlight band for the <100 km2 snapping-cutoff regime
    c.axvspan(-0.44, 0.44, facecolor="#FAF4EC", edgecolor="#E6DACA", linewidth=0.65, zorder=0.3)
    c.text(
        0.0,
        104.5,
        "57.6 km² cutoff",
        ha="center",
        va="center",
        fontsize=FS_MIN,
        color="#7A654D",
        bbox=text_halo(facecolor="#FAF4EC", alpha=0.88, pad=0.20),
        zorder=4.5,
    )

    # Shaded cool-blue snapping-rule gain ribbon bridging This study (nearest) -> (area-guided)
    c.fill_between(
        x_c,
        y_same,
        y_guided,
        facecolor=F9_COLORS["gain_ribbon"],
        alpha=0.68,
        edgecolor="none",
        zorder=1.6,
    )

    # Vertical gain bridges inside the ribbon (bins 1..3; bin 0 already has the explicit <-> leap bracket)
    for xi, ys_i, yg_i in zip(x_c[1:], y_same[1:], y_guided[1:]):
        c.plot([xi, xi], [ys_i, yg_i], color="#8EB4CF", lw=0.95, ls=":", alpha=0.72, zorder=2.2)

    # Lines & crisp markers (clean +0.13 dodge on MERIT Hydro -> ~3.0 mm daylight!)
    dx_m = 0.13
    c.plot(
        x_c,
        y_guided,
        color=F9_COLORS["this_study"],
        ls="--",
        lw=1.40,
        marker="o",
        ms=5.8,
        mfc="white",
        mec=F9_COLORS["this_study"],
        mew=1.40,
        zorder=4.0,
        clip_on=False,
    )
    c.plot(
        x_c,
        y_same,
        color=F9_COLORS["this_study"],
        ls="-",
        lw=1.90,
        marker="o",
        ms=5.6,
        mfc=F9_COLORS["this_study"],
        mec="white",
        mew=0.75,
        zorder=5.0,
        clip_on=False,
    )
    c.plot(
        x_c + dx_m,
        y_merit,
        color=F9_COLORS["merit_hydro"],
        ls="-",
        lw=1.50,
        marker="s",
        ms=4.8,
        mfc=F9_COLORS["merit_hydro"],
        mec="white",
        mew=0.65,
        zorder=4.6,
        clip_on=False,
    )

    # Hero +60.1 pp snapping-rule leap bracket inside <100 km2 band (transparent text -> seamless ribbon!)
    bx = -0.30
    c.plot([bx, -0.08], [y_same[0], y_same[0]], color=F9_COLORS["this_study"], lw=0.80, zorder=4.2)
    c.plot([bx, -0.08], [y_guided[0], y_guided[0]], color=F9_COLORS["this_study"], lw=0.80, zorder=4.2)
    c.annotate(
        "",
        xy=(bx, y_guided[0] - 0.5),
        xytext=(bx, y_same[0] + 0.5),
        arrowprops=dict(
            arrowstyle="<->",
            color=F9_COLORS["this_study"],
            lw=1.10,
            mutation_scale=7.5,
            shrinkA=0.5,
            shrinkB=0.5,
        ),
        zorder=4.8,
    )
    c.text(
        bx + 0.065,
        0.56 * (y_same[0] + y_guided[0]),
        f"+{delta_small:.1f} pp\nsnapping\ngain",
        ha="left",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        linespacing=1.08,
        zorder=5.4,
    )

    # Restrained key endpoint value callouts (below 4-callout budget!)
    c.text(
        x_c[0],
        y_same[0] - 6.8,
        f"{y_same[0]:.1f}%",
        ha="center",
        va="top",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        bbox=text_halo(facecolor="#FAF4EC", alpha=0.86, pad=0.20),
        zorder=5.4,
    )
    c.text(
        x_c[3],
        y_same[3] - 6.8,
        f"{y_same[3]:.1f}%",
        ha="center",
        va="top",
        fontsize=FS_MIN,
        fontweight="bold",
        color=C_THIS_TXT,
        bbox=text_halo(alpha=0.88, pad=0.20),
        zorder=5.4,
    )
    c.text(
        x_c[3],
        y_guided[3] + 5.2,
        f"{y_guided[3]:.1f}%",
        ha="center",
        va="bottom",
        fontsize=FS_MIN,
        color=C_THIS_TXT,
        bbox=text_halo(alpha=0.88, pad=0.20),
        zorder=5.4,
    )

    c.set_xticks(x_c)
    c.set_xticklabels(["<100", "100–1,000", "1,000–5,000", "≥5,000"], fontsize=FS_MIN)
    c.set_xlim(-0.52, 3.44)
    c.set_ylim(0.0, 111.5)
    c.set_yticks([0, 20, 40, 60, 80, 100])
    c.tick_params(axis="y", labelsize=FS_MIN)
    c.set_xlabel("Reported catchment area (km²)", fontsize=7.5, labelpad=3.5)
    c.set_ylabel("Gauges with error ≤10% (%)", fontsize=7.5, labelpad=3.5)
    plabel(c, "c", x=-0.03, y=1.040, ha="right")

    # Clean right-side vertical legend aligned beside Panel (c) (zero bottom bloat!)
    leg_handles_c = [
        Line2D(
            [0],
            [0],
            color=F9_COLORS["this_study"],
            ls="-",
            lw=1.85,
            marker="o",
            ms=5.2,
            mfc=F9_COLORS["this_study"],
            mec="white",
            mew=0.65,
            label="This study (nearest)",
        ),
        Line2D(
            [0],
            [0],
            color=F9_COLORS["this_study"],
            ls="--",
            lw=1.40,
            marker="o",
            ms=5.4,
            mfc="white",
            mec=F9_COLORS["this_study"],
            mew=1.35,
            label="This study (area-guided)",
        ),
        Line2D(
            [0],
            [0],
            color=F9_COLORS["merit_hydro"],
            ls="-",
            lw=1.50,
            marker="s",
            ms=4.8,
            mfc=F9_COLORS["merit_hydro"],
            mec="white",
            mew=0.60,
            label="MERIT Hydro (nearest)",
        ),
        Patch(
            facecolor=F9_COLORS["gain_ribbon"],
            edgecolor="#8EB4CF",
            linewidth=0.55,
            label="Snapping-rule gain",
        ),
    ]
    fig.legend(
        handles=leg_handles_c,
        loc="center left",
        bbox_to_anchor=(0.618, 0.268),
        ncol=1,
        frameon=False,
        fontsize=FS_MIN,
        handlelength=2.15,
        handletextpad=0.60,
        labelspacing=0.90,
        borderpad=0.0,
    )

    print(
        f"[F9 {STYLE_MODE} goldenC] ranked_a=OK, raincloud_b(p={p_mw:.3f})=OK, "
        f"ribbon_c_1.95x1(+{delta_small:.1f}pp, right_legend)=OK"
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F9_types_area")
    ap.add_argument("--pdf-name", type=str, default="Figure9")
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
