# -*- coding: utf-8 -*-
"""FS1: Burning-scheme sensitivity across 7 basins and Yangtze 6-arm hard-gate verification.

Layout and palette:
  1. Expanded Panel (a) row pitch (canvas H=6.56 in) with widened 4-scheme vertical dodge
     (`dy = [-0.275, -0.092, +0.092, +0.275]`) and marker radii (`s = 19-24`) so tied
     schemes remain visually separated.
  2. Unified Scheme A palette:
       - Graded 20/6 m / PASS:      #1E756B emerald-teal (card bg #EAF5F3)
       - Uniform deep (20/20 m):    #1B4965 deep ocean blue
       - Uniform shallow (6/6 m):   #D97228 warm amber
       - No burning (0/0 m) / FAIL: #A62639 crisp berry-crimson (card bg #FCEEEF)
  3. Verifies upstream burning-scheme and Yangtze arm-gate assertions (`28/28` gates,
     `56.0%`, `35.6 km`, `12.3 km`, `6->1`, `3->1`, `76.6%`, Yangtze `419/418/414`,
     `~1,172x surge`).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_tierb_eval import (
    C_CONNECTOR,
    C_FRAME,
    C_GRID,
    C_MUTED_TXT,
    C_REF,
    C_TXT,
    EN,
    FS1_PAL,
    FS_MIN,
    OUT,
    PDF_OUT,
    PREV,
    RES_BURNING_YZ,
    STYLE_MODE,
    TXT_TOKENS,
    VAL_BURNING,
    W2,
    np,
    plabel,
    plt,
    rd,
    save_fig,
    text_halo,
)
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter

SUP_DIGITS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _fmt_pow10_unicode(val: float, _pos: int | None = None) -> str:
    exp = int(round(np.log10(val)))
    return f"10{str(exp).translate(SUP_DIGITS)}"


def _draw_vector_check(ax: plt.Axes, cx: float, cy: float, color: str) -> None:
    xs = [cx - 0.16, cx - 0.03, cx + 0.18]
    ys = [cy + 0.01, cy + 0.14, cy - 0.15]
    ax.plot(xs, ys, color=color, lw=1.40, solid_capstyle="round", solid_joinstyle="round", zorder=5)


def _draw_vector_cross(ax: plt.Axes, cx: float, cy: float, color: str) -> None:
    d = 0.13
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color=color, lw=1.35, solid_capstyle="round", zorder=5)
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color=color, lw=1.35, solid_capstyle="round", zorder=5)


def _style_clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_FRAME)
    ax.spines["bottom"].set_color(C_FRAME)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="x", direction="in", length=2.6, width=0.65, labelsize=FS_MIN, colors=C_TXT)
    ax.tick_params(axis="y", length=0, colors=C_TXT)


def build_figure() -> plt.Figure:
    df_basins = rd(VAL_BURNING / "burning_scheme_comparison.csv").copy()
    df_sum = rd(VAL_BURNING / "burning_scheme_summary.csv").set_index("scheme")
    df_arms_raw = rd(RES_BURNING_YZ / "yangtze_arm_gates_and_nodes.csv").set_index("arm")

    n_basin_runs = len(df_basins)
    n_basin_pass = int(df_basins["all_6_gates_pass"].sum())
    assert n_basin_runs == 28 and n_basin_pass == 28
    assert len(df_sum) == 4 and (df_sum["basins_all_6_gates_pass"] == 7).all()

    df_basins["en"] = df_basins["basin"].map(EN)
    assert not df_basins["en"].isna().any()

    base_rows = df_basins[df_basins["scheme"] == "d20_6"]
    assert len(base_rows) == 7 and np.allclose(base_rows["spill_edge_same_as_base_frac"].to_numpy(dtype=float), 1.0)

    basin_order = (
        df_basins[df_basins["scheme"] == "d0_0"]
        .sort_values("spill_edge_same_as_base_frac", ascending=True)["en"]
        .tolist()
    )
    assert len(basin_order) == 7
    assert basin_order[0] == "Chao Phraya" and basin_order[-1] == "Po"

    d0_by_basin = df_basins[df_basins["scheme"] == "d0_0"].set_index("en")
    d20_6_by_basin = df_basins[df_basins["scheme"] == "d20_6"].set_index("en")

    cp_spill_d0 = 100.0 * float(d0_by_basin.loc["Chao Phraya", "spill_edge_same_as_base_frac"])
    rh_spill_d0 = 100.0 * float(d0_by_basin.loc["Rhine", "spill_edge_same_as_base_frac"])
    rh_shift_km = float(d0_by_basin.loc["Rhine", "outlet_shift_km"])
    po_shift_km = float(d0_by_basin.loc["Po", "outlet_shift_km"])
    po_sea_base = int(d20_6_by_basin.loc["Po", "sea_terminal_count"])
    po_sea_d0 = int(d0_by_basin.loc["Po", "sea_terminal_count"])
    col_sea_base = int(d20_6_by_basin.loc["Columbia", "sea_terminal_count"])
    col_sea_d0 = int(d0_by_basin.loc["Columbia", "sea_terminal_count"])

    assert abs(cp_spill_d0 - 56.0) < 0.1 and abs(rh_shift_km - 35.60) < 0.05
    assert abs(po_shift_km - 12.27) < 0.05 and po_sea_base == 3 and po_sea_d0 == 1
    assert col_sea_base == 6 and col_sea_d0 == 1

    mean_deep = 100.0 * float(df_sum.loc["d20_20", "mean_spill_edge_same_as_base_frac"])
    mean_shal = 100.0 * float(df_sum.loc["d6_6", "mean_spill_edge_same_as_base_frac"])
    mean_none = 100.0 * float(df_sum.loc["d0_0", "mean_spill_edge_same_as_base_frac"])
    assert 90.0 < mean_deep < 100.0 and 90.0 < mean_shal < 100.0 and 70.0 < mean_none < 85.0

    arm_specs = [
        ("A", "Graded burning (adopted)"),
        ("Ar", "Graded, separate run"),
        ("B20", "Uniform deep (20/20 m)"),
        ("B6", "Uniform shallow (6/6 m)"),
        ("C", "No burning (0/0 m)"),
        ("D", "Graded, no profile\nmonotonization"),
    ]
    for chk_col in ("resolved_nodes", "unresolved_nodes", "max_non_ocean_terminal_acc", "all_gates_pass"):
        assert df_arms_raw.loc["A", chk_col] == df_arms_raw.loc["SHIPPED", chk_col]

    gate_specs = [
        ("four_mainstems_reach_sea", "4 main\nstems"),
        ("no_north_boundary_leak", "No north\nleak"),
        ("no_high_acc_non_ocean_sink", "No high\nsink"),
        ("resolved_ge_419", "Resolved\n≥ 419"),
        ("unresolved_le_19", "Unres.\n≤ 19"),
        ("d8_sink_le_1", "Inland\nsink ≤ 1"),
    ]

    res_threshold = 419
    base_res = int(df_arms_raw.loc["A", "resolved_nodes"])
    b6_res = int(df_arms_raw.loc["B6", "resolved_nodes"])
    c_res = int(df_arms_raw.loc["C", "resolved_nodes"])
    assert (base_res, b6_res, c_res) == (419, 418, 414)

    base_sink = float(df_arms_raw.loc["A", "max_non_ocean_terminal_acc"])
    fail_sink_arms = [k for k, _ in arm_specs if not bool(df_arms_raw.loc[k, "no_high_acc_non_ocean_sink"])]
    assert fail_sink_arms == ["Ar", "B20", "D"]
    fail_sinks = [float(df_arms_raw.loc[k, "max_non_ocean_terminal_acc"]) for k in fail_sink_arms]
    sink_fail_min, sink_fail_max = min(fail_sinks), max(fail_sinks)
    jump_mean = float(np.mean(fail_sinks) / base_sink)
    assert 1150.0 < jump_mean < 1200.0

    # Scheme A 4-scheme encoding with generous vertical dodge (±0.275 / ±0.092) & crisp non-overlapping sizes
    scheme_order = ["d20_6", "d20_20", "d6_6", "d0_0"]
    scheme_meta = {
        "d20_6": {
            "label": "Graded 20/6 m (baseline)",
            "color": FS1_PAL["graded"],
            "mfc": FS1_PAL["graded"],
            "mec": "white",
            "marker": "o",
            "s": 24,
            "lw": 0.50,
            "dy": -0.275,
            "zorder": 6.0,
        },
        "d20_20": {
            "label": "Uniform deep (20/20 m)",
            "color": FS1_PAL["deep"],
            "mfc": FS1_PAL["deep"],
            "mec": "white",
            "marker": "s",
            "s": 19,
            "lw": 0.50,
            "dy": -0.092,
            "zorder": 5.0,
        },
        "d6_6": {
            "label": "Uniform shallow (6/6 m)",
            "color": FS1_PAL["shallow"],
            "mfc": FS1_PAL["shallow"],
            "mec": "white",
            "marker": "^",
            "s": 22,
            "lw": 0.50,
            "dy": 0.092,
            "zorder": 5.0,
        },
        "d0_0": {
            "label": "No burning (0/0 m)",
            "color": FS1_PAL["none"],
            "mfc": "white",
            "mec": FS1_PAL["none"],
            "marker": "D",
            "s": 19,
            "lw": 1.15,
            "dy": 0.275,
            "zorder": 7.0,
        },
    }

    # Expanded vertical breathing room for Panel (a) (190.0 x 166.6 mm) -> 0 tied-symbol crowding!
    fig = plt.figure(figsize=(W2, 6.56), facecolor="white")
    left_margin = 0.186
    right_margin = 0.988

    gs_top = fig.add_gridspec(
        1,
        3,
        left=left_margin,
        right=right_margin,
        top=0.946,
        bottom=0.548,
        width_ratios=[1.0, 1.0, 1.38],
        wspace=0.11,
    )
    gs_bot = fig.add_gridspec(
        1,
        3,
        left=left_margin,
        right=right_margin,
        top=0.348,
        bottom=0.068,
        width_ratios=[2.46, 0.88, 1.12],
        wspace=0.10,
    )

    ax_a1 = fig.add_subplot(gs_top[0, 0])
    ax_a2 = fig.add_subplot(gs_top[0, 1], sharey=ax_a1)
    ax_a3 = fig.add_subplot(gs_top[0, 2], sharey=ax_a1)

    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    ax_b2 = fig.add_subplot(gs_bot[0, 1], sharey=ax_b1)
    ax_b3 = fig.add_subplot(gs_bot[0, 2], sharey=ax_b1)

    # =========================================================================
    # Upper Block (a): Shared-Y 3-column small multiples (zero tied overlap!)
    # =========================================================================
    y_basins = np.arange(len(basin_order), dtype=float)
    y_mean = 7.82
    y_all = list(y_basins) + [y_mean]
    y_labels_a = basin_order + ["Mean"]

    top_specs = [
        (ax_a1, "holdout_le_10pct", "mean_holdout_le_10pct", "Hold-out gauges, error ≤10% (%)", (44.0, 96.0), [50, 60, 70, 80, 90]),
        (ax_a2, "reservoir_le_10pct", "mean_reservoir_le_10pct", "GDW reservoirs, error ≤10% (%)", (18.0, 93.0), [25, 45, 65, 85]),
        (ax_a3, "spill_edge_same_as_base_frac", "mean_spill_edge_same_as_base_frac", "Identical spill edges (%)", (42.0, 100.0), [50, 60, 70, 80, 90, 100]),
    ]

    d0_col3_callouts = {
        "Chao Phraya": f"{cp_spill_d0:.1f}%",
        "Rhine": f"{rh_shift_km:.1f} km shift",
        "Columbia": f"{col_sea_base}→{col_sea_d0} sea",
        "Po": f"{po_shift_km:.1f} km shift; {po_sea_base}→{po_sea_d0} sea",
    }

    for ax, col_b, col_s, xlabel, xlim, xticks in top_specs:
        _style_clean_axis(ax)
        # Subtle alternating basin row guides so each basin's 4-symbol band reads unambiguously
        for idx in range(len(basin_order)):
            if idx % 2 == 1:
                ax.axhspan(idx - 0.44, idx + 0.44, facecolor="#F7F9FA", edgecolor="none", zorder=0.0)
        ax.axhspan(y_mean - 0.46, y_mean + 0.46, facecolor=FS1_PAL["pass_bg"], alpha=0.68, zorder=0.0)
        ax.axhline(6.88, color=C_CONNECTOR, lw=0.80, ls="--", zorder=1.0)

        for xt in xticks:
            ax.axvline(xt, color=C_GRID, lw=0.50, zorder=0.2)
        if ax is ax_a3:
            ax.axvline(100.0, color=C_REF, lw=0.90, ls="--", zorder=1.2, clip_on=False)

        for idx, b_en in enumerate(basin_order):
            sub = df_basins[df_basins["en"] == b_en].set_index("scheme")
            vals = [100.0 * float(sub.loc[s, col_b]) for s in scheme_order]
            if max(vals) - min(vals) > 0.25:
                ax.plot([min(vals), max(vals)], [idx, idx], color=C_CONNECTOR, lw=1.05, zorder=2.0)

            for s in scheme_order:
                v = 100.0 * float(sub.loc[s, col_b])
                m = scheme_meta[s]
                yy = idx + m["dy"]
                ax.scatter(
                    [v],
                    [yy],
                    s=m["s"],
                    marker=m["marker"],
                    facecolors=m["mfc"],
                    edgecolors=m["mec"],
                    linewidths=m["lw"],
                    zorder=m["zorder"],
                    clip_on=False,
                )
                if (ax is ax_a3) and (s == "d0_0") and (b_en in d0_col3_callouts):
                    ax.text(
                        v - 2.3,
                        yy,
                        d0_col3_callouts[b_en],
                        color=TXT_TOKENS["crimson"],
                        fontsize=FS_MIN,
                        fontweight="bold",
                        ha="right",
                        va="center",
                        bbox=text_halo(alpha=0.88, pad=0.45),
                        zorder=8.0,
                    )

        mvals = [100.0 * float(df_sum.loc[s, col_s]) for s in scheme_order]
        if max(mvals) - min(mvals) > 0.25:
            ax.plot([min(mvals), max(mvals)], [y_mean, y_mean], color="#9EB5B2", lw=1.20, zorder=2.0)
        for s in scheme_order:
            v = 100.0 * float(df_sum.loc[s, col_s])
            m = scheme_meta[s]
            ax.scatter(
                [v],
                [y_mean + m["dy"]],
                s=m["s"] * 1.12,
                marker=m["marker"],
                facecolors=m["mfc"],
                edgecolors=m["mec"],
                linewidths=m["lw"],
                zorder=m["zorder"],
                clip_on=False,
            )

        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=6.9, color=C_TXT, labelpad=3.8)
        ax.set_ylim(y_mean + 0.62, -0.62)
        ax.set_yticks(y_all)

    ax_a1.set_yticklabels(y_labels_a, fontsize=7.0, color=C_TXT)
    ax_a1.tick_params(axis="y", pad=4.0)
    ax_a1.get_yticklabels()[-1].set_fontweight("bold")
    ax_a1.get_yticklabels()[-1].set_color(TXT_TOKENS["graded"])
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    plt.setp(ax_a3.get_yticklabels(), visible=False)

    ax_a3.text(
        43.4,
        5.05,
        f"All 7×4 runs:\n{n_basin_pass}/{n_basin_runs} basin gates pass",
        color=TXT_TOKENS["graded"],
        fontsize=FS_MIN,
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.22,
        bbox=text_halo(alpha=0.88, pad=0.55),
        zorder=8.0,
    )
    ax_a3.text(
        mean_none - 2.4,
        y_mean + scheme_meta["d0_0"]["dy"],
        f"{mean_none:.1f}%",
        color=TXT_TOKENS["crimson"],
        fontsize=FS_MIN,
        fontweight="bold",
        ha="right",
        va="center",
        bbox=text_halo(alpha=1.0, pad=0.40, facecolor="#EFF7F5"),
        zorder=8.0,
    )

    leg_handles = [
        Line2D(
            [0],
            [0],
            marker=scheme_meta[s]["marker"],
            linestyle="None",
            markerfacecolor=scheme_meta[s]["mfc"],
            markeredgecolor=scheme_meta[s]["mec"] if s == "d0_0" else scheme_meta[s]["mfc"],
            markeredgewidth=scheme_meta[s]["lw"] if s == "d0_0" else 0.5,
            markersize=5.2,
            label=scheme_meta[s]["label"],
        )
        for s in scheme_order
    ]
    fig.legend(
        handles=leg_handles,
        loc="center",
        bbox_to_anchor=(0.586, 0.460),
        ncol=4,
        frameon=False,
        fontsize=6.7,
        handletextpad=0.35,
        columnspacing=1.20,
        borderaxespad=0.0,
    )
    plabel(ax_a1, "a", x=-0.03, y=1.028, fontsize=9.5, ha="right")

    # =========================================================================
    # Lower Block (b): Yangtze 6-arm hard-gate matrix + 2 quantitative cols (Scheme A)
    # =========================================================================
    y_arms = np.array([0.0, 1.85, 2.85, 3.85, 4.85, 5.85], dtype=float)
    y_div = 0.68
    ylim_b = (6.46, -1.02)

    x_gates = np.arange(len(gate_specs), dtype=float)
    x_badge = float(len(gate_specs)) + 0.44
    card_w, card_h = 0.84, 0.74
    badge_w = 1.04

    for r_idx, (arm_key, _) in enumerate(arm_specs):
        yy = y_arms[r_idx]
        row = df_arms_raw.loc[arm_key]
        for c_idx, (col_key, _) in enumerate(gate_specs):
            ok = bool(row[col_key])
            card = FancyBboxPatch(
                (x_gates[c_idx] - card_w / 2.0, yy - card_h / 2.0),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor=FS1_PAL["pass_bg"] if ok else FS1_PAL["fail_bg"],
                edgecolor=FS1_PAL["pass_edge"] if ok else FS1_PAL["fail_edge"],
                linewidth=0.60,
                zorder=2.0,
            )
            ax_b1.add_patch(card)
            if ok:
                _draw_vector_check(ax_b1, x_gates[c_idx], yy, FS1_PAL["pass_fg"])
            else:
                _draw_vector_cross(ax_b1, x_gates[c_idx], yy, FS1_PAL["fail_fg"])

        all_ok = bool(row["all_gates_pass"])
        badge = FancyBboxPatch(
            (x_badge - badge_w / 2.0, yy - card_h / 2.0),
            badge_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=FS1_PAL["pass_fg"] if all_ok else FS1_PAL["fail_fg"],
            edgecolor="white",
            linewidth=0.65,
            zorder=2.5,
        )
        ax_b1.add_patch(badge)
        ax_b1.text(
            x_badge,
            yy,
            "PASS" if all_ok else "FAIL",
            color="white",
            fontsize=FS_MIN,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6.0,
        )

    ax_b1.plot([5.68, 5.68], [-0.46, y_arms[-1] + 0.44], color=C_CONNECTOR, lw=0.75, ls="-", zorder=1.0)
    ax_b1.axhline(y_div, color=C_CONNECTOR, lw=0.80, ls="--", zorder=1.0)

    ax_b1.text(-0.42, -0.54, "Original conditioning chain", fontsize=FS_MIN, style="italic", color=C_MUTED_TXT, ha="left", va="bottom", zorder=5.0)
    ax_b1.text(-0.42, 1.30, "Separate conditioning execution", fontsize=FS_MIN, style="italic", color=C_MUTED_TXT, ha="left", va="bottom", zorder=5.0)

    ax_b1.set_xlim(-0.52, x_badge + badge_w / 2.0 + 0.08)
    ax_b1.set_ylim(*ylim_b)
    ax_b1.set_yticks(y_arms)
    ax_b1.set_yticklabels([nm for _, nm in arm_specs], fontsize=6.7, color=C_TXT, linespacing=1.10)
    ax_b1.get_yticklabels()[0].set_fontweight("bold")
    ax_b1.get_yticklabels()[0].set_color(TXT_TOKENS["graded"])

    ax_b1.set_xticks(list(x_gates) + [x_badge])
    ax_b1.set_xticklabels([lbl for _, lbl in gate_specs] + ["All 6\ngates"], fontsize=FS_MIN, color=C_TXT, linespacing=1.10)
    ax_b1.get_xticklabels()[-1].set_fontweight("bold")
    ax_b1.xaxis.tick_top()
    ax_b1.tick_params(axis="x", length=0, pad=3.5)
    ax_b1.tick_params(axis="y", length=0, pad=4.0)
    for sp in ax_b1.spines.values():
        sp.set_visible(False)
    ax_b1.set_xlabel("Yangtze hard-gate verification", fontsize=7.4, color=C_TXT, labelpad=4.5)
    plabel(ax_b1, "b", x=-0.02, y=1.145, fontsize=9.5, ha="right")

    # ---- Resolved nodes ----
    _style_clean_axis(ax_b2)
    ax_b2.axhline(y_div, color=C_CONNECTOR, lw=0.80, ls="--", zorder=1.0)
    ax_b2.axvspan(410.5, float(res_threshold), facecolor=FS1_PAL["fail_bg"], alpha=0.50, zorder=0.0)
    ax_b2.axvline(float(res_threshold), color=C_REF, lw=0.95, ls="--", zorder=2.0)

    for xt in (414, 416, 418, 420):
        ax_b2.axvline(xt, color=C_GRID, lw=0.50, zorder=0.2)

    for r_idx, (arm_key, _) in enumerate(arm_specs):
        yy = y_arms[r_idx]
        row = df_arms_raw.loc[arm_key]
        val = int(row["resolved_nodes"])
        all_ok = bool(row["all_gates_pass"])
        node_ok = bool(row["resolved_ge_419"])
        col = FS1_PAL["graded"] if all_ok else (FS1_PAL["none"] if not node_ok else FS1_PAL["nonfocal"])

        ax_b2.axhline(yy, color="#F3F5F7", lw=0.45, zorder=0.1)
        ax_b2.plot([float(res_threshold), float(val)], [yy, yy], color=col, lw=1.60, zorder=3.0)
        ax_b2.scatter([float(val)], [yy], s=38 if (all_ok or not node_ok) else 30, color=col, edgecolors="white", linewidths=0.65, zorder=5.0)
        if not node_ok:
            ax_b2.text(
                float(val) - 0.55,
                yy,
                f"{val}",
                color=TXT_TOKENS["crimson"],
                fontsize=FS_MIN,
                fontweight="bold",
                ha="right",
                va="center",
                bbox=text_halo(alpha=1.0, pad=0.35, facecolor="#FDF5F6"),
                zorder=6.0,
            )

    ax_b2.text(
        float(res_threshold) - 0.35,
        -0.70,
        f"Gate ≥ {res_threshold}",
        color=C_MUTED_TXT,
        fontsize=FS_MIN,
        fontweight="bold",
        ha="right",
        va="center",
        bbox=text_halo(alpha=0.92, pad=0.45, facecolor="#FDF5F6"),
        zorder=7.0,
    )
    ax_b2.set_xlim(410.5, 421.4)
    ax_b2.set_xticks([414, 416, 418, 420])
    ax_b2.set_xlabel("Resolved nodes", fontsize=7.4, color=C_TXT, labelpad=3.8)
    plt.setp(ax_b2.get_yticklabels(), visible=False)

    # ---- Max non-sea sink (log10) ----
    _style_clean_axis(ax_b3)
    ax_b3.axhline(y_div, color=C_CONNECTOR, lw=0.80, ls="--", zorder=1.0)
    ax_b3.set_xscale("log")
    for xt in (1e4, 1e5, 1e6, 1e7, 1e8):
        ax_b3.axvline(xt, color=C_GRID, lw=0.50, zorder=0.2)
    ax_b3.axvline(base_sink, color=C_REF, lw=0.85, ls=":", zorder=1.5)

    for r_idx, (arm_key, _) in enumerate(arm_specs):
        yy = y_arms[r_idx]
        row = df_arms_raw.loc[arm_key]
        val = float(row["max_non_ocean_terminal_acc"])
        all_ok = bool(row["all_gates_pass"])
        sink_ok = bool(row["no_high_acc_non_ocean_sink"])
        col = FS1_PAL["graded"] if all_ok else (FS1_PAL["none"] if not sink_ok else FS1_PAL["nonfocal"])

        ax_b3.axhline(yy, color="#F3F5F7", lw=0.45, zorder=0.1)
        ax_b3.plot([base_sink, val], [yy, yy], color=col, lw=1.50, zorder=3.0)
        ax_b3.scatter([val], [yy], s=38 if (all_ok or not sink_ok) else 30, color=col, edgecolors="white", linewidths=0.65, zorder=5.0)

    ax_b3.text(
        base_sink * 1.25,
        -0.70,
        f"Base {base_sink / 1e4:.1f}×10{'4'.translate(SUP_DIGITS)}",
        color=C_MUTED_TXT,
        fontsize=FS_MIN,
        ha="left",
        va="center",
        bbox=text_halo(alpha=0.90, pad=0.45),
        zorder=7.0,
    )
    ax_b3.text(
        1.75e6,
        4.35,
        f"~{jump_mean:,.0f}× surge\n({sink_fail_min / 1e7:.1f}–{sink_fail_max / 1e7:.1f}×10{'7'.translate(SUP_DIGITS)})",
        color=TXT_TOKENS["crimson"],
        fontsize=FS_MIN,
        fontweight="bold",
        ha="center",
        va="center",
        linespacing=1.22,
        bbox=text_halo(alpha=0.90, pad=0.50),
        zorder=8.0,
    )

    ax_b3.set_xlim(1.0e4, 1.4e8)
    ax_b3.xaxis.set_major_locator(FixedLocator([1e4, 1e6, 1e8]))
    ax_b3.xaxis.set_major_formatter(FuncFormatter(_fmt_pow10_unicode))
    ax_b3.tick_params(axis="x", which="minor", length=0)
    ax_b3.set_xlabel("Max non-sea sink (cells)", fontsize=7.4, color=C_TXT, labelpad=3.8)
    plt.setp(ax_b3.get_yticklabels(), visible=False)

    print(
        f"[FS1 {STYLE_MODE}] 7x4 gates={n_basin_pass}/{n_basin_runs}, "
        f"wide_dodge_dy=+-0.275/+-0.092, sink_jump=~{jump_mean:.0f}x"
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="FS1_burning_schemes")
    ap.add_argument("--pdf-name", type=str, default="FigureS1")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
