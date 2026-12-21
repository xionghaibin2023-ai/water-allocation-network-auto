# -*- coding: utf-8 -*-
"""FS4 (sea definitions) and FS5 (endorheic terminal rule) in monotonic SI order.

Figures generated:
  - FS4 (FS4_sea_definitions.png / FigureS4.pdf): sea-mask definition criteria comparison.
  - FS5 (FS5_endorheic_rule.png / FigureS5.pdf): outlet-area ratio shift across endorheic
    terminal rules.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fig_style_v4  # noqa: E402
from fig_style_v4 import (  # noqa: E402
    C_BAND,
    C_CONNECTOR,
    C_HS,
    C_HS_TXT,
    C_MUTED_TXT,
    C_REF,
    C_TXT,
    C_W_AMBER,
    C_W_NEUTRAL,
    C_W_PRIMARY,
    EN,
    FS_MIN,
    OUT,
    PDF_OUT,
    PREV,
    RES_ESTUARY,
    RES_EXT15,
    STYLE_MODE,
    TXT_TOKENS,
    VAL_RULES,
    W2,
    W_MID,
    apply_grid,
    plabel,
    rd,
    save_fig,
    text_halo,
)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

C_SEA_BAND = "#DCE8F0"
assert fig_style_v4.FS_MIN >= 6.5


def fs4_sea_definitions() -> None:
    s = rd(VAL_RULES / "sea_definition_criteria.csv").set_index("sea_definition")
    n_basins = int(s["evaluated_basins"].iloc[0])
    n_gauges = int(s["holdout_gauges"].iloc[0])
    assert n_basins == 28 and n_gauges == 1891

    defs = [
        ("S0_edge", "Window boundary", "Window\nboundary", C_W_NEUTRAL, C_MUTED_TXT, False),
        ("S1_ocean_anchor", "Ocean anchor", "Ocean\nanchor", C_HS, C_HS_TXT, False),
        ("S2_coastline", "Coastline (adopted)", "Coastline", C_W_PRIMARY, TXT_TOKENS["sea"], True),
    ]
    criteria = [
        ("basins_all_gates_pass", "Pass all gates"),
        ("basins_buffer_invariant", "Buffer invariant\n(30–100 km)"),
        ("basins_outlet_area_within_2pct", "Outlet area\nwithin ±2%"),
    ]
    vals_by_def: dict[str, list[int]] = {}
    holdout_pcts: list[float] = []
    for key, _, _, _, _, _ in defs:
        vals_by_def[key] = [int(s.loc[key, col_name]) for col_name, _ in criteria]
        holdout_pcts.append(100.0 * float(s.loc[key, "holdout_28basins_le_10pct_frac"]))

    assert vals_by_def["S2_coastline"] == [28, 28, 25]
    assert vals_by_def["S0_edge"] == [28, 27, 23]
    assert vals_by_def["S1_ocean_anchor"] == [28, 27, 23]

    fig = plt.figure(figsize=(W2, 2.92))
    gs = fig.add_gridspec(1, 2, left=0.128, right=0.990, top=0.888, bottom=0.228, width_ratios=[1.55, 1.0], wspace=0.23)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])

    apply_grid(a, axis="x", zorder=0.0)
    y_rows = np.array([2.0, 1.0, 0.0])
    for yy in y_rows:
        a.axhspan(yy - 0.32, yy + 0.32, facecolor=C_BAND, alpha=0.45, edgecolor="none", zorder=0.2)
    a.axvline(n_basins, color=C_REF, ls="--", lw=0.85, zorder=1.0)

    for idx, yy in enumerate(y_rows):
        v_edge = vals_by_def["S0_edge"][idx]
        v_ocean = vals_by_def["S1_ocean_anchor"][idx]
        v_coast = vals_by_def["S2_coastline"][idx]
        v_min = min(v_edge, v_ocean, v_coast)
        if v_coast > v_edge:
            a.plot([v_min, v_coast], [yy, yy], color=C_W_PRIMARY, lw=1.55, alpha=0.55, solid_capstyle="round", zorder=2.2)
            a.scatter([v_edge], [yy - 0.095], s=44, marker="o", facecolor="white", edgecolor=C_W_NEUTRAL, linewidths=1.30, zorder=3.6)
            a.scatter([v_ocean], [yy + 0.095], s=40, marker="s", facecolor=C_HS, edgecolor="white", linewidths=0.65, zorder=3.8)
            a.scatter([v_coast], [yy], s=66, marker="o", facecolor=C_W_PRIMARY, edgecolor="white", linewidths=0.85, zorder=4.6)
            a.text(v_coast + 0.28, yy, f"+{v_coast - v_min}", ha="left", va="center", fontsize=FS_MIN,
                   fontweight="bold", color=TXT_TOKENS["sea"], bbox=text_halo(alpha=0.86, pad=0.35), zorder=5.0)
        else:
            a.scatter([v_edge], [yy - 0.15], s=44, marker="o", facecolor="white", edgecolor=C_W_NEUTRAL, linewidths=1.30, zorder=3.6)
            a.scatter([v_ocean], [yy], s=40, marker="s", facecolor=C_HS, edgecolor="white", linewidths=0.65, zorder=3.8)
            a.scatter([v_coast], [yy + 0.15], s=66, marker="o", facecolor=C_W_PRIMARY, edgecolor="white", linewidths=0.85, zorder=4.6)
            a.text(v_coast + 0.28, yy, "All equal", ha="left", va="center", fontsize=FS_MIN,
                   fontweight="bold", color=TXT_TOKENS["sea"], bbox=text_halo(alpha=0.86, pad=0.35), zorder=5.0)

    a.set_yticks(y_rows)
    a.set_yticklabels([c[1] for c in criteria], fontsize=FS_MIN)
    a.set_xlim(21.6, 29.7)
    a.set_xticks([22, 23, 24, 25, 26, 27, 28])
    a.set_ylim(-0.52, 2.55)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Number of basins", fontsize=7.5)

    leg_handles = [
        Line2D([0], [0], color="w", marker="o", mfc="white", mec=C_W_NEUTRAL, mew=1.30, ms=5.4, label="Window boundary"),
        Line2D([0], [0], color="w", marker="s", mfc=C_HS, mec="white", mew=0.65, ms=5.4, label="Ocean anchor"),
        Line2D([0], [0], color="w", marker="o", mfc=C_W_PRIMARY, mec="white", mew=0.80, ms=6.2, label="Coastline (adopted)"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=3, frameon=False,
        fontsize=FS_MIN, handlelength=1.10, handletextpad=0.38, columnspacing=1.55, borderpad=0.0,
    )
    plabel(a, "a", x=-0.025, y=1.055, ha="right")

    apply_grid(b, axis="y", zorder=0.0)
    xb = np.arange(len(defs), dtype=float)
    b.axhline(holdout_pcts[0], color=C_REF, ls="--", lw=0.80, zorder=1.5)
    b_styles = [
        dict(marker="o", s=54, facecolor="white", edgecolor=C_W_NEUTRAL, linewidths=1.35),
        dict(marker="s", s=52, facecolor=C_HS, edgecolor="white", linewidths=0.75),
        dict(marker="o", s=78, facecolor=C_W_PRIMARY, edgecolor="white", linewidths=0.90),
    ]
    for i, ((_, _, _, _, txt_col, is_hero), val, sty) in enumerate(zip(defs, holdout_pcts, b_styles)):
        b.scatter([xb[i]], [val], zorder=4.2, **sty)
        b.text(xb[i], val + 0.45, f"{val:.2f}%", ha="center", va="bottom", fontsize=FS_MIN,
               fontweight="bold" if is_hero else "normal", color=txt_col if is_hero else C_TXT, zorder=5.0)

    b.set_xlim(-0.55, 2.55)
    b.set_xticks(xb)
    b.set_xticklabels([d[2] for d in defs], fontsize=FS_MIN)
    for tick_lbl, (_, _, _, _, txt_col, is_hero) in zip(b.get_xticklabels(), defs):
        if is_hero:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(txt_col)
    b.set_ylim(66.0, 74.0)
    b.set_yticks([66, 68, 70, 72, 74])
    b.tick_params(axis="y", labelsize=FS_MIN)
    b.set_ylabel("Gauges with area error ≤10% (%)", fontsize=7.5)
    plabel(b, "b", x=-0.025, y=1.055, ha="right")

    print(f"[FS4 {STYLE_MODE}] Window boundary legend applied.")
    save_fig(fig, stem="FS4_sea_definitions", pdf_name="FigureS4", out_dir=OUT, pdf_dir=PDF_OUT, prev_dir=PREV)


def fs5_endorheic_rule() -> None:
    nb = rd(RES_EXT15 / "results" / "endorheic_rule_comparison.csv").copy()
    nb["old"] = nb["old_outlet_area_ratio"].astype(float)
    nb["new"] = nb["new_outlet_area_ratio"].astype(float)
    nb["en"] = nb["basin"].map(EN)
    ch = nb[((nb["old"] - nb["new"]).abs() > 0.004) & (nb["en"] != "Sacramento–San Joaquin")].copy()
    assert len(ch) == 15 and not ch["en"].isna().any()
    ch = ch.sort_values("old").reset_index(drop=True)

    cur_df = rd(RES_ESTUARY / "results" / "endo_trigger_comparison.csv").copy()
    cur_df["en"] = cur_df["basin"].map(EN)
    cur_df = cur_df.set_index("en")
    cur_df = cur_df[cur_df["new_endo_added_sinks"] > 0]
    assert [nm for nm in ch["en"] if nm in cur_df.index] == ["Ob"]
    ob_cur = float(cur_df.loc["Ob", "new_outlet_area_ratio"])

    ob_idx = int(ch.index[ch["en"] == "Ob"][0])
    ob_old, ob_new = float(ch.loc[ob_idx, "old"]), float(ch.loc[ob_idx, "new"])
    md_idx = int(ch.index[ch["en"] == "Murray–Darling"][0])
    md_old = float(ch.loc[md_idx, "old"])
    rg_idx = int(ch.index[ch["en"] == "Rio Grande"][0])
    rg_old = float(ch.loc[rg_idx, "old"])
    assert abs(ob_new - 1.238) < 0.002 and abs(ob_cur - 1.010) < 0.002

    y = np.arange(len(ch), dtype=float)
    fig, ax = plt.subplots(figsize=(W_MID * 1.18, 3.60))
    fig.subplots_adjust(left=0.205, right=0.975, top=0.945, bottom=0.145)

    apply_grid(ax, axis="x", zorder=0.0)
    ax.axvspan(0.98, 1.02, facecolor=C_SEA_BAND, alpha=0.55, edgecolor="none", zorder=0.5)
    ax.axvline(1.00, color=C_REF, ls="--", lw=0.80, zorder=1.0)
    ax.text(1.00, len(ch) - 0.12, "±2%", ha="center", va="bottom", fontsize=FS_MIN, color=C_MUTED_TXT,
            bbox=text_halo(alpha=0.88, pad=0.5), zorder=5.0)

    for yy, o, n_ in zip(y, ch["old"], ch["new"]):
        if abs(o - n_) >= 0.032:
            ax.annotate("", xy=(n_, yy), xytext=(o, yy),
                        arrowprops=dict(arrowstyle="-|>", color=C_CONNECTOR, lw=1.15, mutation_scale=7.5, shrinkA=3.5, shrinkB=4.0), zorder=2.0)
        else:
            ax.plot([o, n_], [yy, yy], color=C_CONNECTOR, lw=1.15, zorder=2.0)

    ax.scatter(ch["old"], y, facecolor="white", edgecolor=C_W_NEUTRAL, linewidths=1.20, s=32, marker="o", zorder=3.2, label="Initial filling rule")
    ax.scatter(ch["new"], y, facecolor=C_W_AMBER, edgecolor="white", linewidths=0.60, s=35, marker="o", zorder=3.8, label="Primary endorheic rule")

    ax.annotate("", xy=(ob_cur, ob_idx), xytext=(ob_new, ob_idx),
                arrowprops=dict(arrowstyle="-|>", color=C_W_PRIMARY, lw=1.40, mutation_scale=8.5, shrinkA=4.2, shrinkB=5.0), zorder=3.5)
    ax.scatter([ob_cur], [ob_idx], marker="D", facecolor="white", edgecolor=C_W_PRIMARY, linewidths=1.50, s=50, zorder=5.0,
               label="Adopted coastline and nested sinks")

    ax.text(rg_old + 0.018, rg_idx, f"{rg_old:.3f}", ha="left", va="center", fontsize=FS_MIN, color=C_MUTED_TXT, zorder=5.0)
    ax.text(md_old + 0.018, md_idx, f"{md_old:.3f}", ha="left", va="center", fontsize=FS_MIN, color=C_TXT, zorder=5.0)
    ax.text(ob_old + 0.018, ob_idx, f"{ob_new:.3f}", ha="left", va="center", fontsize=FS_MIN, fontweight="bold", color=TXT_TOKENS["amber"], zorder=5.0)
    ax.text(ob_old + 0.065, ob_idx, f"→ {ob_cur:.3f}", ha="left", va="center", fontsize=FS_MIN, fontweight="bold", color=TXT_TOKENS["sea"], zorder=5.0)

    ax.set_yticks(y)
    ax.set_yticklabels(ch["en"], fontsize=FS_MIN)
    for tick_lbl, en_nm in zip(ax.get_yticklabels(), ch["en"]):
        if en_nm == "Ob":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TXT_TOKENS["sea"])

    ax.set_xlim(0.90, 1.88)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ax.set_ylim(-0.75, len(ch) - 0.10)
    ax.tick_params(axis="x", labelsize=FS_MIN)
    ax.set_xlabel("Outlet area ratio", fontsize=7.5)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), fontsize=FS_MIN, handletextpad=0.45, labelspacing=0.45, borderpad=0.35)

    print(f"[FS5 {STYLE_MODE}] Primary endorheic rule legend applied.")
    save_fig(fig, stem="FS5_endorheic_rule", pdf_name="FigureS5", out_dir=OUT, pdf_dir=PDF_OUT, prev_dir=PREV)


def main() -> int:
    fs4_sea_definitions()
    fs5_endorheic_rule()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
