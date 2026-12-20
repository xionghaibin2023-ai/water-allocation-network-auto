# -*- coding: utf-8 -*-
"""FS3 Tier-B redraw: 16 least-cost mapping settings in Yangtze (Upgraded Scheme A Lock 5 paired with F6).

Key upgrades over v6 (`20261217_v6`):
  1. 100% unified Scheme A Lock 5 palette matching Figure 6:
       - First arrival (1 km):       #1B4965 deep ocean blue dashed reference
       - Rivers + dams (8 rows):     #C95B2B warm terracotta-amber (main row highlight #FDF3EE;
                                     other 7 rows soft terracotta #E3A98F)
       - All retained nodes (8 rows): unified cool slate family (#4D5C6A emphasized default row,
                                     #7B8C9C markers, #BCC7D1 receding stems/bars) — eliminating the
                                     old two-hue dusty-pink vs cool-gray inconsistency and navy clash!
  2. Preserves 100% of upstream R11 assertions (`219 / 118 / 170 / 69 / 297`, gaps `-160..-49`),
     shared-Y two-column architecture, and compact ~9 pt bottom legend spacing.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_tierb_eval import (
    C_MUTED_TXT,
    C_TXT,
    FS_MIN,
    LOCK5,
    OUT,
    PDF_OUT,
    PREV,
    R11,
    STYLE_MODE,
    TXT_TOKENS,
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


def _format_cost_label(row: pd.Series) -> str:
    """Build clean publication English setting description with zero internal codes."""
    if row["候选集"] == "Z-nodes":
        cand = "All nodes"
    else:
        thr = float(row["河道阈值km2"])
        exp = int(round(math.log10(thr)))
        assert exp in (3, 4, 5), f"Unexpected river threshold: {thr}"
        sup = {3: "³", 4: "⁴", 5: "⁵"}[exp]
        cand = f"Rivers ≥10{sup} km² + dams"

    k_val = int(row["k"])
    res_m = int(row["分辨率m"])
    res_str = f"{res_m // 1000} km" if (res_m >= 1000 and res_m % 1000 == 0) else f"{res_m} m"
    unit_suffix = "; area in m²" if str(row["U单位"]) == "m2" else ""
    label = f"{cand}; k = {k_val:,}; {res_str}{unit_suffix}"
    assert "Z-orig" not in label and "Z-nodes" not in label and "k=" not in label
    return label


def build_figure() -> plt.Figure:
    g = rd(R11 / "成本映射设置网格.csv")
    g = g[g["计入16种设置"] == "是"].copy()
    assert len(g) == 16
    g = g.sort_values(["主份额一致单元数", "候选集"], ascending=[True, True]).reset_index(drop=True)

    n_units = int(g["可对照单元数"].iloc[0])
    assert n_units == 297 and (g["可对照单元数"] == n_units).all()

    fa_1km_rows = g[g["分辨率m"] == 1000]["同分辨率首达一致数"].unique()
    assert len(fa_1km_rows) == 1
    fa_1km = int(fa_1km_rows[0])
    fa_pct = 100.0 * fa_1km / n_units
    assert fa_1km == 219

    is_main = (
        (g["候选集"] == "Z-orig")
        & (g["河道阈值km2"] == 10000)
        & (g["k"] == 10000)
        & (g["分辨率m"] == 1000)
        & (g["U单位"] == "km2")
    )
    is_allnodes_def = (
        (g["候选集"] == "Z-nodes")
        & (g["k"] == 10000)
        & (g["分辨率m"] == 1000)
        & (g["U单位"] == "km2")
    )
    assert int(is_main.sum()) == 1 and int(is_allnodes_def.sum()) == 1
    main_idx = int(g.index[is_main][0])
    allnodes_idx = int(g.index[is_allnodes_def][0])
    main_val = int(g.loc[main_idx, "主份额一致单元数"])
    allnodes_val = int(g.loc[allnodes_idx, "主份额一致单元数"])

    vals = g["主份额一致单元数"].to_numpy(dtype=int)
    gaps = vals - fa_1km
    vmin, vmax = int(vals.min()), int(vals.max())
    gmin, gmax = int(gaps.min()), int(gaps.max())
    assert main_val == 118 and allnodes_val == 69 and vmin == 59 and vmax == 170
    assert gmin == -160 and gmax == -49

    labels = [_format_cost_label(r) for _, r in g.iterrows()]
    y = np.arange(len(g), dtype=float)

    c_first = LOCK5["first"]
    c_lc = LOCK5["lc"]
    c_lc_soft = LOCK5["lc_soft"]
    c_row_bg = LOCK5["lc_row_bg"]
    c_lcn = LOCK5["lcn"]
    c_lcn_emph = LOCK5["lcn_emph"]
    c_lcn_soft = LOCK5["lcn_soft"]

    fig = plt.figure(figsize=(W2, 4.78))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.375,
        right=0.985,
        top=0.933,
        bottom=0.162,
        width_ratios=[2.12, 1.00],
        wspace=0.065,
    )
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], sharey=a)

    # =========================================================================
    # Panel (a): Horizontal ascending lollipop (Unified Scheme A Lock 5)
    # =========================================================================
    apply_grid(a, axis="x", zorder=0.0)
    a.axhspan(main_idx - 0.42, main_idx + 0.42, facecolor=c_row_bg, edgecolor="none", zorder=0.4)
    a.axhspan(allnodes_idx - 0.42, allnodes_idx + 0.42, facecolor="#F2F5F8", edgecolor="none", zorder=0.4)
    a.axvline(fa_1km, color=c_first, ls="--", lw=1.35, zorder=2.2)

    for i, (yy, v, cand) in enumerate(zip(y, vals, g["候选集"])):
        if i == main_idx:
            a.plot([0, v], [yy, yy], color=c_lc, lw=2.25, solid_capstyle="round", zorder=3.5)
            a.scatter([v], [yy], s=52, marker="o", facecolor=c_lc, edgecolor="white", linewidths=0.85, zorder=5.0)
            a.text(
                v + 4.5,
                yy,
                f"{v} (main)",
                va="center",
                ha="left",
                fontsize=FS_MIN,
                fontweight="bold",
                color=TXT_TOKENS["lc"],
                zorder=5.0,
            )
        elif i == allnodes_idx:
            a.plot([0, v], [yy, yy], color=c_lcn_emph, lw=1.85, solid_capstyle="round", zorder=3.5)
            a.scatter([v], [yy], s=44, marker="s", facecolor=c_lcn_emph, edgecolor="white", linewidths=0.80, zorder=5.0)
            a.text(
                v + 4.5,
                yy,
                f"{v} (all-nodes)",
                va="center",
                ha="left",
                fontsize=FS_MIN,
                fontweight="bold",
                color=TXT_TOKENS["lcn"],
                zorder=5.0,
            )
        elif cand == "Z-orig":
            a.plot([0, v], [yy, yy], color=c_lc_soft, lw=1.30, solid_capstyle="round", zorder=3.0)
            a.scatter([v], [yy], s=30, marker="o", facecolor=c_lc, edgecolor="white", linewidths=0.60, alpha=0.82, zorder=4.0)
            a.text(v + 4.5, yy, f"{v}", va="center", ha="left", fontsize=FS_MIN, color=C_TXT, zorder=5.0)
        else:
            a.plot([0, v], [yy, yy], color=c_lcn_soft, lw=1.20, solid_capstyle="round", zorder=3.0)
            a.scatter([v], [yy], s=28, marker="s", facecolor=c_lcn, edgecolor="white", linewidths=0.55, alpha=0.92, zorder=4.0)
            a.text(v + 4.5, yy, f"{v}", va="center", ha="left", fontsize=FS_MIN, color=C_MUTED_TXT, zorder=5.0)

    a.annotate(
        f"First arrival (1 km):\n{fa_1km} units",
        xy=(fa_1km, 1.75),
        xytext=(fa_1km - 10.0, 1.75),
        ha="right",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=TXT_TOKENS["first"],
        linespacing=1.22,
        bbox=text_halo(alpha=0.90, pad=0.55),
        arrowprops=dict(arrowstyle="-|>", color=c_first, lw=0.90, mutation_scale=6.8, shrinkA=2, shrinkB=2),
        zorder=5.5,
    )
    a.text(
        fa_1km - 6.0,
        5.8,
        f"16 settings:\n{vmin}–{vmax} units",
        ha="right",
        va="center",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        linespacing=1.24,
        bbox=text_halo(alpha=0.88, pad=0.55),
        zorder=5.0,
    )

    a.set_yticks(y)
    a.set_yticklabels(labels, fontsize=FS_MIN)
    for i, tick_lbl in enumerate(a.get_yticklabels()):
        if i == main_idx:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TXT_TOKENS["lc"])
        elif i == allnodes_idx:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TXT_TOKENS["lcn"])

    a.set_xlim(0, 240)
    a.set_xticks([0, 50, 100, 150, 200])
    a.set_ylim(-0.70, len(g) - 0.30)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Agreeing units", fontsize=7.5)

    leg_handles = [
        Line2D([0], [0], color="w", marker="o", mfc=c_lc, mec="white", ms=5.6, label="Rivers + dams"),
        Line2D([0], [0], color="w", marker="s", mfc=c_lcn_emph, mec="white", mew=0.65, ms=5.2, label="All retained nodes"),
        Line2D([0], [0], color=c_first, ls="--", lw=1.35, label="First arrival (1 km)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.66, 0.012),
        ncol=3,
        frameon=False,
        fontsize=FS_MIN,
        handlelength=1.45,
        handletextpad=0.40,
        columnspacing=1.35,
        borderpad=0.0,
    )
    plabel(a, "a", x=-0.03, y=1.020, ha="right")

    # =========================================================================
    # Panel (b): Shared-Y horizontal gap below first arrival (strictly same 2 hue families!)
    # =========================================================================
    apply_grid(b, axis="x", zorder=0.0)
    b.axhspan(main_idx - 0.42, main_idx + 0.42, facecolor=c_row_bg, edgecolor="none", zorder=0.4)
    b.axhspan(allnodes_idx - 0.42, allnodes_idx + 0.42, facecolor="#F2F5F8", edgecolor="none", zorder=0.4)
    b.spines["left"].set_visible(False)
    b.spines["right"].set_visible(True)
    b.spines["right"].set_color(c_first)
    b.spines["right"].set_linewidth(1.10)
    b.tick_params(axis="y", left=False, labelleft=False)

    bar_h = 0.56
    for i, (yy, gp, cand) in enumerate(zip(y, gaps, g["候选集"])):
        if i == main_idx:
            fc, ec, lw_b, tc, fw = c_lc, "white", 0.50, TXT_TOKENS["lc"], "bold"
        elif i == allnodes_idx:
            fc, ec, lw_b, tc, fw = c_lcn_emph, "white", 0.50, TXT_TOKENS["lcn"], "bold"
        elif cand == "Z-orig":
            fc, ec, lw_b, tc, fw = c_lc_soft, "white", 0.45, C_TXT, "normal"
        else:
            fc, ec, lw_b, tc, fw = c_lcn_soft, "white", 0.45, C_MUTED_TXT, "normal"

        b.barh(yy, gp, height=bar_h, color=fc, edgecolor=ec, linewidth=lw_b, zorder=3.2)
        b.text(
            gp - 4.5,
            yy,
            f"−{abs(gp)}",
            va="center",
            ha="right",
            fontsize=FS_MIN,
            fontweight=fw,
            color=tc,
            zorder=5.0,
        )

    b.set_xlim(-208, 0)
    b.set_xticks([-150, -100, -50, 0])
    b.set_xticklabels(["−150", "−100", "−50", "0"], fontsize=FS_MIN)
    b.tick_params(axis="x", labelsize=FS_MIN)
    b.set_xlabel("Gap below first arrival\n(units)", fontsize=7.5)
    plabel(b, "b", x=0.02, y=1.020, ha="left")

    print(
        f"[FS3 {STYLE_MODE}] range={vmin}-{vmax}, gaps={gmin}..{gmax}, "
        f"main={main_val}, all_nodes={allnodes_val}, first_arrival_1km={fa_1km} ({fa_pct:.1f}%)"
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="FS3_cost_settings")
    ap.add_argument("--pdf-name", type=str, default="FigureS3")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
