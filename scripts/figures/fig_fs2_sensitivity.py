# -*- coding: utf-8 -*-
"""FS2 Tier-B redraw: Manual-step replacement & merging parameter sensitivity (Scheme A + clean x=1 anchor).

Key upgrades over v6 (`20261217_v6`):
  1. Eliminates the shared-default symbol occlusion at `(x = 1, 98.3%)`:
       - Each of the 3 parameter curves plots its own distinct marker ONLY on perturbed settings
         (`x != 1.0`), so no opaque hollow triangle buries the other two curves at `x = 1`;
       - Renders ONE dedicated shared `Default baseline (all 3, x = 1)` bullseye-diamond anchor at
         `(1.0, 98.3%)` clearly explained in the compact 2-column bottom legend.
  2. Eliminates the paper-orphan purple (`#7B3F8C`), harmonizing all colors to Scheme A:
       - Panel (a): Rewritten as parameters `#1B4965`, Replaced by new rules `#4A7FA4`,
                    Remain manual `#A62639`.
       - Panel (b): Outlet-chain `#1B4965 (●)`, Area-increment `#D97228 (■)`,
                    Cross-type merging `#2A8C82 (▲, dashed)`, Over-merge alert `#A62639`.
  3. Preserves 100% of upstream R2 assertions (`36 = 21 + 13 + 2`, default `98.3%`,
     over-merge `99.03% at tolerance = 0.25`).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_tierb_eval import (
    C_BAND,
    C_MUTED_TXT,
    C_REF,
    C_TXT,
    FS2_PAL,
    FS_MIN,
    OUT,
    PDF_OUT,
    PREV,
    R2,
    STYLE_MODE,
    TXT_TOKENS,
    W2,
    apply_grid,
    np,
    plabel,
    plt,
    rd,
    save_fig,
    text_halo,
)
from matplotlib.lines import Line2D


def _parse_merging_sensitivity() -> tuple[tuple[list[float], list[float]], ...]:
    txt = (R2 / "5_结果/自动规则说明.md").read_text(encoding="utf-8")

    def grab(sym: str) -> tuple[list[float], list[float]]:
        m = re.search(rf"- {sym} = ([^→]+)→ ([^；;\n]+)", txt)
        assert m is not None, f"Could not parse sensitivity for {sym}"
        xs = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(1))]
        ys = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(2))]
        assert len(xs) == len(ys) and len(xs) >= 3, (sym, xs, ys)
        return xs, ys

    return grab("f"), grab("ε₀"), grab("D_cross")


def build_figure() -> plt.Figure:
    inv = rd(R2 / "5_结果/人工环节盘点表.csv")
    cnt = inv["分类"].value_counts()
    n_tot = int(len(inv))
    (fx, fy), (ex, ey), (dx, dy) = _parse_merging_sensitivity()

    rows_a = [
        ("可直接参数化", "Rewritten as\nparameters", FS2_PAL["param"], TXT_TOKENS["first"], True),
        ("需要新规则", "Replaced by\nnew rules", FS2_PAL["rules"], C_TXT, False),
        ("只能保留为人工", "Remain\nmanual", FS2_PAL["manual"], TXT_TOKENS["crimson"], True),
    ]
    counts_a = [int(cnt.get(k, 0)) for k, _, _, _, _ in rows_a]
    assert sum(counts_a) == n_tot and n_tot == 36
    assert counts_a == [21, 13, 2]

    def_f = fy[fx.index(0.095)]
    def_e = ey[ex.index(0.05)]
    def_d = dy[dx.index(5.0)]
    assert def_f == def_e == def_d
    def_agree = def_f
    over_x, over_y = ex[-1], ey[-1]
    assert abs(over_x - 0.25) < 1e-9 and abs(over_y - 99.03) < 0.01
    assert max(max(fy), max(ey), max(dy)) <= 100.0

    # Sleeker canvas (190.0 x 90.9 mm) with clean 2-column bottom legend under Panel (b)
    fig = plt.figure(figsize=(W2, 3.58))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.105,
        right=0.988,
        top=0.905,
        bottom=0.295,
        width_ratios=[1.00, 1.50],
        wspace=0.28,
    )
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])

    # =========================================================================
    # Panel (a): Zero-baseline manual-step classification bars (Scheme A)
    # =========================================================================
    y_a = np.arange(len(rows_a), dtype=float)[::-1]
    bar_h = 0.50
    x_lim_a = n_tot * 1.18
    a.set_xlim(0, x_lim_a)
    a.set_ylim(-0.58, len(rows_a) - 0.18)

    for yy, ((_, nm, col, txt_col, is_emph), v) in zip(y_a, zip(rows_a, counts_a)):
        a.barh(yy, n_tot, color=C_BAND, height=bar_h, edgecolor="none", zorder=1.0)
        a.barh(yy, v, color=col, height=bar_h, edgecolor="none", zorder=3.0)
        a.text(
            n_tot + 1.2,
            yy,
            f"{v}",
            va="center",
            ha="left",
            fontsize=FS_MIN,
            fontweight="bold" if is_emph else "normal",
            color=txt_col,
            zorder=4.0,
        )

    a.plot([n_tot, n_tot], [-0.38, len(rows_a) - 0.62], color=C_REF, ls="--", lw=0.80, zorder=2.0)

    a.set_yticks(y_a)
    a.set_yticklabels([r[1] for r in rows_a], fontsize=FS_MIN)
    for tick_lbl, (_, _, _, txt_col, is_emph) in zip(a.get_yticklabels(), rows_a):
        if is_emph:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(txt_col)
    a.set_xticks([0, 12, 24, 36])
    a.spines["bottom"].set_bounds(0, n_tot)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Manual or basin-specific steps", fontsize=7.5, labelpad=4)
    a.xaxis.set_label_coords(0.5 * n_tot / x_lim_a, -0.130)
    plabel(a, "a", x=-0.025, y=1.048, ha="right")

    # =========================================================================
    # Panel (b): 3-parameter sensitivity with dedicated shared x=1 anchor (zero occlusion!)
    # =========================================================================
    apply_grid(b, axis="y", zorder=0.0)

    b.plot([1.0, 1.0], [95.0, def_agree], color=C_REF, ls="--", lw=0.85, alpha=0.85, zorder=1.2)
    b.plot([0.17, 1.0], [def_agree, def_agree], color=C_REF, ls="--", lw=0.80, alpha=0.80, zorder=1.2)
    b.axhline(99.0, color=C_MUTED_TXT, ls=":", lw=0.95, zorder=1.5)

    b.text(
        0.19,
        99.13,
        "99% target",
        ha="left",
        va="bottom",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        bbox=text_halo(alpha=0.90, pad=0.50),
        zorder=4.5,
    )
    b.text(
        0.19,
        def_agree + 0.12,
        f"Default: {def_agree:.1f}%",
        ha="left",
        va="bottom",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        bbox=text_halo(alpha=0.90, pad=0.50),
        zorder=4.5,
    )

    rx_f = np.array(fx, dtype=float) / 0.095
    rx_e = np.array(ex, dtype=float) / 0.05
    rx_d = np.array(dx, dtype=float) / 5.0

    # Continuous lines across all points; per-series markers STRICTLY at perturbed points (x != 1.0)
    series_cfg = [
        (rx_f, np.array(fy), FS2_PAL["param"], "-", 1.75, "o", 32, FS2_PAL["param"], "white", 0.65, 4.2),
        (rx_e, np.array(ey), FS2_PAL["tol"], "-", 1.65, "s", 28, FS2_PAL["tol"], "white", 0.65, 4.0),
        (rx_d, np.array(dy), FS2_PAL["cross"], "--", 1.55, "^", 32, "white", FS2_PAL["cross"], 1.15, 4.5),
    ]
    for rx, ry, col, ls, lw, mk, sz, mfc, mec, mew, zo in series_cfg:
        b.plot(rx, ry, color=col, ls=ls, lw=lw, zorder=zo - 0.5)
        pert = np.abs(rx - 1.0) > 1e-6
        b.scatter(rx[pert], ry[pert], s=sz, marker=mk, facecolor=mfc, edgecolor=mec, linewidths=mew, zorder=zo)

    # Dedicated shared Default baseline anchor at (1.0, 98.3%) — 1:1 identical to legend diamond!
    b.scatter(
        [1.0],
        [def_agree],
        s=48,
        marker="D",
        facecolor="white",
        edgecolor=FS2_PAL["default_anchor"],
        linewidths=1.50,
        zorder=5.4,
    )

    # Over-merge alert ring & callout
    rx_over = over_x / 0.05
    b.scatter(
        [rx_over],
        [over_y],
        s=82,
        marker="s",
        facecolor="none",
        edgecolor=FS2_PAL["manual"],
        linewidths=1.35,
        zorder=5.5,
    )
    b.annotate(
        f"{over_y:.2f}% (tolerance = {over_x:g})\nover-merges outlets",
        xy=(rx_over, over_y),
        xytext=(2.95, 99.58),
        ha="right",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=TXT_TOKENS["crimson"],
        linespacing=1.18,
        bbox=text_halo(alpha=0.92, pad=0.75),
        arrowprops=dict(
            arrowstyle="-|>",
            color=FS2_PAL["manual"],
            lw=0.90,
            mutation_scale=7.0,
            shrinkA=2,
            shrinkB=5,
        ),
        zorder=6.0,
    )

    b.set_xscale("log")
    b.set_xlim(0.17, 5.9)
    b.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    b.set_xticklabels(["0.2", "0.5", "1", "2", "5"], fontsize=FS_MIN)
    b.get_xticklabels()[2].set_fontweight("bold")
    b.set_ylim(95.0, 100.0)
    b.set_yticks([95, 96, 97, 98, 99, 100])
    b.tick_params(axis="y", labelsize=FS_MIN)
    b.set_xlabel("Relative parameter value", fontsize=7.5)
    b.set_ylabel("Spill-edge agreement with\nnational reference (%)", fontsize=7.5)

    # Compact 2-column legend cleanly below Panel (b) X-axis title explaining all 3 curves + shared anchor
    leg_handles = [
        Line2D([0], [0], color=FS2_PAL["param"], ls="-", lw=1.65, marker="o", ms=4.8, mfc=FS2_PAL["param"], mec="white", mew=0.6,
               label="Outlet-chain coeff. (0.095)"),
        Line2D([0], [0], color=FS2_PAL["tol"], ls="-", lw=1.60, marker="s", ms=4.5, mfc=FS2_PAL["tol"], mec="white", mew=0.6,
               label="Area-increment tol. (0.05)"),
        Line2D([0], [0], color=FS2_PAL["cross"], ls="--", lw=1.50, marker="^", ms=4.8, mfc="white", mec=FS2_PAL["cross"], mew=1.1,
               label="Cross-type distance (5 km)"),
        Line2D([0], [0], color="none", marker="D", ms=5.0, mfc="white", mec=FS2_PAL["default_anchor"], mew=1.35,
               label="Shared default (x = 1)"),
    ]
    b.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.215),
        ncol=2,
        fontsize=FS_MIN,
        handlelength=1.60,
        handletextpad=0.45,
        columnspacing=1.25,
        labelspacing=0.35,
        borderpad=0.0,
    )
    plabel(b, "b", x=-0.025, y=1.048, ha="right")

    print(
        f"[FS2 {STYLE_MODE}] counts={counts_a}, default={def_agree:.2f}%, "
        f"overmerge={over_y:.2f}% at eps0={over_x:g}, shared_x1_anchor=OK"
    )
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="FS2_manual_steps_sensitivity")
    ap.add_argument("--pdf-name", type=str, default="FigureS2")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
