# -*- coding: utf-8 -*-
"""F6: Unit-to-node mapping comparison in the Yangtze basin (Scheme A Lock 5).

Design highlights:
  1. Unified Scheme A Lock 5 palette paired 1:1 with Figure S3:
       - First arrival (adopted hero):   #1B4965 deep ocean blue (solid ●)
       - Least cost (rivers + dams):     #C95B2B warm terracotta-amber (hollow □; Best of 16 solid ◆)
       - Least cost (all nodes):         #7B8C9C cool slate-gray (solid ▲)
     Replaces murky brick-red (#8E2420) & dusty mauve-pink (#C98A86).
  2. Restores clean visual hierarchy in Panels (a) and (b):
       - Hero `First arrival` solid dot (s=58 in a, s=46 in b) clearly leads visually;
       - Secondary `Least cost` hollow square refined to balanced scale (s=42 in a, s=38 in b);
       - Exact tie at Zone 1 (100% vs 100%) uses symmetric horizontal micro-dodge (±0.12) so the
         blue dot is no longer trapped inside a giant red square.
  3. Preserves zero-axis baseline (`axhline(0)`, `ylim(-6.5, 106.5)`) and pre-plot fidelity assertions.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_tierb_eval import (
    C_BAND,
    C_CONNECTOR,
    C_MUTED_TXT,
    C_RAIL,
    C_REF,
    C_TXT,
    FS_MIN,
    LOCK5,
    OUT,
    PDF_OUT,
    PREV,
    RES_MAPPING,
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

F6_COLORS = {
    "first": LOCK5["first"],         # #1B4965
    "lc": LOCK5["lc"],               # #C95B2B
    "lcn": LOCK5["lcn"],             # #7B8C9C
    "lcn_edge": LOCK5["lcn_emph"],   # #4D5C6A
    "stem_navy": LOCK5["stem_navy"], # #ACC2D6
}
assert len(F6_COLORS) == len(set(F6_COLORS.values()))


def build_figure() -> plt.Figure:
    mp = rd(RES_MAPPING / "mapping_summary.csv")
    full = mp[mp["scope"] == "Whole basin"].set_index("scheme_label")
    reg = mp[mp["scope"].str.startswith("Zone") | mp["scope"].isin(["Lake-plain zone", "Lower plain zone"])].copy()

    keys = {
        "first": "first_r1000",
        "lc": "orig_t10000_k10000_r1000",
        "best": "orig_t1000_k10000_r1000",
        "lcn": "nodes_k10000_r1000",
    }
    nunits = int(full.loc[keys["first"], "comparable_units"])
    counts = {k: int(full.loc[v, "dominant_share_agree"]) for k, v in keys.items()}

    sixteen = full[~full.index.str.contains("_b0")]
    sixteen = sixteen[~sixteen.index.str.startswith("first")]
    assert len(sixteen) == 16 and int(sixteen["dominant_share_agree"].max()) == counts["best"]
    assert (counts["first"], counts["lc"], counts["best"], counts["lcn"], nunits) == (219, 118, 170, 69, 297)

    get_reg = lambda lbl: reg[reg["scheme_label"] == lbl].set_index("scope")
    fa, zo, zn = get_reg(keys["first"]), get_reg(keys["lc"]), get_reg(keys["lcn"])
    idx = list(fa.index)
    assert len(idx) == 12 and int(fa.loc[idx, "comparable_units"].sum()) == nunits

    r_fa = 100.0 * fa.loc[idx, "dominant_share_agreement"].to_numpy(dtype=float)
    r_zo = 100.0 * zo.loc[idx, "dominant_share_agreement"].to_numpy(dtype=float)
    r_zn = 100.0 * zn.loc[idx, "dominant_share_agreement"].to_numpy(dtype=float)
    assert abs(r_zo[-1] - 0.0) < 1e-6, f"Expected Lower plain zone LC=0%, got {r_zo[-1]}"

    fig = plt.figure(figsize=(W2, 4.68))
    gs_top = fig.add_gridspec(1, 1, left=0.185, right=0.988, top=0.930, bottom=0.625)
    gs_bot = fig.add_gridspec(1, 1, left=0.068, right=0.988, top=0.492, bottom=0.145)

    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_bot[0, 0])

    # =========================================================================
    # Panel (a): Basin-wide dominant-node agreement (refined proportions & Scheme A Lock 5)
    # =========================================================================
    specs = [
        ("first", "First arrival", counts["first"], F6_COLORS["first"], "o", True, TXT_TOKENS["first"]),
        ("lc", "Least cost\n(rivers + dams)", counts["lc"], F6_COLORS["lc"], "s", False, TXT_TOKENS["lc"]),
        ("best", "Best of 16\nleast-cost settings", counts["best"], F6_COLORS["lc"], "D", False, C_TXT),
        ("lcn", "Least cost\n(all nodes)", counts["lcn"], F6_COLORS["lcn"], "^", False, TXT_TOKENS["lcn"]),
    ]

    y = np.arange(len(specs))[::-1].astype(float)
    x_max = 114.0
    a.set_xlim(0.0, x_max)
    a.set_ylim(-0.60, len(specs) - 0.22)
    a.axhspan(y[0] - 0.40, y[0] + 0.40, xmin=0.0, xmax=100.0 / x_max, color="#EDF4F9", zorder=0.4)

    pct_fa = 100.0 * counts["first"] / nunits
    a.plot([pct_fa, pct_fa], [y[-1] - 0.22, y[0]], color=F6_COLORS["first"], ls=":", lw=0.90, alpha=0.55, zorder=1.8)

    for yy, (k, nm, val, col, mk, is_hero, txt_col) in zip(y, specs):
        pct = 100.0 * val / nunits
        a.plot([0.0, 100.0], [yy, yy], color=C_RAIL, lw=1.85, solid_capstyle="round", zorder=1.0)
        if is_hero:
            a.plot([0.0, pct], [yy, yy], color=col, lw=2.70, solid_capstyle="round", zorder=2.6)
            a.scatter([pct], [yy], s=58, marker="o", facecolor=col, edgecolor="white", linewidths=0.90, zorder=4.2)
        elif k == "lc":
            a.plot([0.0, pct], [yy, yy], color=col, lw=1.95, solid_capstyle="round", zorder=2.6)
            a.scatter([pct], [yy], s=42, marker="s", facecolor="white", edgecolor=col, linewidths=1.25, zorder=4.0)
        elif k == "best":
            a.plot([0.0, pct], [yy, yy], color=col, lw=1.55, ls=(0, (3.2, 1.8)), solid_capstyle="butt", zorder=2.6)
            a.scatter([pct], [yy], s=40, marker="D", facecolor=col, edgecolor="white", linewidths=0.80, zorder=4.0)
        else:
            a.plot([0.0, pct], [yy, yy], color=col, lw=1.70, solid_capstyle="round", zorder=2.6)
            a.scatter([pct], [yy], s=40, marker="^", facecolor=col, edgecolor="white", linewidths=0.70, zorder=4.0)

        if not is_hero:
            gap_pp = pct - pct_fa
            x_left = pct + 2.4
            x_right = pct_fa - 0.8
            arr_col = TXT_TOKENS["lc"] if k in ("lc", "best") else TXT_TOKENS["lcn"]
            a.annotate(
                "",
                xy=(x_left, yy),
                xytext=(x_right, yy),
                arrowprops=dict(arrowstyle="<->", color=arr_col, lw=0.80, mutation_scale=6.5, shrinkA=0.0, shrinkB=0.0),
                zorder=3.2,
            )
            a.text(
                0.5 * (x_left + x_right),
                yy,
                f"−{abs(gap_pp):.1f} pp",
                ha="center",
                va="center",
                fontsize=FS_MIN,
                fontweight="bold" if k == "lc" else "normal",
                color=arr_col,
                bbox=text_halo(alpha=0.92, pad=0.65),
                zorder=4.5,
            )

        a.text(
            102.2,
            yy,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=FS_MIN,
            fontweight="bold" if is_hero else "normal",
            color=txt_col,
            zorder=4.5,
        )

    a.plot([100.0, 100.0], [-0.46, len(specs) - 0.54], color=C_REF, ls="--", lw=0.80, zorder=2.0)
    a.spines["left"].set_bounds(-0.50, len(specs) - 0.54)
    a.set_yticks(y)
    a.set_yticklabels([s[1] for s in specs], fontsize=FS_MIN)
    for tick_lbl, spec in zip(a.get_yticklabels(), specs):
        if spec[5]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TXT_TOKENS["first"])

    a.set_xticks([0, 20, 40, 60, 80, 100])
    a.spines["bottom"].set_bounds(0.0, 100.0)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Dominant-node agreement (%)", fontsize=7.5, labelpad=4)
    a.xaxis.set_label_coords(50.0 / x_max, -0.200)
    plabel(a, "a", x=-0.025, y=1.035, ha="right")

    # =========================================================================
    # Panel (b): 12 Yangtze subzones (hero blue dot + refined terracotta square + Zone 1 tie dodge)
    # =========================================================================
    xs = np.arange(len(idx), dtype=float)
    apply_grid(b, axis="y", zorder=0.0)
    b.axhline(0.0, color="#CBD2D9", lw=0.75, ls="-", zorder=0.5)
    b.axvspan(len(idx) - 2.5, len(idx) - 0.42, color=C_BAND, zorder=0.2)
    b.axvline(len(idx) - 2.5, color=C_CONNECTOR, lw=0.75, ls="--", zorder=0.6)
    b.text(
        len(idx) - 1.46,
        98.5,
        "Plain zones",
        ha="center",
        va="top",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        bbox=text_halo(alpha=0.92, pad=0.55, facecolor=C_BAND),
        zorder=2.2,
    )

    xs_fa = xs.copy()
    xs_zo = xs.copy()
    xs_zn = xs.copy()
    for i, (xx, y_fa, y_zo, y_zn) in enumerate(zip(xs, r_fa, r_zo, r_zn)):
        b.plot(
            [xx, xx],
            [min(y_fa, y_zo, y_zn), max(y_fa, y_zo, y_zn)],
            color=C_CONNECTOR,
            lw=1.15,
            solid_capstyle="round",
            zorder=1.7,
        )
        if abs(y_fa - y_zo) < 5.5:
            # Zone 1 exact tie (100% vs 100%): side-by-side micro-dodge so blue dot isn't trapped!
            xs_fa[i] = xx - 0.12
            xs_zo[i] = xx + 0.12
            b.plot([xs_fa[i], xs_zo[i]], [y_fa, y_zo], color=C_CONNECTOR, lw=1.0, zorder=2.2)
        else:
            b.plot(
                [xx, xx],
                [min(y_fa, y_zo), max(y_fa, y_zo)],
                color=F6_COLORS["stem_navy"],
                lw=2.15,
                solid_capstyle="round",
                zorder=2.2,
            )
            if abs(y_fa - y_zn) < 5.5:
                # Lake-plain zone near-tie (~27% vs ~31%): micro-dodge blue circle & slate triangle!
                xs_fa[i] = xx - 0.115
                xs_zn[i] = xx + 0.115

    b.scatter(
        xs_fa,
        r_fa,
        facecolor=F6_COLORS["first"],
        edgecolor="white",
        linewidths=0.80,
        s=46,
        marker="o",
        zorder=5.0,
        label="First arrival",
    )
    b.scatter(
        xs_zo,
        r_zo,
        facecolor="white",
        edgecolor=F6_COLORS["lc"],
        linewidths=1.20,
        s=38,
        marker="s",
        zorder=4.0,
        label="Least cost (rivers + dams)",
    )
    b.scatter(
        xs_zn,
        r_zn,
        facecolor=F6_COLORS["lcn"],
        edgecolor="white",
        linewidths=0.65,
        s=34,
        marker="^",
        zorder=4.2,
        label="Least cost (all nodes)",
    )

    tick_labels = [
        "Lake-plain\nzone" if z[-3:] == "F11" else ("Lower plain\nzone" if z[-3:] == "F12" else f"Zone {int(z[-2:])}")
        for z in idx
    ]
    b.set_xticks(xs)
    b.set_xticklabels(tick_labels, fontsize=FS_MIN)
    b.set_ylim(-6.5, 106.5)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    b.tick_params(axis="y", labelsize=FS_MIN)
    b.set_xlim(-0.55, len(idx) - 0.42)
    b.set_ylabel("Dominant-node agreement (%)", fontsize=7.5)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.215),
        ncol=3,
        fontsize=FS_MIN,
        handletextpad=0.35,
        columnspacing=1.6,
        borderpad=0.0,
    )
    plabel(b, "b", x=-0.015, y=1.035, ha="right")

    print(f"[F6 {STYLE_MODE}] nunits={nunits}, counts={counts}, Lock5_SchemeA=OK")
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F6_mapping")
    ap.add_argument("--pdf-name", type=str, default="Figure6")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
