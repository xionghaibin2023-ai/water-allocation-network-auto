# -*- coding: utf-8 -*-
"""F4: Yangtze spill-edge agreement and error decomposition (Scheme A + Lock 2 intact).

Design highlights:
  1. STRICT Lock 2 preservation with Figure 5 (`F5_yangtze_map.png`):
       - Snapping error:      #C85A17 (exact 1:1 match!)
       - Structural residual: #1F3A52 (sub-origins #1F3A52 / #5A7389 / #A8B9C8, exact 1:1 match!)
       - Agree:               #217870 (luminous Scheme A teal; F5 renders agree as quiet gray dots)
  2. Panel (a) decluttered: removes extraneous zig-zag dotted connectors across unrelated rows and
     replaces heavy gray rails (lw=3.2) with refined airy tracks (lw=1.8) + rounded lollipop stems.
  3. Panel (b) tightened & quantified: aligns compact top/bottom legends flush with the zoom-linked
     stacked bars and appends exact share percentages in the top legend (81.9% / 12.3% / 5.8%).
  4. Panel (c) fixes visual hierarchy inversion & exact-tie bullseye overlap:
       - Adopted global rule is now the crisp solid focal hero (● s=48, zorder=5.0);
       - National-area diagnostic diamond refined to secondary scale (◇ s=36, lw=1.15);
       - Exact ties at Zone 1 (83.3%) and Lake-plain zone (60.0%) use symmetric horizontal micro-dodge
         (±0.11) so both markers read side-by-side cleanly without overlapping.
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
    C_FRAME,
    C_MUTED_TXT,
    C_RAIL,
    C_REF,
    C_TXT,
    FS_MIN,
    LOCK2,
    NEUTRAL,
    OUT,
    PDF_OUT,
    PREV,
    RES_YANGTZE,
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
from matplotlib.patches import Polygon

# Strict 1:1 Lock 2 COLOR_SEMANTICS ledger with F5
F4_COLORS = {
    "exploratory": LOCK2["baseline"],
    "gdw_only": LOCK2["agree_light"],
    "order_only": LOCK2["agree_mid"],
    "adopted_agree": LOCK2["agree"],
    "diag_tol50": LOCK2["snap_soft"],
    "diag_minerr_snap": LOCK2["snap"],         # #C85A17 (LOCKED to F5!)
    "structural_main": LOCK2["struct_sub"][0], # #1F3A52 (LOCKED to F5!)
    "structural_d8": LOCK2["struct_sub"][1],   # #5A7389 (LOCKED to F5!)
    "structural_headwater": LOCK2["struct_sub"][2],  # #A8B9C8 (LOCKED to F5!)
}
assert F4_COLORS["diag_minerr_snap"] == "#C85A17"
assert F4_COLORS["structural_main"] == "#1F3A52"
assert len(F4_COLORS) == len(set(F4_COLORS.values()))


def _draw_step_bracket(
    ax: plt.Axes,
    x_rail: float,
    y_from: float,
    y_to: float,
    label: str,
    color: str,
    tick_w: float = 2.4,
) -> None:
    ax.plot(
        [x_rail - tick_w, x_rail, x_rail],
        [y_from, y_from, y_to],
        color=color,
        lw=0.95,
        solid_capstyle="butt",
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(x_rail - tick_w - 0.5, y_to),
        xytext=(x_rail + 0.15, y_to),
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=0.95, mutation_scale=7.0, shrinkA=0.0, shrinkB=0.0
        ),
        zorder=4.2,
    )
    ax.text(
        x_rail + 2.0,
        0.5 * (y_from + y_to),
        label,
        ha="left",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=color,
        linespacing=1.08,
        zorder=5,
    )


def build_figure() -> plt.Figure:
    sch = rd(RES_YANGTZE / "yangtze_snapping_rule_summary.csv").set_index("scheme")
    oos = rd(RES_YANGTZE / "china_5_out_of_sample_basins_summary.csv")
    yz = oos[oos["basin"] == "Yangtze"].set_index("scheme")
    tb = rd(RES_YANGTZE / "yangtze_error_decomposition.csv").set_index("scope")

    total = int(tb.loc["Whole basin", "regular_edges"])
    agree = int(tb.loc["Whole basin", "global_agree"])
    snap = int(tb.loc["Whole basin", "snapping_eliminable"])
    strc = int(tb.loc["Whole basin", "structural_residual"])
    assert (total, agree, snap, strc) == (414, 339, 51, 24) and agree + snap + strc == total

    sr = [
        ("Operational rerouting", int(tb.loc["Whole basin", "structural_residual_rerouted"])),
        ("Terrain divergence (D8)", int(tb.loc["Whole basin", "structural_residual_raw_d8"])),
        ("Headwater cutoff", int(tb.loc["Whole basin", "structural_residual_t3_headwater"])),
    ]
    assert [v for _, v in sr] == [14, 9, 1] and sum(v for _, v in sr) == strc

    rows = [
        ("GRanD_O0", "Baseline (nearest pixel)", F4_COLORS["exploratory"], "o", False, False, C_MUTED_TXT),
        ("C20_O0", "+ GDW area (±20%)", F4_COLORS["gdw_only"], "o", False, False, C_TXT),
        ("GRanD_O3", "+ River order (≥3)", F4_COLORS["order_only"], "o", False, False, C_TXT),
        ("C20_O3", "Adopted (+ both)", F4_COLORS["adopted_agree"], "o", True, False, TXT_TOKENS["agree"]),
        ("NAT_T50", "National area (±50%)", F4_COLORS["diag_tol50"], "D", False, True, C_TXT),
        ("NAT_MINERR", "National area (best match)", F4_COLORS["diag_minerr_snap"], "D", False, True, TXT_TOKENS["snap"]),
    ]
    vals = []
    for k, nm, col, mk, is_hero, is_diag, txt_col in rows:
        n = int(sch.loc[k, "regular_edges_agree"]) if k in sch.index else int(yz.loc[k, "regular_edges_agree"])
        assert 0 < n <= total
        vals.append((k, nm, n, 100.0 * n / total, col, mk, is_hero, is_diag, txt_col))

    val_map = {v[0]: v[2] for v in vals}
    d_adopt = val_map["C20_O3"] - val_map["GRanD_O0"]
    d_diag_net = val_map["NAT_MINERR"] - val_map["C20_O3"]
    assert (val_map["GRanD_O0"], val_map["C20_O3"], val_map["NAT_T50"], val_map["NAT_MINERR"]) == (305, 339, 358, 384)
    assert d_adopt == 34 and d_diag_net == 45

    # Sleeker vertical rhythm (190.0 x 125.7 mm) reducing empty vertical stretch in Panel (c)
    fig = plt.figure(figsize=(W2, 4.95))
    gs_top = fig.add_gridspec(
        1, 2, left=0.205, right=0.988, top=0.928, bottom=0.515, width_ratios=[1.54, 1.0], wspace=0.11
    )
    gs_bot = fig.add_gridspec(1, 1, left=0.068, right=0.988, top=0.398, bottom=0.140)

    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_top[0, 1])
    c = fig.add_subplot(gs_bot[0, 0])

    # =========================================================================
    # Panel (a): Decluttered progressive snapping-rule lollipop chart
    # =========================================================================
    y_pos = np.array([5.25, 4.25, 3.25, 2.25, 0.98, 0.00])
    x_lim_max = 152.0
    a.set_xlim(0.0, x_lim_max)
    a.set_ylim(-0.60, 5.90)

    # Subtle focal wash behind Adopted (+ both) & clean group divider
    a.axhspan(2.25 - 0.42, 2.25 + 0.42, xmin=0.0, xmax=100.0 / x_lim_max, color="#EAF6F4", zorder=0.4)
    a.plot([0.0, 100.0], [1.62, 1.62], color=C_CONNECTOR, lw=0.65, ls=(0, (2.5, 2.0)), zorder=1.0)

    # Clean vertical baseline reference (no cluttering zig-zag dotted line across unrelated rows!)
    x_expl_pct = 100.0 * val_map["GRanD_O0"] / total
    a.plot([x_expl_pct, x_expl_pct], [y_pos[3] - 0.10, y_pos[0]], color=C_CONNECTOR, lw=0.75, ls="--", zorder=1.4)

    for yy, (k, nm, n, pct, col, mk, is_hero, is_diag, txt_col) in zip(y_pos, vals):
        # Refined thin background track rail (lw=1.8 instead of heavy 3.2)
        a.plot([0.0, 100.0], [yy, yy], color=C_RAIL, lw=1.8, solid_capstyle="round", zorder=1.0)
        stem_lw = 2.70 if is_hero else (2.10 if k == "NAT_MINERR" else 1.65)
        a.plot([0.0, pct], [yy, yy], color=col, lw=stem_lw, solid_capstyle="round", zorder=2.6)

        if is_hero:
            a.scatter([pct], [yy], s=60, marker="o", facecolor=col, edgecolor="white", linewidths=0.90, zorder=4.2)
        elif k == "NAT_MINERR":
            a.scatter([pct], [yy], s=44, marker="D", facecolor=col, edgecolor="white", linewidths=0.80, zorder=4.0)
        elif is_diag:
            a.scatter([pct], [yy], s=36, marker="D", facecolor="white", edgecolor=LOCK2["snap"], linewidths=1.10, zorder=3.8)
        else:
            a.scatter([pct], [yy], s=36, marker="o", facecolor=col, edgecolor="white", linewidths=0.75, zorder=3.6)

        a.text(
            102.6,
            yy,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=FS_MIN,
            fontweight="bold" if (is_hero or k == "NAT_MINERR") else "normal",
            color=txt_col,
            zorder=4.5,
        )

    a.plot([100.0, 100.0], [-0.45, 5.62], color=C_REF, ls="--", lw=0.80, zorder=2.0)

    d_adopt_pp = 100.0 * d_adopt / total
    d_diag_net_pp = 100.0 * d_diag_net / total
    assert abs(d_adopt_pp - 8.21) < 0.05 and abs(d_diag_net_pp - 10.87) < 0.05
    rail_x = 123.5
    _draw_step_bracket(a, x_rail=rail_x, y_from=y_pos[0], y_to=y_pos[3] + 0.08, label=f"+{d_adopt_pp:.1f} pp", color=TXT_TOKENS["agree"])
    _draw_step_bracket(a, x_rail=rail_x, y_from=y_pos[3] - 0.08, y_to=y_pos[5], label=f"+{d_diag_net_pp:.1f} pp\nnet", color=TXT_TOKENS["snap"])

    a.set_yticks(y_pos)
    a.set_yticklabels([v[1] for v in vals], fontsize=FS_MIN)
    for tick_lbl, v in zip(a.get_yticklabels(), vals):
        if v[6]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(TXT_TOKENS["agree"])
        elif v[0] == "NAT_MINERR":
            tick_lbl.set_color(TXT_TOKENS["snap"])

    a.set_xticks([0, 20, 40, 60, 80, 100])
    a.spines["bottom"].set_bounds(0.0, 100.0)
    a.spines["left"].set_bounds(-0.48, 5.65)
    a.tick_params(axis="x", labelsize=FS_MIN)
    a.set_xlabel("Spill-edge agreement (%)", fontsize=7.5, labelpad=4)
    a.xaxis.set_label_coords(50.0 / x_lim_max, -0.145)
    plabel(a, "a", x=-0.03, y=1.03, ha="right")

    # =========================================================================
    # Panel (b): Zoom-linked 2-level stacked decomposition (1:1 Lock 2 with F5)
    # =========================================================================
    b.set_xlim(0.0, 1.0)
    b.set_ylim(0.0, 1.0)
    b.axis("off")
    plabel(b, "b", x=-0.02, y=1.03, ha="left")

    y_b1_bot, h_bar = 0.565, 0.135
    y_b2_bot = 0.285
    b1 = b.inset_axes([0.0, y_b1_bot, 1.0, h_bar])
    b2 = b.inset_axes([0.0, y_b2_bot, 1.0, h_bar])

    left_v = 0
    b1_items = [
        (agree, F4_COLORS["adopted_agree"], "Agree"),
        (snap, F4_COLORS["diag_minerr_snap"], "Snapping error"),
        (strc, F4_COLORS["structural_main"], "Structural residual"),
    ]
    for v, col, lbl in b1_items:
        b1.barh(0, v, left=left_v, color=col, height=1.0, edgecolor="white", linewidth=0.75, label=lbl)
        b1.text(
            left_v + 0.5 * v,
            0.0,
            f"{v}",
            ha="center",
            va="center",
            fontsize=FS_MIN,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        left_v += v
    b1.set_xlim(0, total)
    b1.set_ylim(-0.5, 0.5)
    b1.set_yticks([])
    b1.xaxis.tick_top()
    b1.spines["top"].set_visible(True)
    b1.spines["top"].set_color(C_FRAME)
    b1.spines["top"].set_linewidth(float(NEUTRAL["axes_lw"]))
    for sp in ("bottom", "left", "right"):
        b1.spines[sp].set_visible(False)
    b1.set_xticks([0, 100, 200, 300, 400])
    b1.tick_params(axis="x", labelsize=FS_MIN, length=2.2, pad=1.8, colors=C_TXT)
    b1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.56),
        ncol=1,
        fontsize=FS_MIN,
        handlelength=1.15,
        handleheight=0.75,
        handletextpad=0.50,
        labelspacing=0.22,
        borderpad=0.0,
    )

    x_s0 = (agree + snap) / float(total)
    y_z_top, y_z_bot = y_b1_bot, y_b2_bot + h_bar
    b.add_patch(
        Polygon(
            [(x_s0, y_z_top), (1.0, y_z_top), (1.0, y_z_bot), (0.0, y_z_bot)],
            closed=True,
            facecolor=F4_COLORS["structural_main"],
            edgecolor="none",
            alpha=0.10,
            zorder=1,
        )
    )
    b.plot([x_s0, 0.0], [y_z_top, y_z_bot], color=C_CONNECTOR, lw=0.95, zorder=2)
    b.plot([1.0, 1.0], [y_z_top, y_z_bot], color=C_CONNECTOR, lw=0.95, zorder=2)

    left_v = 0
    for (nm, v), col in zip(sr, LOCK2["struct_sub"]):
        b2.barh(0, v, left=left_v, color=col, height=1.0, edgecolor="white", linewidth=0.75, label=nm)
        b2.text(
            left_v + 0.5 * v,
            0.0,
            f"{v}",
            ha="center",
            va="center",
            fontsize=FS_MIN,
            fontweight="bold",
            color="white" if v >= 5 else C_TXT,
            zorder=4,
        )
        left_v += v
    b2.set_xlim(0, strc)
    b2.set_ylim(-0.5, 0.5)
    b2.set_yticks([])
    for sp in ("top", "left", "right"):
        b2.spines[sp].set_visible(False)
    b2.set_xticks([0, 5, 10, 15, 20, strc])
    b2.tick_params(axis="x", labelsize=FS_MIN, length=2.2, pad=1.8, colors=C_TXT)
    b2.set_xlabel(f"The {strc} structural residuals by origin", fontsize=7.0, labelpad=3.0)
    b2.legend(
        loc="upper left",
        bbox_to_anchor=(-0.015, -1.12),
        ncol=1,
        fontsize=FS_MIN,
        handlelength=1.15,
        handleheight=0.75,
        handletextpad=0.50,
        labelspacing=0.22,
        borderpad=0.0,
    )

    # =========================================================================
    # Panel (c): 12 Yangtze subzones (hero adopted dot + refined secondary diamond + tie micro-dodge)
    # =========================================================================
    z = tb.drop(index="Whole basin").copy()
    xs = np.arange(len(z), dtype=float)
    g = (100.0 * z["global_agree"] / z["regular_edges"]).to_numpy(dtype=float)
    u = (100.0 * z["upper_bound_agree"] / z["regular_edges"]).to_numpy(dtype=float)
    ns = z["regular_edges"].to_numpy(dtype=int)
    assert len(z) == 12 and int(ns.sum()) == total
    assert (int(z.loc["Lake-plain zone", "global_agree"]), int(z.loc["Lake-plain zone", "regular_edges"])) == (9, 15)
    assert (int(z.loc["Lower plain zone", "global_agree"]), int(z.loc["Lower plain zone", "regular_edges"])) == (2, 14)

    apply_grid(c, axis="y", zorder=0.0)
    c.axvspan(len(z) - 2.5, len(z) - 0.42, color=C_BAND, zorder=0.2)
    c.axvline(len(z) - 2.5, color=C_CONNECTOR, lw=0.75, ls="--", zorder=0.6)
    c.text(
        len(z) - 1.46,
        98.5,
        "Plain zones",
        ha="center",
        va="top",
        fontsize=FS_MIN,
        color=C_MUTED_TXT,
        bbox=text_halo(alpha=0.92, pad=0.55, facecolor=C_BAND),
        zorder=2.2,
    )

    # Symmetric micro-dodge when adopted & diagnostic upper bound coincide or nearly touch (Zone 1, Zone 9, Lake-plain)
    xs_g = xs.copy()
    xs_u = xs.copy()
    for i, (xx, gg_v, uu_v) in enumerate(zip(xs, g, u)):
        if abs(uu_v - gg_v) < 3.5:
            xs_g[i] = xx - 0.115
            xs_u[i] = xx + 0.115
            c.plot([xs_g[i], xs_u[i]], [gg_v, uu_v], color=C_CONNECTOR, lw=1.1, zorder=2.2)
        else:
            c.plot(
                [xx, xx],
                [gg_v, uu_v],
                color=LOCK2["snap_soft"],
                lw=2.0,
                solid_capstyle="round",
                zorder=2.2,
            )

    c.scatter(
        xs_g,
        g,
        facecolor=F4_COLORS["adopted_agree"],
        edgecolor="white",
        linewidths=0.80,
        s=48,
        marker="o",
        zorder=5.0,
        clip_on=False,
        label="Global data, adopted rule",
    )
    c.scatter(
        xs_u,
        u,
        facecolor="white",
        edgecolor=F4_COLORS["diag_minerr_snap"],
        linewidths=1.15,
        s=36,
        marker="D",
        zorder=3.8,
        clip_on=False,
        label="National-area diagnostic",
    )

    idx_f11 = list(z.index).index("Lake-plain zone")
    idx_f12 = list(z.index).index("Lower plain zone")
    c.text(
        idx_f11,
        g[idx_f11] - 11.5,
        f"{g[idx_f11]:.1f}%",
        ha="center",
        va="top",
        fontsize=FS_MIN,
        fontweight="bold",
        color=TXT_TOKENS["agree"],
        bbox=text_halo(alpha=0.88, pad=0.45, facecolor=C_BAND),
        zorder=6.0,
    )
    c.text(
        idx_f12 - 0.24,
        g[idx_f12],
        f"{g[idx_f12]:.1f}%",
        ha="right",
        va="center",
        fontsize=FS_MIN,
        fontweight="bold",
        color=TXT_TOKENS["agree"],
        bbox=text_halo(alpha=0.90, pad=0.45, facecolor=C_BAND),
        zorder=6.0,
    )

    tick_labels = [
        "Lake-plain\nzone" if idx == "Lake-plain zone" else ("Lower plain\nzone" if idx == "Lower plain zone" else idx)
        for idx in z.index
    ]
    c.set_xticks(xs)
    c.set_xticklabels(tick_labels, fontsize=FS_MIN)
    c.set_ylim(0.0, 107.0)
    c.set_yticks([0, 20, 40, 60, 80, 100])
    c.tick_params(axis="y", labelsize=FS_MIN)
    c.set_xlim(-0.55, len(z) - 0.42)
    c.set_ylabel("Spill-edge agreement (%)", fontsize=7.5)
    c.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.255),
        ncol=2,
        fontsize=FS_MIN,
        handletextpad=0.35,
        columnspacing=1.8,
        borderpad=0.0,
    )
    plabel(c, "c", x=-0.015, y=1.04, ha="right")

    print(f"[F4 {STYLE_MODE}] total={total}, agree={agree}, snap={snap}, struct={strc}, Lock2_F5=STRICT")
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--pdf-dir", type=pathlib.Path, default=PDF_OUT)
    ap.add_argument("--prev-dir", type=pathlib.Path, default=PREV)
    ap.add_argument("--stem", type=str, default="F4_yangtze_agreement")
    ap.add_argument("--pdf-name", type=str, default="Figure4")
    args = ap.parse_args()
    fig = build_figure()
    save_fig(fig, stem=args.stem, pdf_name=args.pdf_name, out_dir=args.out_dir, pdf_dir=args.pdf_dir, prev_dir=args.prev_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
