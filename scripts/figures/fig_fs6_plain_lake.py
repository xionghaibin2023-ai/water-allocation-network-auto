# -*- coding: utf-8 -*-
"""Supplementary diagnostic comparison plots (legacy combined driver, read-only tables).

Generates supplementary panels from precomputed read-only summary tables:
  - fs1: three sea-mask definitions
  - fs2: outlet-area ratio shift before/after endorheic terminal rule
  - fs3: Yangtze plain-lake hydrography variants (Figure S6)
  - fs4: 16 least-cost mapping settings
  - fs5: manual-step inventory and merging-parameter sensitivity
  - fs6: graded vs. uniform stream-burning schemes

Run:
  python -I -X utf8 fig_fs6_plain_lake.py [fs1 fs2 fs3 fs4 fs5 fs6]
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fig_style_v4 import (
    C_AGREE,
    C_FIRST,
    C_LC,
    C_LCN,
    C_REF,
    C_SNAP,
    C_STRUCT,
    C_THIS,
    EN,
    OUT,
    PDF_OUT,
    PREV,
    RES_AUTO,
    RES_BURNING_YZ,
    RES_ESTUARY,
    RES_EXT15,
    RES_YANGTZE,
    VAL_BURNING,
    VAL_RULES,
    W2,
    W_MID,
    np,
    plabel,
    plt,
    rd,
    save_fig,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

C_MID = "#B3B3B3"


def save(fig: plt.Figure, stem: str) -> None:
    save_fig(fig, stem=stem, out_dir=OUT, pdf_dir=PDF_OUT, prev_dir=PREV)


def fs1() -> None:
    s = rd(VAL_RULES / "sea_definition_criteria.csv").set_index("sea_definition")
    names = {
        "S0_edge": "Edge of reading window",
        "S1_ocean_anchor": "Ocean anchor (not adopted)",
        "S2_coastline": "Coastline (adopted)",
    }
    cols = [C_REF, C_MID, C_THIS]
    crit = [
        ("basins_all_gates_pass", "All gates\npassed"),
        ("basins_buffer_invariant", "Stable to window\nbuffer 30->100 km"),
        ("basins_outlet_area_within_2pct", "Outlet area\nwithin +-2%"),
    ]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(W_MID * 1.15, 3.0), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.42}
    )
    x = np.arange(len(crit))
    w = 0.26
    for i, (k, nm) in enumerate(names.items()):
        v = [int(s.loc[k, c]) for c, _ in crit]
        a.bar(x + (i - 1) * w, v, w, color=cols[i], hatch=["", "//", ""][i], edgecolor="white", linewidth=0, label=nm)
        for xx, vv in zip(x + (i - 1) * w, v):
            a.text(xx, vv + 0.25, str(vv), ha="center", fontsize=6.5)
    a.set_xticks(x, [c[1] for c in crit], fontsize=6.3)
    a.set_ylim(15, 33)
    a.set_ylabel("Number of basins (of 28)")
    a.legend(loc="upper left", ncol=1, fontsize=6.3, labelspacing=0.25)
    plabel(a, "a", x=-0.12)
    for i, (k, _) in enumerate(names.items()):
        v = 100.0 * float(s.loc[k, "holdout_28basins_le_10pct_frac"])
        b.bar(i, v, 0.7, color=cols[i], hatch=["", "//", ""][i], edgecolor="white", linewidth=0)
        b.text(i, v + 1.5, f"{v:.2f}", ha="center", fontsize=6.5)
    b.set_xticks(range(3), ["Edge", "Ocean\nanchor", "Coast-\nline"], fontsize=6.3)
    b.set_ylim(0, 100)
    b.set_ylabel("Hold-out gauges within 10% (%)")
    plabel(b, "b", x=-0.25)
    save(fig, "FS1_sea_definitions")


def fs2() -> None:
    nb = rd(RES_EXT15 / "results" / "endorheic_rule_comparison.csv")
    nb["old"] = nb["old_outlet_area_ratio"].astype(float)
    nb["new"] = nb["new_outlet_area_ratio"].astype(float)
    nb["en"] = nb["basin"].map(EN)
    ch = nb[((nb["old"] - nb["new"]).abs() > 0.004) & (nb["en"] != "Sacramento–San Joaquin")].copy()
    ch = ch.sort_values("old")
    y = np.arange(len(ch))
    fig, b = plt.subplots(figsize=(W_MID * 1.15, 3.1))
    b.axvspan(0.98, 1.02, color="#EAF2F8", zorder=0)
    for yy, o, n_ in zip(y, ch["old"], ch["new"]):
        b.annotate("", xy=(n_, yy), xytext=(o, yy), arrowprops=dict(arrowstyle="-|>", color=C_REF, lw=0.8, mutation_scale=7))
    b.scatter(ch["old"], y, color="white", edgecolor=C_REF, s=22, zorder=3, label="Secondary closed basins filled (earlier rule)")
    b.scatter(ch["new"], y, color=C_THIS, s=22, zorder=3, label="Secondary sinks as terminals (ENDORHEIC flag)")
    cur = rd(RES_ESTUARY / "results" / "endo_trigger_comparison.csv")
    cur["en"] = cur["basin"].map(EN)
    cur = cur.set_index("en")
    cur = cur[cur["new_endo_added_sinks"] > 0]
    first = True
    for yy, nm in zip(y, ch["en"]):
        if nm in cur.index:
            v = float(cur.loc[nm, "new_outlet_area_ratio"])
            b.scatter(
                [v], [yy], marker="D", facecolor="white", edgecolor=C_SNAP, linewidths=1.2, s=30, zorder=4,
                label="Current rule: + HydroBASINS ENDO code, coastline" if first else None,
            )
            b.text(v + 0.03, yy, f"{v:.3f}", fontsize=6, ha="left", va="center")
            first = False
    for yy, o in zip(y, ch["old"]):
        if o > 1.1:
            b.text(o + 0.02, yy + 0.18, f"{o:.3f}", fontsize=6, ha="left", va="bottom", color="#444444")
    b.set_yticks(y, ch["en"])
    b.set_xlabel("Outlet area / HydroRIVERS outlet area")
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=6.2, ncol=1)
    print("FS2 rows", list(zip(ch["en"], ch["old"].round(3), ch["new"].round(3))))
    save(fig, "FS2_endorheic_rule")


def fs3() -> None:
    pv = rd(RES_YANGTZE / "results" / "yangtze_plain_topology_variants.csv")
    pv = pv[pv["snapping_reference"] == "Global rule (C20_O3)"].set_index("plain_zone")
    if "Total" in pv.index:
        pv = pv.drop(index="Total")
    with open(RES_YANGTZE / "validation" / "grit_variant_check.json", encoding="utf-8") as f:
        js = json.load(f)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(W2 * 0.95, 3.0), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.5}
    )
    zn = {
        "Lake-plain zone": "Lake-plain\nzone",
        "Lower plain zone": "Lower plain\nzone",
        "Dongting Lake": "Dongting\nLake",
        "Poyang Lake": "Poyang\nLake",
    }
    x = np.arange(len(pv))
    w = 0.26
    cols_spec = (
        ("hydrorivers_agree_edges", "HydroRIVERS", C_REF),
        ("grit_main_branch_agree_edges", "GRIT main branch", "#9ABAD6"),
        ("grit_any_branch_agree_edges", "GRIT, any branch", C_THIS),
    )
    for i, (col, nm, cc) in enumerate(cols_spec):
        a.bar(x + (i - 1) * w, pv[col], w, color=cc, hatch=["", "//", ""][i], edgecolor="white", linewidth=0, label=nm)
    for xx, n in zip(x, pv["non_terminal_edges"]):
        a.plot([xx - 1.5 * w, xx + 1.5 * w], [n, n], color="black", lw=0.8)
        a.text(xx, n + 0.3, f"{n} edges", ha="center", fontsize=6.3)
    a.set_xticks(x, [zn.get(k, k) for k in pv.index], fontsize=6.3)
    a.set_ylabel("Agreeing spill edges")
    a.set_ylim(0, 20)
    a.legend(fontsize=6.3, loc="upper right", ncol=1)
    plabel(a, "a", x=-0.12)
    a.yaxis.set_major_locator(MaxNLocator(integer=True))

    k = js["grit_any_branch_all_bbox_nodes"]
    grp = [("Plain edges", k["plain_edges"]), ("Non-plain\ncontrol edges", k["non_plain_control_edges"])]
    yy = np.arange(2)[::-1]
    for y_, (nm, d) in zip(yy, grp):
        b.barh(y_, d["gain"], color=C_AGREE, height=0.5)
        b.barh(y_, -d["loss"], color=C_STRUCT, height=0.5)
        b.text(d["gain"] + 0.3, y_, f"+{d['gain']}", va="center", fontsize=6.5)
        if d["loss"]:
            b.text(-d["loss"] - 0.3, y_, f"−{d['loss']}", va="center", ha="right", fontsize=6.5)
    b.set_yticks(yy, [f"{nm}\n(n = {d['n']})" for nm, d in grp], fontsize=6.3)
    b.axvline(0, color="black", lw=0.6)
    b.set_xlim(-8, 11)
    b.set_xlabel("Edges gained (+) or lost (−)\nrelative to HydroRIVERS")
    plabel(b, "b", x=-0.3)
    print(
        "FS3",
        pv[["non_terminal_edges", "hydrorivers_agree_edges", "grit_main_branch_agree_edges", "grit_any_branch_agree_edges"]].to_dict("index"),
        k,
    )
    save(fig, "FS3_plain_lake_variants")


def cost_rows():
    g = rd(VAL_RULES / "least_cost_settings_grid.csv")
    g = g[g["in_16_settings"].astype(str).str.lower().isin(["true", "yes", "1"])].copy()
    assert len(g) == 16
    return g


def fs4() -> None:
    g = cost_rows().sort_values("dominant_node_agree_units").reset_index(drop=True)
    labs = []
    for _, r in g.iterrows():
        cand = "all nodes" if r["candidate_set"] == "Z-nodes" else f"rivers ≥{int(r['river_threshold_km2']):,} km² + dams"
        labs.append(f"{cand}; k = {int(r['k']):,}; {int(r['resolution_m']):,} m" + ("; area in m²" if r["u_unit"] == "m2" else ""))
    fig, ax = plt.subplots(figsize=(W2 * 0.95, 3.6))
    x = np.arange(len(g))
    ax.bar(x, g["dominant_node_agree_units"], color=[C_LCN if c == "Z-nodes" else C_LC for c in g["candidate_set"]], width=0.7)
    for xx, c in zip(x, g["candidate_set"]):
        if c == "Z-nodes":
            ax.bar(xx, g.loc[xx, "dominant_node_agree_units"], color="none", hatch="..", edgecolor="white", linewidth=0, width=0.7)
    for xx, v in zip(x, g["dominant_node_agree_units"]):
        ax.text(xx, v + 3, str(int(v)), ha="center", fontsize=6.3)
    ax.axhline(219, color=C_FIRST, lw=1.2)
    ax.text(len(g) - 0.5, 224, "First arrival, 1 km grid (219)", color=C_FIRST, fontsize=6.5, ha="right")
    ax.set_xticks(x, labs, rotation=60, ha="right", fontsize=5.8)
    ax.set_ylabel("Units with agreeing dominant node (of 297)")
    ax.set_ylim(0, 260)
    ax.legend(
        handles=[
            Patch(color=C_LC, label="Least cost, candidates = rivers and dams"),
            Patch(facecolor=C_LCN, edgecolor="white", hatch="..", label="Least cost, candidates = all retained nodes"),
        ],
        loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=6.3,
    )
    print("FS4", g["dominant_node_agree_units"].tolist())
    save(fig, "FS4_cost_settings")


def sens():
    t = (RES_AUTO / "results" / "auto_rules_sensitivity.md").read_text(encoding="utf-8")

    def grab(sym: str):
        m = re.search(rf"- {sym} = ([^→>-]+)(?:→|->) ([^;\n]+)", t)
        assert m is not None, f"Could not parse sensitivity for {sym}"
        a = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(1))]
        b = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(2))]
        assert len(a) == len(b), (sym, a, b)
        return a, b

    return grab("f"), grab("ε₀"), grab("D_cross")


def fs5() -> None:
    inv = rd(RES_AUTO / "results" / "manual_steps_inventory.csv")
    cnt = inv["category"].value_counts()
    (fx, fy), (ex, ey), (dx, dy) = sens()
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(W2 * 0.95, 2.7), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.35}
    )
    order = [
        ("parameterizable", "Rewritten as parameters", C_THIS),
        ("new_rule_required", "Replaced by new rules", "#5B9BC9"),
        ("remain_manual", "Remain manual", C_REF),
    ]
    left = 0
    for k, _, col in order:
        v = int(cnt.get(k, 0))
        a.barh(0, v, left=left, color=col, height=0.5)
        a.text(left + v / 2, 0, str(v), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += v
    a.legend(handles=[Patch(color=c_, label=n_) for _, n_, c_ in order], loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=1, fontsize=6.5)
    a.set_xlim(0, 36)
    a.set_yticks([])
    a.set_ylim(-0.5, 1.7)
    a.set_xlabel(f"Manual or basin-specific steps (n = {len(inv)})")
    a.spines["left"].set_visible(False)
    plabel(a, "a", x=-0.02, y=1.03)
    b.plot(np.array(fx) / 0.095, fy, "-o", color=C_THIS, ms=3.5, label="Outlet-chain coefficient (default 0.095)")
    b.plot(np.array(ex) / 0.05, ey, "-s", color=C_SNAP, ms=3.5, label="Area-increment tolerance (default 0.05)")
    b.plot(np.array(dx) / 5, dy, "-^", color="#44AA99", ms=3.5, label="Cross-type merging distance (default 5 km)")
    b.axhline(99, color=C_REF, ls=":", lw=0.8)
    b.text(4.9, 99.1, "99% target", fontsize=6.3, color="#555555", ha="right")
    b.set_xscale("log")
    b.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    b.set_xlabel("Parameter value / default value")
    b.set_ylabel("Spill-edge agreement with\nnational reference (%)")
    b.legend(fontsize=6, loc="lower right")
    plabel(b, "b", x=-0.2, y=1.03)
    print("FS5", dict(cnt), fy, ey, dy)
    save(fig, "FS5_manual_steps_sensitivity")


def fs6() -> None:
    s17 = rd(VAL_BURNING / "burning_scheme_summary.csv").set_index("scheme")
    d17 = rd(VAL_BURNING / "burning_scheme_comparison.csv")
    assert len(s17) == 4 and len(d17) == 28 and (s17["basins_all_6_gates_pass"] == 7).all()
    d17["en"] = d17["basin"].map(EN)
    assert not d17["en"].isna().any()

    d = rd(RES_BURNING_YZ / "yangtze_arm_gates_and_nodes.csv").set_index("arm")
    arms = [
        ("A", "Graded burning (adopted)"),
        ("Ar", "Graded burning,\nseparate execution"),
        ("B20", "Uniform deep burning"),
        ("B6", "Uniform shallow burning"),
        ("C", "No burning"),
        ("D", "Graded, no profile\nmonotonization"),
    ]
    gates = [
        ("four_mainstems_reach_sea", "Four main stems\nreach the sea"),
        ("no_north_boundary_leak", "No leak across\nthe northern edge"),
        ("no_high_acc_non_ocean_sink", "No high-accumulation\ninland terminal"),
        ("resolved_ge_419", "Resolved nodes\n≥419"),
        ("unresolved_le_19", "Unresolved nodes\n≤19"),
        ("d8_sink_le_1", "Inland sinks\n≤1"),
        ("all_gates_pass", "All gates\npassed"),
    ]

    fig = plt.figure(figsize=(W2 * 0.96, 5.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.10, 1.18], hspace=0.58)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    basins_ord = d17[d17["scheme"] == "d0_0"].sort_values("spill_edge_same_as_base_frac")["en"].tolist()
    piv = d17.pivot(index="en", columns="scheme", values="spill_edge_same_as_base_frac") * 100.0
    assert (piv.loc[basins_ord, "d20_6"] == 100.0).all()

    schemes = [
        ("d20_20", "Uniform deep 20/20 m", C_AGREE, "o", -0.17, 26),
        ("d6_6", "Uniform shallow 6/6 m", C_SNAP, "s", 0.0, 24),
        ("d0_0", "No burning 0/0 m", C_STRUCT, "D", 0.17, 25),
    ]
    x_bas = np.arange(len(basins_ord), dtype=float)
    x_mean = 7.50

    ax_a.axhline(100.0, color="#555555", ls="--", lw=0.85, zorder=1)
    ax_a.axvline(6.60, color="#CCCCCC", ls="-", lw=0.65, zorder=0)

    for code, _, col, mk, dx, sz in schemes:
        vals = piv.loc[basins_ord, code].values
        ax_a.scatter(x_bas + dx, vals, color=col, marker=mk, s=sz, edgecolor="white", linewidths=0.45, zorder=4)
        mean_v = 100.0 * float(s17.loc[code, "mean_spill_edge_same_as_base_frac"])
        ax_a.scatter([x_mean + dx], [mean_v], color=col, marker=mk, s=sz * 1.45, edgecolor="black", linewidths=0.55, zorder=5)

    idx = {b: i for i, b in enumerate(basins_ord)}
    ax_a.text(idx["Chao Phraya"] + 0.17, piv.loc["Chao Phraya", "d0_0"] - 2.3, "56.0%", ha="center", va="top", fontsize=6.0, color=C_STRUCT, fontweight="bold")
    ax_a.text(idx["Rhine"] + 0.17, piv.loc["Rhine", "d0_0"] - 2.3, "67.2%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)
    ax_a.text(idx["Rhine"], piv.loc["Rhine", "d6_6"] + 2.1, "81.7%", ha="center", va="bottom", fontsize=6.0, color="#9E5E00")
    ax_a.text(idx["Columbia"] + 0.17, piv.loc["Columbia", "d0_0"] - 2.3, "84.0%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)
    ax_a.text(idx["Po"] + 0.17, piv.loc["Po", "d0_0"] - 2.3, "93.2%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)

    m_deep = 100.0 * float(s17.loc["d20_20", "mean_spill_edge_same_as_base_frac"])
    m_shal = 100.0 * float(s17.loc["d6_6", "mean_spill_edge_same_as_base_frac"])
    m_none = 100.0 * float(s17.loc["d0_0", "mean_spill_edge_same_as_base_frac"])
    ax_a.text(x_mean - 0.30, m_deep, f"{m_deep:.1f}%", ha="right", va="center", fontsize=6.0, color=C_AGREE, fontweight="bold")
    ax_a.text(x_mean + 0.04, m_shal - 2.3, f"{m_shal:.1f}%", ha="center", va="top", fontsize=6.0, color="#9E5E00", fontweight="bold")
    ax_a.text(x_mean + 0.17, m_none - 2.4, f"{m_none:.1f}%", ha="center", va="top", fontsize=6.0, color=C_STRUCT, fontweight="bold")

    x_ticks = list(x_bas) + [x_mean]
    x_labels = [b.replace("São Francisco", "São\nFrancisco").replace("Chao Phraya", "Chao\nPhraya") for b in basins_ord] + ["Mean\n(7 basins)"]
    ax_a.set_xticks(x_ticks, x_labels, fontsize=6.3)
    ax_a.set_xlim(-0.55, x_mean + 0.58)
    ax_a.set_ylim(46, 106)
    ax_a.set_yticks([50, 60, 70, 80, 90, 100])
    ax_a.set_ylabel("Identical spill edges (%)")
    ax_a.grid(axis="y", color="#EAEAEA", lw=0.5, zorder=0)

    leg_a = [
        Line2D([0], [0], color="#555555", ls="--", lw=0.9, label="Graded 20/6 m (baseline, 100%)"),
        Line2D([0], [0], color="w", marker="o", markerfacecolor=C_AGREE, markeredgecolor="white", markersize=5.5, label="Uniform deep 20/20 m"),
        Line2D([0], [0], color="w", marker="s", markerfacecolor=C_SNAP, markeredgecolor="white", markersize=5.2, label="Uniform shallow 6/6 m"),
        Line2D([0], [0], color="w", marker="D", markerfacecolor=C_STRUCT, markeredgecolor="white", markersize=5.2, label="No burning 0/0 m"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=6.0, columnspacing=1.0, handletextpad=0.4)
    plabel(ax_a, "a", x=-0.05, y=1.04)

    ypos = [0.0] + [-1.55 - k for k in range(len(arms) - 1)]
    for y0, (k, _) in zip(ypos, arms):
        for j, (c, _) in enumerate(gates):
            ok = bool(d.loc[k, c])
            allcol = j == len(gates) - 1
            ax_b.add_patch(plt.Rectangle((j, y0), 0.92, 0.88, fc=C_AGREE if ok else "#E8E8E8", ec="white", lw=1))
            ax_b.text(
                j + 0.46, y0 + 0.44,
                "✓" if ok else "✗",
                ha="center", va="center", fontsize=8.8, family="DejaVu Sans",
                color="white" if ok else "#555555", fontweight="bold" if allcol else None,
            )
    ax_b.text(0, 1.0, "Original conditioning chain", fontsize=6.5, style="italic", va="bottom")
    ax_b.text(0, -0.47, "Separate conditioning execution", fontsize=6.5, style="italic", va="bottom")
    ax_b.axhline(-0.5, color="#BBBBBB", lw=0.6, xmin=0.0, xmax=1.0)
    ax_b.set_xlim(0, len(gates))
    ax_b.set_ylim(ypos[-1] - 0.05, 1.45)
    ax_b.set_xticks(np.arange(len(gates)) + 0.46, [g[1] for g in gates], fontsize=6.0)
    ax_b.xaxis.tick_top()
    ax_b.set_yticks([y0 + 0.44 for y0 in ypos], [a_[1] for a_ in arms], fontsize=6.3)
    ax_b.tick_params(length=0)
    for s_ in ax_b.spines.values():
        s_.set_visible(False)
    ax_b.legend(
        handles=[Patch(color=C_AGREE, label="Passed"), Patch(color="#E8E8E8", label="Failed")],
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.3,
    )
    plabel(ax_b, "b", x=-0.05, y=1.16)

    print("FS6_global_means", {k: round(100 * float(s17.loc[k, "mean_spill_edge_same_as_base_frac"]), 2) for k in ("d20_20", "d6_6", "d0_0")})
    print("FS6_yangtze", d.loc[[a_[0] for a_ in arms], [g[0] for g in gates]].astype(int).to_dict("index"))
    save(fig, "FS6_burning_schemes")


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["fs1", "fs2", "fs3", "fs4", "fs5", "fs6"]):
        globals()[w]()
