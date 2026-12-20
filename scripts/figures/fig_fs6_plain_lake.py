import os
# -*- coding: utf-8 -*-
"""补充图 FS1–FS6。只读计算结果表，不重算。
FS1 三种海面定义；FS2 内流终端规则前后出口面积比；FS3 平原湖区河网变体；FS4 成本映射 16 种设置；FS5 人工环节去向与合并参数敏感性；FS6 分级烧切六种方案。
运行：python -I -X utf8 fig_fs1_6.py [fs1 fs2 ...]（不带参数则全部）"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fig_style import *
import json, re
from matplotlib.lines import Line2D
R11 = pathlib.Path(os.environ.get("WAN_VALIDATION_ROOT", "./data/validation")) / "R11_holdout_rules"
R17 = pathlib.Path(os.environ.get("WAN_VALIDATION_ROOT", "./data/validation")) / "R17_burning_schemes"
Q3 = P / "Q3验证-三臂烧切对照/3_结果"
C_MID = "#B3B3B3"


def fs1():
    s = rd(R11 / "海面定义三版本判据.csv").set_index("海面定义")
    names = {"S0_edge": "Edge of reading window", "S1_ocean_anchor": "Ocean anchor (not adopted)", "S2_coastline": "Coastline (adopted)"}
    cols = [C_REF, C_MID, C_THIS]
    crit = [("门槛全过流域数", "All gates\npassed"), ("窗口稳健流域数", "Stable to window\nbuffer 30→100 km"), ("出口面积±2%内流域数(R6b口径)", "Outlet area\nwithin ±2%")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_MID * 1.15, 3.0), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.42})
    x = np.arange(len(crit)); w = 0.26
    for i, (k, nm) in enumerate(names.items()):
        v = [int(s.loc[k, c]) for c, _ in crit]
        a.bar(x + (i - 1) * w, v, w, color=cols[i], hatch=["", "//", ""][i], edgecolor="white", linewidth=0, label=nm)
        for xx, vv in zip(x + (i - 1) * w, v): a.text(xx, vv + 0.25, str(vv), ha="center", fontsize=6.5)
    a.set_xticks(x, [c[1] for c in crit], fontsize=6.3); a.set_ylim(15, 33); a.set_ylabel("Number of basins (of 28)")
    a.legend(loc="upper left", ncol=1, fontsize=6.3, labelspacing=0.25); plabel(a, "a", x=-0.12)
    for i, (k, nm) in enumerate(names.items()):
        v = 100 * float(s.loc[k, "28流域留出≤10%比例"])
        b.bar(i, v, 0.7, color=cols[i], hatch=["", "//", ""][i], edgecolor="white", linewidth=0); b.text(i, v + 1.5, f"{v:.2f}", ha="center", fontsize=6.5)
    b.set_xticks(range(3), ["Edge", "Ocean\nanchor", "Coast-\nline"], fontsize=6.3); b.set_ylim(0, 100); b.set_ylabel("Hold-out gauges within 10% (%)"); plabel(b, "b", x=-0.25)
    save(fig, "FS1_sea_definitions")


def fs2():
    nb = rd(R6B / "5_结果/新旧规则对照.csv"); nb["old"] = nb["旧_出口面积对照"]; nb["new"] = nb["新_出口面积对照"]
    ch = nb[((nb.old - nb.new).abs() > 0.004) & (nb.流域 != "萨克拉门托-圣华金河")].copy()
    ch["en"] = ch.流域.map(EN); ch = ch.sort_values("old"); y = np.arange(len(ch))
    fig, b = plt.subplots(figsize=(W_MID * 1.15, 3.1))
    b.axvspan(0.98, 1.02, color="#EAF2F8", zorder=0)
    for yy, o, n_ in zip(y, ch.old, ch.new): b.annotate("", xy=(n_, yy), xytext=(o, yy), arrowprops=dict(arrowstyle="-|>", color=C_REF, lw=0.8, mutation_scale=7))
    b.scatter(ch.old, y, color="white", edgecolor=C_REF, s=22, zorder=3, label="Secondary closed basins filled (earlier rule)")
    b.scatter(ch.new, y, color=C_THIS, s=22, zorder=3, label="Secondary sinks as terminals (ENDORHEIC flag)")
    cur = rd(R7B / "5_结果/ENDO触发规则对照.csv").set_index("流域"); cur = cur[cur["新_ENDO触发新增终端汇"] > 0]
    first = True
    for yy, nm in zip(y, ch.流域):
        if nm in cur.index:
            v = cur.loc[nm, "新_出口面积比"]
            b.scatter([v], [yy], marker="D", facecolor="white", edgecolor=C_SNAP, linewidths=1.2, s=30, zorder=4, label="Current rule: + HydroBASINS ENDO code, coastline" if first else None)
            b.text(v + 0.03, yy, f"{v:.3f}", fontsize=6, ha="left", va="center"); first = False
    for yy, o in zip(y, ch.old):
        if o > 1.1: b.text(o + 0.02, yy + 0.18, f"{o:.3f}", fontsize=6, ha="left", va="bottom", color="#444444")
    b.set_yticks(y, ch.en); b.set_xlabel("Outlet area / HydroRIVERS outlet area")
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=6.2, ncol=1)
    print("FS2 rows", list(zip(ch.en, ch.old.round(3), ch.new.round(3))))
    save(fig, "FS2_endorheic_rule")


def fs3():
    pv = rd(R1 / "5_结果/平原拓扑变体对照.csv"); pv = pv[pv.吸附参照 == "全球版(C20_O3)"].set_index("平原分区").drop(index="合计")
    js = json.load(open(R1 / "4_验证/21_GRIT变体对照检验.json", encoding="utf-8"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2 * 0.95, 3.0), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.5})
    zn = {"F11": "Lake-plain\nzone", "F12": "Lower plain\nzone", "洞庭湖区": "Dongting\nLake", "鄱阳湖区": "Poyang\nLake"}
    x = np.arange(len(pv)); w = 0.26
    for i, (col, nm, cc) in enumerate((("HydroRIVERS一致数", "HydroRIVERS", C_REF), ("GRIT主汊一致数", "GRIT main branch", "#9ABAD6"), ("GRIT任一汊先达一致数", "GRIT, any branch", C_THIS))):
        a.bar(x + (i - 1) * w, pv[col], w, color=cc, hatch=["", "//", ""][i], edgecolor="white", linewidth=0, label=nm)
    for xx, n in zip(x, pv.普通边数):
        a.plot([xx - 1.5 * w, xx + 1.5 * w], [n, n], color="black", lw=0.8); a.text(xx, n + 0.3, f"{n} edges", ha="center", fontsize=6.3)
    a.set_xticks(x, [zn[k] for k in pv.index], fontsize=6.3); a.set_ylabel("Agreeing spill edges"); a.set_ylim(0, 20)
    a.legend(fontsize=6.3, loc="upper right", ncol=1); plabel(a, "a", x=-0.12)
    from matplotlib.ticker import MaxNLocator; a.yaxis.set_major_locator(MaxNLocator(integer=True))
    k = js["⑤_GRIT任一汊先达_施加于外包框内全部节点"]
    grp = [("Plain edges", k["平原边"]), ("Non-plain\ncontrol edges", k["非平原对照边"])]; yy = np.arange(2)[::-1]
    for y_, (nm, d) in zip(yy, grp):
        b.barh(y_, d["gain"], color=C_AGREE, height=0.5); b.barh(y_, -d["loss"], color=C_STRUCT, height=0.5)
        b.text(d["gain"] + 0.3, y_, f"+{d['gain']}", va="center", fontsize=6.5)
        if d["loss"]: b.text(-d["loss"] - 0.3, y_, f"−{d['loss']}", va="center", ha="right", fontsize=6.5)
    b.set_yticks(yy, [f"{nm}\n(n = {d['n']})" for nm, d in grp], fontsize=6.3); b.axvline(0, color="black", lw=0.6); b.set_xlim(-8, 11)
    b.set_xlabel("Edges gained (+) or lost (−)\nrelative to HydroRIVERS"); plabel(b, "b", x=-0.3)
    print("FS3", pv[["普通边数", "HydroRIVERS一致数", "GRIT主汊一致数", "GRIT任一汊先达一致数"]].to_dict("index"), k)
    save(fig, "FS3_plain_lake_variants")


def cost_rows():
    g = rd(R11 / "成本映射设置网格.csv"); g = g[g["计入16种设置"] == "是"].copy(); assert len(g) == 16
    return g


def fs4():
    g = cost_rows().sort_values("主份额一致单元数").reset_index(drop=True)
    labs = []
    for _, r in g.iterrows():
        cand = "all nodes" if r["候选集"] == "Z-nodes" else f"rivers ≥{int(r['河道阈值km2']):,} km² + dams"
        labs.append(f"{cand}; k = {int(r['k']):,}; {int(r['分辨率m']):,} m" + ("; area in m²" if r["U单位"] == "m2" else ""))
    fig, ax = plt.subplots(figsize=(W2 * 0.95, 3.6)); x = np.arange(len(g))
    ax.bar(x, g["主份额一致单元数"], color=[C_LCN if c == "Z-nodes" else C_LC for c in g["候选集"]], width=0.7)
    for xx, c in zip(x, g["候选集"]):
        if c == "Z-nodes": ax.bar(xx, g.loc[xx, "主份额一致单元数"], color="none", hatch="..", edgecolor="white", linewidth=0, width=0.7)
    for xx, v in zip(x, g["主份额一致单元数"]): ax.text(xx, v + 3, str(int(v)), ha="center", fontsize=6.3)
    fa = int(g["同分辨率首达一致数"].max()); ax.axhline(219, color=C_FIRST, lw=1.2); ax.text(len(g) - 0.5, 224, "First arrival, 1 km grid (219)", color=C_FIRST, fontsize=6.5, ha="right")
    ax.set_xticks(x, labs, rotation=60, ha="right", fontsize=5.8); ax.set_ylabel("Units with agreeing dominant node (of 297)"); ax.set_ylim(0, 260)
    ax.legend(handles=[Patch(color=C_LC, label="Least cost, candidates = rivers and dams"), Patch(facecolor=C_LCN, edgecolor="white", hatch="..", label="Least cost, candidates = all retained nodes")], loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=6.3)
    print("FS4", g["主份额一致单元数"].tolist())
    save(fig, "FS4_cost_settings")


def sens():
    t = (R2 / "5_结果/自动规则说明.md").read_text(encoding="utf-8")
    def grab(sym):
        m = re.search(rf"- {sym} = ([^→]+)→ ([^；;\n]+)", t)
        a = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(1))]; b = [float(v) for v in re.findall(r"\d+\.?\d*", m.group(2))]
        assert len(a) == len(b), (sym, a, b); return a, b
    return grab("f"), grab("ε₀"), grab("D_cross")


def fs5():
    inv = rd(R2 / "5_结果/人工环节盘点表.csv"); cnt = inv.分类.value_counts()
    (fx, fy), (ex, ey), (dx, dy) = sens()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2 * 0.95, 2.7), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.35})
    order = [("可直接参数化", "Rewritten as parameters", C_THIS), ("需要新规则", "Replaced by new rules", "#5B9BC9"), ("只能保留为人工", "Remain manual", C_REF)]
    left = 0
    for k, nm, col in order:
        v = int(cnt.get(k, 0)); a.barh(0, v, left=left, color=col, height=0.5); a.text(left + v / 2, 0, str(v), ha="center", va="center", color="white", fontsize=8, fontweight="bold"); left += v
    a.legend(handles=[Patch(color=c_, label=n_) for _, n_, c_ in order], loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=1, fontsize=6.5)
    a.set_xlim(0, 36); a.set_yticks([]); a.set_ylim(-0.5, 1.7); a.set_xlabel(f"Manual or basin-specific steps (n = {len(inv)})"); a.spines["left"].set_visible(False)
    plabel(a, "a", x=-0.02, y=1.03)
    b.plot(np.array(fx) / 0.095, fy, "-o", color=C_THIS, ms=3.5, label="Outlet-chain coefficient (default 0.095)")
    b.plot(np.array(ex) / 0.05, ey, "-s", color=C_SNAP, ms=3.5, label="Area-increment tolerance (default 0.05)")
    b.plot(np.array(dx) / 5, dy, "-^", color="#44AA99", ms=3.5, label="Cross-type merging distance (default 5 km)")
    b.axhline(99, color=C_REF, ls=":", lw=0.8); b.text(4.9, 99.1, "99% target", fontsize=6.3, color="#555555", ha="right")
    b.set_xscale("log"); b.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"]); b.set_xlabel("Parameter value / default value"); b.set_ylabel("Spill-edge agreement with\nnational reference (%)")
    b.legend(fontsize=6, loc="lower right"); plabel(b, "b", x=-0.2, y=1.03)
    print("FS5", dict(cnt), fy, ey, dy)
    save(fig, "FS5_manual_steps_sensitivity")


def fs6():
    s17 = rd(R17 / "烧切方案对照_汇总.csv").set_index("组合")
    d17 = rd(R17 / "烧切方案对照.csv")
    assert len(s17) == 4 and len(d17) == 28 and (s17["六项门槛全通过流域数"] == 7).all()
    d17["en"] = d17["流域"].map(EN)
    assert not d17["en"].isna().any()

    d = rd(Q3 / "多臂硬门槛与节点解析对照.csv").set_index("臂")
    arms = [
        ("A", "Graded burning (adopted)"),
        ("Ar", "Graded burning,\nseparate execution"),
        ("B20", "Uniform deep burning"),
        ("B6", "Uniform shallow burning"),
        ("C", "No burning"),
        ("D", "Graded, no profile\nmonotonization"),
    ]
    gates = [
        ("四主干全部入海", "Four main stems\nreach the sea"),
        ("无北界泄流", "No leak across\nthe northern edge"),
        ("无非海洋终点高汇流", "No high-accumulation\ninland terminal"),
        ("解析>=419", "Resolved nodes\n≥419"),
        ("未解析<=19", "Unresolved nodes\n≤19"),
        ("D8_SINK<=1", "Inland sinks\n≤1"),
        ("门槛全过", "All gates\npassed"),
    ]

    fig = plt.figure(figsize=(W2 * 0.96, 5.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.10, 1.18], hspace=0.58)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    # ---- Panel (a): Global pipeline, 7 basins (same conditioning chain) ----
    basins_ord = (
        d17[d17["组合"] == "d0_0"]
        .sort_values("弃水边与基准相同比例")["en"]
        .tolist()
    )
    piv = d17.pivot(index="en", columns="组合", values="弃水边与基准相同比例") * 100.0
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

    for code, lbl, col, mk, dx, sz in schemes:
        vals = piv.loc[basins_ord, code].values
        ax_a.scatter(x_bas + dx, vals, color=col, marker=mk, s=sz, edgecolor="white", linewidths=0.45, zorder=4)
        mean_v = 100.0 * float(s17.loc[code, "弃水边与基准相同比例_均值"])
        ax_a.scatter([x_mean + dx], [mean_v], color=col, marker=mk, s=sz * 1.45, edgecolor="black", linewidths=0.55, zorder=5)

    # Key direct value labels in Panel (a)
    idx = {b: i for i, b in enumerate(basins_ord)}
    ax_a.text(idx["Chao Phraya"] + 0.17, piv.loc["Chao Phraya", "d0_0"] - 2.3, "56.0%", ha="center", va="top", fontsize=6.0, color=C_STRUCT, fontweight="bold")
    ax_a.text(idx["Rhine"] + 0.17, piv.loc["Rhine", "d0_0"] - 2.3, "67.2%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)
    ax_a.text(idx["Rhine"], piv.loc["Rhine", "d6_6"] + 2.1, "81.7%", ha="center", va="bottom", fontsize=6.0, color="#9E5E00")
    ax_a.text(idx["Columbia"] + 0.17, piv.loc["Columbia", "d0_0"] - 2.3, "84.0%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)
    ax_a.text(idx["Po"] + 0.17, piv.loc["Po", "d0_0"] - 2.3, "93.2%", ha="center", va="top", fontsize=6.0, color=C_STRUCT)

    # Means on right column
    m_deep = 100.0 * float(s17.loc["d20_20", "弃水边与基准相同比例_均值"])
    m_shal = 100.0 * float(s17.loc["d6_6", "弃水边与基准相同比例_均值"])
    m_none = 100.0 * float(s17.loc["d0_0", "弃水边与基准相同比例_均值"])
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

    # ---- Panel (b): Yangtze chains (gate matrix) ----
    ypos = [0.0] + [-1.55 - k for k in range(len(arms) - 1)]
    for y0, (k, nm) in zip(ypos, arms):
        for j, (c, _) in enumerate(gates):
            ok = bool(d.loc[k, c])
            allcol = (j == len(gates) - 1)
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

    print("FS6_global_means", {k: round(100 * float(s17.loc[k, "弃水边与基准相同比例_均值"]), 2) for k in ("d20_20", "d6_6", "d0_0")})
    print("FS6_yangtze", d.loc[[a_[0] for a_ in arms], [g[0] for g in gates]].astype(int).to_dict("index"))
    save(fig, "FS6_burning_schemes")


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["fs1", "fs2", "fs3", "fs4", "fs5", "fs6"]): globals()[w]()
