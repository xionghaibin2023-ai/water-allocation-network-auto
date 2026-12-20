# -*- coding: utf-8 -*-
"""build_network 默认配置。所有参数与流域无关：只含物理量、比例和像元倍数，不含流域名、节点名或坐标。

参数来源（详见 5_结果/自动规则说明.md）：
- "S16" 表示取自长江 S16 复现包的现行值（已改写为与分辨率无关的物理量或比例）；
- "S16校准" 表示用长江 S16 审定成果反推的取值，迁移到境外流域时应做敏感性分析；
- "文献" 表示取自外部方法（GRIT 面积容差等）。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULT_CONFIG = {
    "grid": {
        "cell_m": 240.0,                 # S16：240 m 等积网格
        "crs": "auto_laea",              # 以流域质心为中心的 Lambert 等积方位投影
        "buffer_km": 10.0,               # S16：DEM 按流域边界外扩 10 km 裁剪
    },
    "conditioning": {
        "sea_level_m": 0.0,              # S16：d0≤0 m 视为海面
        "sea_mode": "edge",              # 2026-11-03 追加：海面定义。edge = NoData 或 ≤ sea_level_m 且与读取窗口边界连通（R2–R7b 行为）；
                                         # coastline = HydroSHEDS 陆地面（build_network 的 land_paths）之外，与窗口无关；ocean_anchor = 只保留含边界连通 NoData 的块。
                                         # R3/R6b 正式取 coastline（第四轮评估：门槛 28/28、窗口稳健 28/28、出口 ±2% 25/28）
        "edge_outlet_max_elev_m": 5.5,   # S16：与外缘海侧 NoData 相邻且高程 <5.5 m 的像元设为排水出口
        "edge_outlet_dilate_cells": 15,  # S16：海面掩膜膨胀 15 圈（240 m 时约 3.6 km）定位海侧 NoData
        "burn_depth_by_grade_m": {"1": 20.0, "2": 20.0, "3": 20.0, "4": 6.0, "5": 6.0},  # S16：1–3 级深槽 20 m，4–5 级浅槽 6 m
        "boundary_wall_m": 50.0,         # 2026-10-29：流域边界外侧一圈加高 50 m，本流域水不能从裁剪边界流出（近海豁免）；0 = 关闭
        "boundary_wall_sea_exempt_km": 2.0,   # 距海面/海缘出口 2 km 内不加墙，保留真实河口
        "boundary_wall_mouth_exempt_km": 0.0, # R3 追加：流域出口点（build_network 的 mouth_ll）半径内不加墙；0 = 关闭（R2 行为）。R3 取 10（= buffer_km）
        "mouth_channel_max_km": 0.0,          # R3 追加（2026-10-30）：出海通道搜索半径；出口点离海 > boundary_wall_sea_exempt_km 时，求出口→海的最小代价路径并按 1 级烧切；0 = 关闭。R3 取 100
        "mouth_channel_elev_weight_m": 1.0,   # 出海通道代价：步长 × (1 + 高程/该值)，偏好低地
        "mouth_channel_tiers_km": [],         # R7b 追加（2026-11-03）：分级扩展出海搜索档位（km）；现行半径建不成通道时逐档放大
                                              # 外扩与搜索半径，第一个满足判据的档位采纳；[] = 关闭（现行行为）。R3/R6b 正式取 [200, 300, 400]
        "mouth_channel_tier_max_elev_m": 5.5, # R7b：扩展档采纳判据——通道最高 DEM 高程 ≤ 该值（低平水面湾，而非翻越陆地）。
                                              # 取值 = edge_outlet_max_elev_m（S16 海缘排水出口高程上限），只在扩展档使用
        "mouth_clip_extend_km": 0.0,          # R3 追加：出口点半径内并入裁剪范围（出口到 DEM 海面之间的陆地）；0 = 关闭。R3 取 30（= 海面判定窗口外扩 3×buffer_km）
        "mouth_connect_max_km": 0.0,     # 2026-10-29：河流线末端（度为 1 的端点）距最近海缘出口 ≤ 该值时烧切直线连通；默认关闭（长江上把主干拉到上游 69 km 的江面入海，见回收摘要）
        "estuary_max_dist_to_sea_km": 160.0,  # 河口区自动掩膜：距海 ≤ 160 km（S16校准：与长江河口区 IoU 0.848 的扫描最优）
        "estuary_max_elev_m": 100.0,          # 且高程 ≤ 100 m（S16校准，同上；位于扫描上沿，待确认）
    },
    "snap": {
        "rule": "C20_O3",                # R1 定稿：有面积者 GRIT 式 ±20% 重选、无面积者只吸附 ORD_STRA≥3 河段；"S16_MAX_ACC" 为 S16 口径
        "c20_radius_m": 5000.0,          # R1：吸附半径 5 km
        "area_tol_frac": 0.20,           # R1/GRIT：面积偏差 20%
        "no_area_min_order": 3,          # R1：无面积节点只吸附 ORD_STRA≥3（O3）
        "o3_sections_only": True,        # R1 口径：ORD_STRA 过滤只用于无面积的断面节点，无面积水库取最近河道（2026-10-29 对照 R1 后修正）
        "stream_min_km2": 10.0,          # C20_O3 候选河道像元：汇流 ≥ 10 km²（HydroRIVERS 河段定义门槛）
        "radius_m": 3000.0,              # S16_MAX_ACC 与 T2/T3：3 km 圆形搜索
        "min_acc_km2": 57.6,             # S16_MAX_ACC：1000 像元 × 0.0576 km²
    },
    "tiers": {
        "t2_river_support_cells": 2,     # S16：标准河流掩膜膨胀 2 圈作为"有河流支撑"
        "t2_min_acc_cells": 1,           # S16：T2/T3 搜索 acc≥1 的有效像元
        "t3_max_path_km": 720.0,         # S16：3000 步 × 240 m
        "t3_high_conf_path_km": 96.0,    # S16：400 步 × 240 m
        "trace_limit_steps": 2_000_000,  # S16
        "isolate_outside_zones": True,   # S16 近海闸门的通用化：节点不落在任何分区内即 T4 孤立
    },
    "dedup": {
        "enabled": True,
        "max_incr_area_frac": 0.05,      # S16校准：被并对的上下游区间增量面积 ≤ 5% 下游汇流面积
        "same_site_max_cells": 2.0,      # 同类水库重复记录：≤ 2 像元（240 m 时 480 m）
        "reservoir_section_max_km": 5.0, # S16：跨类降重建议档 5 km（用户审定值）
        "outlet_chain_frac_of_zone_scale": 0.095,   # S16校准：D_out = f × sqrt(分区面积中位数)；长江分区尺度 178.4 km → 16.95 km（S16 已并对最大 15.86 km、未并对最小 19.06 km）
        "outlet_chain_max_km_cap": None, # 可选上限（km），None 表示不设
        "require_name_match": False,     # 可选：跨类对要求基名一致（境外数据不可靠，默认关闭）
        "name_assisted": False,          # 可选：同类且基名一致的对放宽到 D_cross（默认关闭）
        "max_rounds": 10,                # 合并后重追，直到不再产生新合并
    },
    "zone_outlets": {
        "derive": False,                 # 输入节点不含分区出口时自动派生
        "min_share_of_zone_max": 0.25,   # 显著出口：出口像元 acc ≥ 25% × 该区最大出口 acc（S16校准）
        "min_acc_km2": 57.6,
    },
    "terminals": {
        "basin_terminal": "SEA",         # 外流流域的统一终端；内流流域设为 "SINK"
        "secondary_endorheic_min_up_km2": 0.0,  # 2026-11-03 采纳：流域面内次级内流末端（HydroRIVERS NEXT_DOWN=0、ENDORHEIC=1、
                                                # UPLAND_SKM ≥ 该值）也作终端汇；0 = 关闭。R3/R6b 正式取 57.6（= 1000 像元，与验证、分区出口门槛相同）
        "hybas_endo_sink_trigger": 0,    # 2026-11-04：HydroBASINS 层级（1–12）；流域面内 NEXT_DOWN=0、UPLAND_SKM ≥ 上一键、末端点落在该层级
                                         # ENDO=2（内流区的汇）单元内的 HydroRIVERS 末端也作终端汇（不看 ENDORHEIC）；0 = 关闭。正式取 12
        "sink_to_basin_terminal": True,  # 非海内陆汇：下游挂流域终端并标注复核（S16 东海人工接的通用化）
        "isolated_to_basin_terminal": True,
        "sea_relation_min_share": 0.0,   # 河网"单元→海"关系：单元内有直接入海像元即建关系（S16 东海证据表最小 7 像元/0.1%）
        "sea_relation_min_cells": 1,
    },
    "gates": {
        "top_k_trunk": 4,                # G1：汇流量前 k 的节点必须入海（S16 四主干的通用化）
        "outside_leak_max_frac": 0.01,   # G2：流域边界外非海终点的汇流量 < 1% 全域最大汇流
        "non_ocean_abs_cells": 1_000_000,# G3：S16 绝对门槛（像元）
        "non_ocean_rel_frac": 0.05,      # G3：S16 相对门槛
        "max_unresolved_frac": 0.05,     # G4/G5：未解析节点 ≤ 5%（S16：19/438=4.3%）
        "max_sink_nodes_frac": 0.0025,   # G6：D8_SINK 节点 ≤ max(1, floor(0.25% 节点))（S16：438 节点时 ≤1）
    },
}


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
    if overrides:
        _merge(cfg, overrides)
    return cfg


def _merge(base: dict, upd: dict) -> None:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
