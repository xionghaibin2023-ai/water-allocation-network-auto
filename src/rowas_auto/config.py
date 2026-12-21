"""Default basin-agnostic configuration for automated water-allocation network construction.

All parameters are expressed as physical quantities, dimensionless ratios, or cell counts,
with no basin names, node names, or hardcoded coordinates.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULT_CONFIG = {
    "grid": {
        "cell_m": 240.0,                 # Equal-area analysis grid spacing (m)
        "crs": "auto_laea",              # Basin-centered Lambert Azimuthal Equal-Area projection
        "buffer_km": 10.0,               # DEM clip buffer outside basin boundary (km)
    },
    "conditioning": {
        "sea_level_m": 0.0,              # Elevation threshold (m) for edge-connected sea mask
        "sea_mode": "edge",              # Ocean mask definition: "edge" (NoData or <= sea_level_m
                                         # connected to window edge), "ocean_anchor" (connected to
                                         # edge NoData only), or "coastline" (outside HydroSHEDS land
                                         # polygons; adopted in production configs/default_config.json)
        "edge_outlet_max_elev_m": 5.5,   # Coastal cells adjacent to ocean with elev < threshold become outlets
        "edge_outlet_dilate_cells": 15,  # Ocean-mask dilation iterations for coastal search
        "burn_depth_by_grade_m": {"1": 20.0, "2": 20.0, "3": 20.0, "4": 6.0, "5": 6.0},
        "boundary_wall_m": 50.0,         # Elevation wall (m) added one cell outside basin boundary (0 disables)
        "boundary_wall_sea_exempt_km": 2.0,    # Exempt boundary wall within this distance of sea/outlets (km)
        "boundary_wall_mouth_exempt_km": 0.0,  # Exempt boundary wall around basin mouth point (km; 10.0 in production)
        "mouth_channel_max_km": 0.0,           # Least-cost mouth-to-sea channel search radius (km; 100.0 in production)
        "mouth_channel_elev_weight_m": 1.0,    # Elevation weight (m) in mouth-channel cost = step * (1 + elev / weight)
        "mouth_channel_tiers_km": [],          # Escalating fallback channel search radii (km; [200, 300, 400] in production)
        "mouth_channel_tier_max_elev_m": 5.5,  # Max DEM elevation (m) accepted along a fallback estuary channel
        "mouth_clip_extend_km": 0.0,           # Clip-window extension around basin mouth (km; 30.0 in production)
        "mouth_connect_max_km": 0.0,           # Direct straight-line river-tip-to-coast connector limit (0 disables)
        "estuary_max_dist_to_sea_km": 160.0,   # Audit-only tidal/estuary mask max distance to ocean (km)
        "estuary_max_elev_m": 100.0,           # Audit-only tidal/estuary mask max elevation (m)
    },
    "snap": {
        "rule": "C20_O3",                # Adopted rule: +-20% area-guided snapping + order >= 3 filter for
                                         # unattributed sections; alternative "MAX_ACC" takes highest accumulation
        "c20_radius_m": 5000.0,          # Search radius for C20_O3 snapping (m)
        "area_tol_frac": 0.20,           # Relative catchment-area tolerance (20%)
        "no_area_min_order": 3,          # Minimum Strahler order for sections without reported area
        "o3_sections_only": True,        # Apply Strahler-order filter to section nodes only
        "stream_min_km2": 10.0,          # Minimum drainage area of candidate stream cells (km^2)
        "radius_m": 3000.0,              # Search radius for MAX_ACC and Tier-2/Tier-3 re-attachment (m)
        "min_acc_km2": 57.6,             # Minimum accumulation for MAX_ACC (1,000 cells at 240 m)
    },
    "tiers": {
        "t2_river_support_cells": 2,     # River-mask dilation radius (cells) for Tier-2 support
        "t2_min_acc_cells": 1,           # Minimum accumulation (cells) for Tier-2/Tier-3 snapping
        "t3_max_path_km": 720.0,         # Max headwater trace length (3,000 cells at 240 m)
        "t3_high_conf_path_km": 96.0,    # High-confidence headwater trace threshold (400 cells at 240 m)
        "trace_limit_steps": 2_000_000,  # Safety step cap for D8 tracing
        "isolate_outside_zones": True,   # Classify nodes falling outside all zones as Tier-4 isolated
    },
    "dedup": {
        "enabled": True,
        "max_incr_area_frac": 0.05,      # Max incremental drainage area ratio between consolidated nodes
        "same_site_max_cells": 2.0,      # Max distance (cells) for merging same-type duplicate nodes
        "reservoir_section_max_km": 5.0, # Max distance (km) for reservoir-section consolidation
        "outlet_chain_frac_of_zone_scale": 0.095,  # Outlet-chain merge radius as fraction of median zone scale
        "outlet_chain_max_km_cap": None, # Optional upper cap (km) on outlet-chain radius
        "require_name_match": False,     # Require matching normalized base names for cross-type merges
        "name_assisted": False,          # Allow same-type merges up to reservoir_section_max_km on matching names
        "max_rounds": 10,                # Max iterative consolidation rounds
    },
    "zone_outlets": {
        "derive": False,                 # Automatically derive zone outlets when absent from input nodes
        "min_share_of_zone_max": 0.25,   # Retain multi-outlets with acc >= 25% of zone maximum outlet
        "min_acc_km2": 57.6,             # Minimum accumulation (km^2) for derived zone outlets
    },
    "terminals": {
        "basin_terminal": "SEA",         # Default basin terminal ("SEA" for exorheic, "SINK" for endorheic)
        "secondary_endorheic_min_up_km2": 0.0,  # Min upland area (km^2) for secondary endorheic sinks (57.6 in production)
        "hybas_endo_sink_trigger": 0,    # HydroBASINS level (1-12) for ENDO=2 sink trigger (0 disables; 12 in production)
        "sink_to_basin_terminal": True,  # Route inland/anomalous sinks to basin terminal with review note
        "isolated_to_basin_terminal": True,
        "sea_relation_min_share": 0.0,   # Min unit share for direct unit-to-sea relation
        "sea_relation_min_cells": 1,     # Min pixel count for direct unit-to-sea relation
    },
    "gates": {
        "top_k_trunk": 4,                # G1: top-k highest-accumulation resolved nodes must reach terminal
        "outside_leak_max_frac": 0.01,   # G2: outside-basin non-ocean leakage < 1% of global max accumulation
        "non_ocean_abs_cells": 1_000_000,  # G3: absolute non-ocean terminal cap (cells)
        "non_ocean_rel_frac": 0.05,      # G3: relative non-ocean terminal cap (fraction of global max)
        "max_unresolved_frac": 0.05,     # G4: unresolved node fraction <= 5%
        "max_sink_nodes_frac": 0.0025,   # G5: D8_SINK node count <= max(1, floor(0.25% * n_input))
    },
}


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load configuration starting from DEFAULT_CONFIG, with optional JSON file and dict overrides."""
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
