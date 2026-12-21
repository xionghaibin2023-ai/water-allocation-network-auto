# Automated Construction and Multi-Basin Evaluation of Water-Allocation Networks From Global Open Data

Source code and evaluation suite accompanying the *Water Resources Research* manuscript:

> Haibin Xiong, Yanfeng Di, Xiaoyu Guo, Liang Ren, Pengfei Lin, Jinjun You, Rongkang Yu, Danni Lin, and Ziyao Wang (2026). *Automated Construction and Multi-Basin Evaluation of Water-Allocation Networks From Global Open Data*. Submitted to *Water Resources Research* (AGU).

- **Repository**: [https://github.com/xionghaibin2023-ai/water-allocation-network-auto](https://github.com/xionghaibin2023-ai/water-allocation-network-auto)
- **Release**: `v1.0.2`
- **License**: MIT License (code only; see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md))

---

## Overview

`rowas_auto` implements a rule-based, non-calibrated workflow for constructing hydrologically consistent water-allocation networks from public global datasets. Using a single fixed parameter set (`configs/default_config.json`), the pipeline links administrative computing units to river-reservoir control nodes, enforces directed acyclic routing, and preserves pixel-level area conservation across four terminal classes.

### Core Workflow

1. **Four Public Global Inputs** (plus HydroLAKES strictly for hydrographic conditioning):
   - **DEM**: GEDTM30 v1.2.0 (240 m global digital elevation model)
   - **River Network**: HydroRIVERS v1.0
   - **Reservoirs / Barriers**: Global Dam Watch (GDW) v1.0 in-channel reservoirs (≥ 10 million m³)
   - **Computing Units**: HydroBASINS v1c intersected with geoBoundaries CGAZ ADM2 administrative boundaries (dissolving sliver fragments < 5 km²)
   - **Lake Conditioning**: HydroLAKES v1.0 (used strictly during DEM conditioning)

2. **Fixed Parameter Set (`configs/default_config.json`)**:
   - **240 m LAEA Grid**: Basin-centered Lambert Azimuthal Equal-Area projection (`cell_m = 240.0`, `buffer_km = 10.0`).
   - **Graded Stream Burning & Conditioning**: 20.0 m burn depth for stream grades 1–3 and 6.0 m for grades 4–5; 50.0 m basin boundary wall (`boundary_wall_m = 50.0`); `coastline` sea mode (`sea_mode = "coastline"`).
   - **Dual-Trigger Endorheic Sinks**: HydroBASINS level 12 `ENDO = 2` (`hybas_endo_sink_trigger = 12`) and secondary endorheic sinks (≥ 57.6 km² upstream area).
   - **Node Snapping (`C20_O3`)**: Area-guided snapping within 5,000 m (`area_tol_frac = 0.2`, `no_area_min_order = 3`) and fallback stream snapping within 3,000 m (`min_acc_km2 = 57.6`).
   - **Four-Way Pixel Conservation Update**: Partitioning every valid land pixel into retained network nodes (`NODE`), sea (`SEA`), endorheic terminal sinks (`ENDO`), and cross-divide clipping-edge cells (`SINK`) with `SHIFT_SEA_TO_ENDO = True`.

3. **Three Linked Outputs**:
   - `nodes.gpkg`: GeoPackage of consolidated control nodes (retained GDW reservoirs and derived zone outlets).
   - `spill_dag.csv`: Acyclic node-to-node routing table with maximum out-degree ≤ 1.
   - `unit_node_shares.csv`: Four-way pixel-conserving mapping between computing units and downstream nodes or terminal sinks.

---

## Repository Structure

```text
water-allocation-network-auto/
├── CITATION.cff
├── LICENSE
├── NOTICE.md
├── README.md
├── environment.yml
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── basins_28.csv
│   ├── default_config.json
│   └── paths.example.json
├── src/
│   └── rowas_auto/
│       ├── __init__.py
│       ├── build.py
│       ├── config.py
│       ├── gates.py
│       ├── grid.py
│       ├── network.py
│       ├── nodes.py
│       ├── paths.py
│       ├── pipeline.py
│       ├── terminal_rule.py
│       └── zones.py
├── scripts/
│   ├── pipeline/
│   │   ├── 01_build_computing_units.py
│   │   ├── 02_prepare_nodes.py
│   │   ├── 03_build_and_audit_network.py
│   │   ├── 04_summarize_and_package.py
│   │   ├── 05_reconstruct_unit_geometry.py
│   │   ├── common.py
│   │   └── run_guard.py
│   ├── evaluation/
│   │   ├── eval_burning_sensitivity.py
│   │   ├── eval_conservation_audit.py
│   │   ├── eval_landscape_and_scale.py
│   │   ├── eval_least_cost_benchmark.py
│   │   └── eval_shapley_and_benchmarks.py
│   └── figures/
│       ├── f1_helpers/
│       │   ├── easyplot_composite_py.py
│       │   ├── easyplot_hierarchy_py.py
│       │   ├── export_roadmap_editable.py
│       │   ├── geo_25d_primitives.py
│       │   ├── hybrid_layer_composer.py
│       │   └── patterns_usgs.svg
│       ├── fig_f1_export_clean_f5a.py
│       ├── fig_f1_make_band_d.py
│       ├── fig_f1_workflow.py
│       ├── fig_f2_yangtze.py
│       ├── fig_f3_basins.py
│       ├── fig_f4_yangtze_agreement.py
│       ├── fig_f5_yangtze_map.py
│       ├── fig_f6_mapping.py
│       ├── fig_f7_holdout.py
│       ├── fig_f8_samerule.py
│       ├── fig_f9_types_area.py
│       ├── fig_fs1_burning.py
│       ├── fig_fs2_sensitivity.py
│       ├── fig_fs3_cost.py
│       ├── fig_fs4_5_sea_endorheic.py
│       ├── fig_fs6_plain_lake.py
│       ├── fig_fs7_34_basin_atlas.py
│       ├── fig_style_tierb_eval.py
│       ├── fig_style_v4.py
│       └── fig_style_v5_eval.py
└── tests/
    └── smoke_po_basin.py
```

---

## Installation

Python ≥ 3.10 is required. Create the Conda environment from `environment.yml` (Python 3.11) and install `rowas_auto` in editable mode:

```bash
conda env create -f environment.yml
conda activate wan-auto
pip install -e .
```

Core dependencies include `geopandas`, `pyogrio`, `rasterio`, `shapely`, `networkx`, `numpy`, `pandas`, `scipy`, `matplotlib`, `pillow`, `psutil`, and `whitebox==2.3.6`.

---

## Data Path Configuration

All machine-specific paths are resolved dynamically via environment variables or CLI arguments in `src/rowas_auto/paths.py` (see `configs/paths.example.json` for the expected directory layout):

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `WAN_DATA_ROOT` | `./data/public_inputs` | Root directory containing upstream global datasets (`gedtm30/`, `hydrorivers/`, `hydrobasins/`, `hydrolakes/`, `gdw/`, `geoboundaries/`) |
| `WAN_WORK_ROOT` | `./work` | Scratch directory for intermediate basin grids and conditioning layers |
| `WAN_OUTPUT_ROOT` | `./outputs` | Output directory for derived network packages and audit reports |

Optional per-dataset overrides (`WAN_GEDTM_TIF`, `WAN_HYDRORIVERS_DIR`, `WAN_HYDROBASINS_DIR`, `WAN_HYDROLAKES_ZIP`, `WAN_GDW_SHP`, `WAN_CGAZ_ADM2_GPKG`, `WAN_GB_LICENSE_CSV`, `WAN_BASINS_GPKG`, `WAN_GRIT_GPKG`, `WAN_OSM_GPKG`) are also supported by `DataPaths` and `scripts/pipeline/common.py`. If `WAN_BASINS_GPKG` is omitted, basin boundaries are dissolved automatically from HydroBASINS v1c level-6 polygons using `main_bas_id` in `configs/basins_28.csv`.

Example setup on Linux/macOS (Bash) and Windows (PowerShell):

```bash
# Linux / macOS
export WAN_DATA_ROOT=/path/to/public_inputs
export WAN_WORK_ROOT=/path/to/work
export WAN_OUTPUT_ROOT=/path/to/outputs
```

```powershell
# Windows PowerShell
$env:WAN_DATA_ROOT = "/path/to/public_inputs"
$env:WAN_WORK_ROOT = "/path/to/work"
$env:WAN_OUTPUT_ROOT = "/path/to/outputs"
```

---

## Full Multi-Basin Pipeline Commands

After downloading the four public global inputs under `WAN_DATA_ROOT` (see `configs/paths.example.json`), run the four sequential pipeline stages for any basin slug listed in `configs/basins_28.csv` (e.g., `08_Po`):

```bash
python scripts/pipeline/01_build_computing_units.py 08_Po
python scripts/pipeline/02_prepare_nodes.py 08_Po
python scripts/pipeline/03_build_and_audit_network.py 08_Po --bases HR
python scripts/pipeline/04_summarize_and_package.py
```

---

## Quickstart

### 1. Reconstruct Po Basin (`08_Po`) Computing-Unit Geometries

Because raw HydroBASINS polygons are not redistributed in this repository or on Zenodo, `scripts/pipeline/05_reconstruct_unit_geometry.py` rebuilds `units.gpkg` locally from the published `unit_codes.csv` using your local copies of HydroBASINS v1c and geoBoundaries CGAZ ADM2:

```bash
python scripts/pipeline/05_reconstruct_unit_geometry.py --unit-codes /path/to/zenodo_main/basins_27/08_Po/unit_codes.csv --hydrobasins /path/to/public_inputs/hydrobasins/hybas_eu_lev01-12_v1c.zip --geoboundaries /path/to/public_inputs/geoboundaries/geoBoundariesCGAZ_ADM2.gpkg --out outputs/08_Po_units.gpkg
```

Pass `--overwrite` to atomically replace an existing `.gpkg` output file.

### 2. Audit Conservation and DAG Integrity Across All 27 Published Basins

Verify DAG acyclicity, out-degree ≤ 1, four-way pixel conservation (`CELLS / total_cells == SHARE`, `max_share_dev < 1e-10`, and exact total valid-land-pixel closure against `audit.json`), zero ShareAlike leakage, HydroSHEDS Exhibit B clauses, and all 6 consecutive topological gates (`G1`–`G6`) across the published Zenodo Main Data Layer:

```bash
python scripts/evaluation/eval_conservation_audit.py --basins-dir /path/to/zenodo_main/basins_27 --min-basins 27
```

### 3. Run Offline Smoke and Hygiene Verification

Run `tests/smoke_po_basin.py` to compile all tracked Python files in-memory, run AST import-integrity checks, verify `rowas_auto` imports and `SHIFT_SEA_TO_ENDO = True`, audit full-repository English & path hygiene (scanning all tracked files including `.svg` for zero Chinese characters, zero hardcoded paths/secrets, zero internal run tokens, and zero non-consecutive legacy gate references), validate `configs/basins_28.csv`, and verify the Shapley decomposition module:

```bash
python tests/smoke_po_basin.py
```

To include live verification against the extracted Zenodo Main Data Layer and local Po Basin geometry reconstruction (including overwrite-guard verification):

```bash
python tests/smoke_po_basin.py --zenodo-main-dir /path/to/zenodo_main --hybas-eu /path/to/public_inputs/hydrobasins/hybas_eu_lev01-12_v1c.zip --cgaz-adm2 /path/to/public_inputs/geoboundaries/geoBoundariesCGAZ_ADM2.gpkg
```

---

## Companion Zenodo Datasets

Two companion data archives are published on Zenodo:

1. **Main Data Layer** (DOI: [10.5281/zenodo.25468860](https://doi.org/10.5281/zenodo.25468860)):
   - Full derived network packages (`nodes.gpkg`, `spill_dag.csv`, `unit_node_shares.csv`, `unit_codes.csv`, `audit.json`, `LICENSE.txt`) for the **27 non-Chinese study basins** (`configs/basins_28.csv`, `published_in_main_zenodo = True`; the 28th study basin in the 28-basin atlas, `fig_fs7_34_basin_atlas.py`, is the global-input Yangtze network reproducible from public inputs), released under **CC BY 4.0** pursuant to written HydroSHEDS permission dated 3 November 2026.
   - **Chinese 6-basin aggregate summaries** (Yangtze controlled benchmark plus 5 out-of-sample Chinese basins: Pearl, Huai, Hai, Songliao, and Yellow; basin- and secondary-zone-level summaries only, zero institutional node tables).

2. **Supplementary Diagnostic Layers** (DOI: [10.5281/zenodo.25468971](https://doi.org/10.5281/zenodo.25468971)):
   - **Layer A (GRIT)**: `CC BY-NC 4.0`
   - **Layer B (OpenStreetMap)**: `ODbL 1.0`
   - **Layer C (ShareAlike Administrative Boundaries)**: `CC BY-SA 2.0 / ODbL 1.0`

---

## Data Licensing & HydroSHEDS Attribution

**No upstream geospatial or hydrological datasets are redistributed in this code repository.** Specifically, no HydroSHEDS (HydroRIVERS / HydroBASINS), GEDTM30, GDW, HydroLAKES, geoBoundaries, GRIT, OpenStreetMap, GRDC, GSIM, ADHI, MERIT Hydro, MERIT-IHU, or restricted institutional IWHR datasets are included here.

- **Public Upstream Data**: Users must download all upstream public datasets from their respective original repositories and comply with each provider's license and citation terms.
- **HydroSHEDS Attribution**: The verbatim HydroSHEDS Exhibit B attribution statement is provided in [NOTICE.md](NOTICE.md) and inside every companion Zenodo archive. Users reproducing or extending HydroSHEDS-derived products must cite:
  - Lehner, B., Verdin, K., & Jarvis, A. (2008). New global hydrography derived from spaceborne elevation data. *Eos, Transactions American Geophysical Union*, 89(10), 93–94.
  - Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. *Hydrological Processes*, 27(15), 2171–2186.
- **Institutional IWHR Reference Benchmarks**: Access to restricted institutional IWHR reference networks and benchmarks used for Yangtze evaluation is governed by IWHR data-sharing rules. Inquiries should be directed to the Water Allocation Division, China Institute of Water Resources and Hydropower Research (IWHR), via `youjj@iwhr.com`.

---

## Citation

If you use this software or workflow, please cite the accompanying *Water Resources Research* manuscript and this repository (see `CITATION.cff`):

```bibtex
@software{xiong2026rowasauto,
  author  = {Xiong, Haibin and Di, Yanfeng and Guo, Xiaoyu and Ren, Liang and Lin, Pengfei and You, Jinjun and Yu, Rongkang and Lin, Danni and Wang, Ziyao},
  title   = {Automated Construction and Multi-Basin Evaluation of Water-Allocation Networks From Global Open Data},
  year    = {2026},
  version = {1.0.2},
  url     = {https://github.com/xionghaibin2023-ai/water-allocation-network-auto},
  license = {MIT}
}
```

---

## Contact

Corresponding authors:
- **Pengfei Lin**: `linpf@iwhr.com`
- **Jinjun You**: `youjj@iwhr.com`

State Key Laboratory of Water Cycle and Water Security, China Institute of Water Resources and Hydropower Research (IWHR).
