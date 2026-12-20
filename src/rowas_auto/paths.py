"""Environment- and CLI-driven input/output path resolver (zero hardcoded machine paths)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataPaths:
    data_root: Path
    work_root: Path
    output_root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root).resolve())
        object.__setattr__(self, "work_root", Path(self.work_root).resolve())
        object.__setattr__(self, "output_root", Path(self.output_root).resolve())

    @property
    def gedtm_tif(self) -> Path:
        return Path(
            os.environ.get(
                "WAN_GEDTM_TIF",
                self.data_root / "gedtm30" / "gedtm_rf_m_240m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif",
            )
        )

    @property
    def hydrorivers_dir(self) -> Path:
        return Path(os.environ.get("WAN_HYDRORIVERS_DIR", self.data_root / "hydrorivers"))

    @property
    def hydrobasins_dir(self) -> Path:
        return Path(os.environ.get("WAN_HYDROBASINS_DIR", self.data_root / "hydrobasins"))

    @property
    def hydrolakes_zip(self) -> Path:
        return Path(
            os.environ.get(
                "WAN_HYDROLAKES_ZIP",
                self.data_root / "hydrolakes" / "HydroLAKES_polys_v10_shp.zip",
            )
        )

    @property
    def hydrolakes_vsi(self) -> str:
        return f"/vsizip/{self.hydrolakes_zip.as_posix()}/HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp"

    @property
    def gdw_shp(self) -> Path:
        return Path(os.environ.get("WAN_GDW_SHP", self.data_root / "gdw" / "GDW_barriers_v1_0.shp"))

    @property
    def cgaz_adm2_gpkg(self) -> Path:
        return Path(
            os.environ.get(
                "WAN_CGAZ_ADM2_GPKG",
                self.data_root / "geoboundaries" / "geoBoundariesCGAZ_ADM2.gpkg",
            )
        )

    @property
    def gb_license_csv(self) -> Path:
        return Path(
            os.environ.get(
                "WAN_GB_LICENSE_CSV",
                self.data_root / "geoboundaries" / "geoBoundaries_licenses.csv",
            )
        )

    def hydrorivers_vsi(self, region: str) -> str:
        shp = (self.hydrorivers_dir / f"HydroRIVERS_v10_{region}_shp" / f"HydroRIVERS_v10_{region}.shp").resolve()
        if shp.exists():
            return str(shp)
        zp = (self.hydrorivers_dir / f"HydroRIVERS_v10_{region}_shp.zip").resolve()
        return f"/vsizip/{zp.as_posix()}/HydroRIVERS_v10_{region}_shp/HydroRIVERS_v10_{region}.shp"

    def hydrobasins_vsi(self, region: str, level: int) -> str:
        zp = (self.hydrobasins_dir / f"hybas_{region}_lev01-12_v1c.zip").resolve()
        return f"/vsizip/{zp.as_posix()}/hybas_{region}_lev{level:02d}_v1c.shp"


def resolve_paths(
    data_root: str | Path | None = None,
    work_root: str | Path | None = None,
    output_root: str | Path | None = None,
) -> DataPaths:
    return DataPaths(
        data_root=Path(data_root or os.environ.get("WAN_DATA_ROOT", REPO_ROOT / "data" / "public_inputs")).resolve(),
        work_root=Path(work_root or os.environ.get("WAN_WORK_ROOT", REPO_ROOT / "work")).resolve(),
        output_root=Path(output_root or os.environ.get("WAN_OUTPUT_ROOT", REPO_ROOT / "outputs")).resolve(),
    )
