"""Offline end-to-end verification suite for water-allocation-network-auto.

Checks:
  1. In-memory Python syntax compilation (compile()) of EVERY tracked .py file (no __pycache__ writes).
  2. Core package import (rowas_auto) and four-way conservation flag (SHIFT_SEA_TO_ENDO=True).
  3. Full-repository static hygiene gate on tracked files (git ls-files, including .svg):
     zero Windows/Unix home paths, loopback proxy URLs, credentials, or raw geospatial binaries.
     Optional extra local denylist regexes can be passed via WAN_EXTRA_DENYLIST (semicolon-separated).
  4. Optional live 27-basin Zenodo Main Data Layer audit (--zenodo-main-dir): DAG acyclicity,
     out-degree <= 1, four-way pixel conservation (1:1 unit coverage & CELLS/SHARE consistency),
     zero ShareAlike leakage, HydroSHEDS Exhibit B clauses, and 6/6 gates PASS.
  5. Optional live geometry reconstruction test (--hybas-eu & --cgaz-adm2): runs
     05_reconstruct_unit_geometry.py on Po Basin unit_codes.csv in an isolated temp dir
     and verifies 46/46 units reconstructed with 0 missing / 0 extra and area match < 0.05%.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

GENERIC_FORBIDDEN = [
    (r"(?<![A-Za-z])[A-Za-z]:[/\\]", "Windows hardcoded drive path"),
    (r"(?:/Users/|/home/)[A-Za-z0-9._-]+/", "Hardcoded Unix home directory"),
    (r"127\.0\.0\.1:\d{2,5}", "Hardcoded loopback port"),
    (r"gh[po]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", "Potential API or GitHub token"),
    (r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY", "Private key header"),
]
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".cff", ".csv", ".svg", ".gitignore"}
FORBIDDEN_DATA_EXTS = {".tif", ".tiff", ".vrt", ".gpkg", ".shp", ".shx", ".dbf", ".geojson", ".pkl", ".zip", ".parquet", ".nc", ".npy", ".npz", ".qgz"}
IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", "outputs", "work", "data"}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def list_repo_files() -> list[Path]:
    """Return git-tracked files when inside a git repo (so outputs/ & .venv/ never break checks)."""
    if (REPO_ROOT / ".git").exists():
        r = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r.returncode == 0 and r.stdout.strip():
            return sorted(REPO_ROOT / ln.strip() for ln in r.stdout.splitlines() if ln.strip() and (REPO_ROOT / ln.strip()).is_file())
    files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if p.is_file() and not (set(p.relative_to(REPO_ROOT).parts) & IGNORED_DIRS):
            files.append(p)
    return files


def check_syntax_and_imports(repo_files: list[Path]) -> int:
    py_files = [f for f in repo_files if f.suffix == ".py"]
    _require(len(py_files) > 0, "No Python files discovered to compile")
    for f in py_files:
        src = f.read_text(encoding="utf-8-sig")
        compile(src, str(f), "exec")
    import rowas_auto
    from rowas_auto import DEFAULT_CONFIG, SHIFT_SEA_TO_ENDO, build, gates, grid, network, nodes, pipeline, terminal_rule, zones
    _require(SHIFT_SEA_TO_ENDO is True, "SHIFT_SEA_TO_ENDO must be True")
    _require(DEFAULT_CONFIG["grid"]["cell_m"] == 240.0, "Unexpected default cell_m")
    _require(all(m is not None for m in (rowas_auto, build, gates, grid, network, nodes, pipeline, terminal_rule, zones)), "Missing rowas_auto submodule")
    return len(py_files)


def check_hygiene(repo_files: list[Path]) -> list[str]:
    patterns = list(GENERIC_FORBIDDEN)
    extra = os.environ.get("WAN_EXTRA_DENYLIST", "").strip()
    if extra:
        for raw in extra.split(";"):
            raw = raw.strip()
            if raw:
                patterns.append((raw, "Custom env denylist pattern"))

    issues: list[str] = []
    for p in repo_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.suffix.lower() in FORBIDDEN_DATA_EXTS:
            issues.append(f"Forbidden binary/geospatial file in code repo: {rel}")
        if p.suffix.lower() in TEXT_EXTS or p.name in ("LICENSE", ".gitignore"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat, label in patterns:
                m = re.search(pat, txt)
                if m:
                    # Skip regex definition lines inside this test file itself
                    if p.name == "smoke_po_basin.py" and pat in txt and m.group(0) in pat:
                        continue
                    issues.append(f"{label} in {rel}: {m.group(0)!r}")
    return issues


def check_po_basin(zenodo_main_dir: Path, hybas_eu: Path | None, cgaz_adm2: Path | None) -> dict:
    po_dir = zenodo_main_dir / "basins_27" / "08_Po"
    _require(po_dir.exists(), f"Expected Po Basin folder at {po_dir}")

    aud_script = REPO_ROOT / "scripts" / "evaluation" / "eval_conservation_audit.py"
    r = subprocess.run(
        [sys.executable, str(aud_script), "--basins-dir", str(zenodo_main_dir / "basins_27"), "--min-basins", "27"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    _require(r.returncode == 0, f"eval_conservation_audit failed:\n{r.stdout}\n{r.stderr}")
    res = {"conservation_audit": json.loads(r.stdout)}

    if hybas_eu and cgaz_adm2:
        rec_script = REPO_ROOT / "scripts" / "pipeline" / "05_reconstruct_unit_geometry.py"
        with tempfile.TemporaryDirectory(prefix="po_rebuilt_") as td:
            out_gpkg = Path(td) / "po_units_rebuilt.gpkg"
            r2 = subprocess.run(
                [
                    sys.executable, str(rec_script),
                    "--unit-codes", str(po_dir / "unit_codes.csv"),
                    "--hydrobasins", str(hybas_eu),
                    "--geoboundaries", str(cgaz_adm2),
                    "--out", str(out_gpkg),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            _require(r2.returncode == 0, f"Po geometry reconstruction failed:\n{r2.stdout}\n{r2.stderr}")
            stats = json.loads(r2.stdout)
            _require(stats["unit_count_table"] == 46, f"Unexpected unit count: {stats}")
            _require(stats["missing_units"] == 0 and stats["extra_units"] == 0, f"Reconstruction mismatch: {stats}")
            _require(stats["max_rel_area_diff"] < 0.0005, f"Area diff too large: {stats}")
            # Verify overwrite protection rejects duplicate write without --overwrite
            r3 = subprocess.run(
                [
                    sys.executable, str(rec_script),
                    "--unit-codes", str(po_dir / "unit_codes.csv"),
                    "--hydrobasins", str(hybas_eu),
                    "--geoboundaries", str(cgaz_adm2),
                    "--out", str(out_gpkg),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            _require(r3.returncode != 0, "Expected non-zero exit when --out exists without --overwrite")
            res["po_geometry_reconstruction"] = stats
            res["overwrite_guard_verified"] = True
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run offline verification suite for water-allocation-network-auto.")
    ap.add_argument("--zenodo-main-dir", type=Path, default=None, help="Optional extracted Zenodo Main Data Layer directory")
    ap.add_argument("--hybas-eu", type=Path, default=None, help="Optional local hybas_eu_lev01-12_v1c.zip for Po reconstruction test")
    ap.add_argument("--cgaz-adm2", type=Path, default=None, help="Optional local geoBoundariesCGAZ_ADM2.gpkg for Po reconstruction test")
    args = ap.parse_args()

    repo_files = list_repo_files()
    n_py = check_syntax_and_imports(repo_files)
    print(f"[PASS] Compiled {n_py} tracked Python files in-memory and verified rowas_auto imports + SHIFT_SEA_TO_ENDO=True")

    issues = check_hygiene(repo_files)
    if issues:
        print("[FAIL] Hygiene issues found:")
        for it in issues:
            print("  -", it)
        raise SystemExit(1)
    print(f"[PASS] Full-repository hygiene check ({len(repo_files)} files incl. .svg): 0 drive/home paths, 0 secrets, 0 raw binaries")

    import pandas as pd
    b28 = pd.read_csv(REPO_ROOT / "configs" / "basins_28.csv")
    _require(len(b28) == 28, f"Expected 28 basins, got {len(b28)}")
    _require(int(b28["published_in_main_zenodo"].sum()) == 27, "Expected 27 non-Chinese basins in Main Zenodo")
    print("[PASS] configs/basins_28.csv verified (28 basins, 27 published in Zenodo Main Data Layer)")

    shap_script = REPO_ROOT / "scripts" / "evaluation" / "eval_shapley_and_benchmarks.py"
    r_sh = subprocess.run([sys.executable, str(shap_script)], capture_output=True, text=True, encoding="utf-8")
    _require(r_sh.returncode == 0, f"Shapley script failed: {r_sh.stderr}")
    sh_out = json.loads(r_sh.stdout)
    _require(abs(sh_out["vs_MERIT_Hydro_3arcsec"]["snapping_share_pct"] - 73.13) < 0.1, str(sh_out))
    _require(abs(sh_out["vs_HydroSHEDS_15arcsec"]["snapping_share_pct"] - 82.89) < 0.1, str(sh_out))
    print(f"[PASS] Shapley canonical check: MERIT={sh_out['vs_MERIT_Hydro_3arcsec']['snapping_share_pct']}%, HydroSHEDS={sh_out['vs_HydroSHEDS_15arcsec']['snapping_share_pct']}%")

    if args.zenodo_main_dir:
        po_res = check_po_basin(args.zenodo_main_dir, args.hybas_eu, args.cgaz_adm2)
        print("[PASS] Live Po Basin & 27-basin Zenodo verification:")
        print(json.dumps(po_res, indent=2))

    print("=== ALL OFFLINE SMOKE & HYGIENE CHECKS PASS ===")


if __name__ == "__main__":
    main()
