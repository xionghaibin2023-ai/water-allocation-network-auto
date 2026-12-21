"""Offline end-to-end verification suite for water-allocation-network-auto.

Checks:
  1. In-memory Python syntax compilation (compile()) of EVERY tracked .py file (no __pycache__ writes)
     and AST lexical-scope verification ensuring zero undefined stdlib module attribute calls
     (e.g., calling shutil.which without importing shutil).
  2. Core package import (rowas_auto) and four-way conservation flag (SHIFT_SEA_TO_ENDO=True).
  3. Full-repository static hygiene gate on all tracked files (git ls-files, including .svg):
     - zero Chinese / CJK characters ([U+4E00..U+9FFF]);
     - zero hardcoded Windows drive paths, Unix home dirs, loopback ports, or credentials;
     - zero internal workspace / run-code / orchestration tokens;
     - zero legacy non-consecutive gate-7 or retired gate-5 references;
     - zero forbidden geospatial or binary data artifacts in the code repository;
     - optional extra local denylist regexes via WAN_EXTRA_DENYLIST (semicolon-separated).
  4. Optional live 27-basin Zenodo Main Data Layer audit (--zenodo-main-dir): DAG acyclicity,
     out-degree <= 1, four-way pixel conservation (1:1 unit coverage & CELLS/SHARE consistency),
     zero ShareAlike leakage, HydroSHEDS Exhibit B clauses, and 6/6 consecutive gates (G1-G6) PASS.
  5. Optional live geometry reconstruction test (--hybas-eu & --cgaz-adm2): runs
     05_reconstruct_unit_geometry.py on Po Basin unit_codes.csv in an isolated temp dir
     and verifies 46/46 units reconstructed with 0 missing / 0 extra, area match < 0.05%,
     and overwrite protection without --overwrite.
"""
from __future__ import annotations

import argparse
import ast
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

# Patterns use bracketed single-character classes where needed so this test file itself
# never contains raw forbidden tokens and needs zero self-exemption hacks.
GENERIC_FORBIDDEN: list[tuple[str, str]] = [
    (r"[\u4e00-\u9fff]", "Chinese / CJK character"),
    (r"(?<![A-Za-z])[A-Za-z]:[/\\]", "Windows hardcoded drive path"),
    (r"(?:/Users/|/home/)[A-Za-z0-9._-]+/", "Hardcoded Unix home directory"),
    (r"127\.0\.0\.1:\d{2,5}", "Hardcoded loopback port"),
    (r"gh[po]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", "Potential API or GitHub token"),
    (r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY", "Private key header"),
    (r"\b(?:[S]16|[R]16|[R]6b|[R]7b|[R]3)\b", "Internal experiment run code"),
    (r"(?i)\b(?:[s]warm|[a]ntigravity)\b", "Internal orchestration token"),
    (r"\b[G]7\b", "Legacy non-consecutive gate-7 reference"),
    (r"(?i)(?:\b[G]5\b.{0,24}retir|retir.{0,24}\b[G]5\b)", "Legacy retired gate-5 reference"),
]

# Common Python stdlib modules frequently accessed via module.attr (none are Python builtins).
GUARDED_STDLIB_MODULES: set[str] = {
    "argparse", "ast", "collections", "copy", "csv", "datetime", "functools",
    "gc", "glob", "hashlib", "io", "itertools", "json", "logging", "math",
    "os", "pathlib", "platform", "re", "shutil", "sqlite3", "stat",
    "subprocess", "sys", "tempfile", "textwrap", "time", "urllib",
    "warnings", "zipfile",
}

TEXT_EXTS = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".cff", ".csv", ".svg", ".gitignore"}
FORBIDDEN_DATA_EXTS = {
    ".tif", ".tiff", ".vrt", ".gpkg", ".shp", ".shx", ".dbf",
    ".geojson", ".pkl", ".zip", ".parquet", ".nc", ".npy", ".npz", ".qgz",
}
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
            return sorted(
                REPO_ROOT / ln.strip()
                for ln in r.stdout.splitlines()
                if ln.strip() and (REPO_ROOT / ln.strip()).is_file()
            )
    files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if p.is_file() and not (set(p.relative_to(REPO_ROOT).parts) & IGNORED_DIRS):
            files.append(p)
    return files


def _collect_bound_names_in_block(stmts: list[ast.stmt]) -> set[str]:
    """Collect names bound directly in the current lexical scope (non-descending into nested defs)."""
    bound: set[str] = set()

    def _add_target(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            bound.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _add_target(elt)
        elif isinstance(node, ast.Starred):
            _add_target(node.value)

    def _walk_scope(node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _add_target(tgt)
            return
        if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _add_target(node.target)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _add_target(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _add_target(item.optional_vars)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _add_target(node.target)
        for child in ast.iter_child_nodes(node):
            _walk_scope(child)

    for s in stmts:
        _walk_scope(s)
    return bound


def check_ast_stdlib_imports(src: str, rel_path: str) -> list[str]:
    """Detect calls/attribute accesses on stdlib modules (e.g. shutil.which) that were never imported."""
    tree = ast.parse(src, filename=rel_path)
    issues: list[str] = []

    def _visit(node: ast.AST, visible: set[str]) -> None:
        if isinstance(node, ast.Module):
            scope = visible | _collect_bound_names_in_block(node.body)
            for child in node.body:
                _visit(child, scope)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _visit(dec, visible)
            for dflt in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
                _visit(dflt, visible)
            arg_names = {
                a.arg for a in (
                    node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                )
            }
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            scope = visible | arg_names | _collect_bound_names_in_block(node.body)
            for child in node.body:
                _visit(child, scope)
            return
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                _visit(base, visible)
            for kw in node.keywords:
                _visit(kw, visible)
            for dec in node.decorator_list:
                _visit(dec, visible)
            scope = visible | _collect_bound_names_in_block(node.body)
            for child in node.body:
                _visit(child, scope)
            return
        if isinstance(node, ast.Lambda):
            arg_names = {
                a.arg for a in (
                    node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                )
            }
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            _visit(node.body, visible | arg_names)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_bound: set[str] = set()
            for gen in node.generators:
                _visit(gen.iter, visible | comp_bound)
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name):
                        comp_bound.add(n.id)
                for cond in gen.ifs:
                    _visit(cond, visible | comp_bound)
            if isinstance(node, ast.DictComp):
                _visit(node.key, visible | comp_bound)
                _visit(node.value, visible | comp_bound)
            else:
                _visit(node.elt, visible | comp_bound)
            return
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and isinstance(node.value.ctx, ast.Load):
            mod_name = node.value.id
            if mod_name in GUARDED_STDLIB_MODULES and mod_name not in visible:
                issues.append(f"Undefined stdlib module access {mod_name}.{node.attr} in {rel_path}:{node.lineno}")
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, visible)

    _visit(tree, set())
    return issues


def check_syntax_and_imports(repo_files: list[Path]) -> int:
    py_files = [f for f in repo_files if f.suffix == ".py"]
    _require(len(py_files) > 0, "No Python files discovered to compile")
    ast_issues: list[str] = []
    for f in py_files:
        src = f.read_text(encoding="utf-8-sig")
        compile(src, str(f), "exec")
        ast_issues.extend(check_ast_stdlib_imports(src, f.relative_to(REPO_ROOT).as_posix()))
    _require(not ast_issues, "AST stdlib import check failed:\n  - " + "\n  - ".join(ast_issues))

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
                    issues.append(f"{label} in {rel}: {m.group(0)!r}")
    return issues


def check_po_basin(zenodo_main_dir: Path, hybas_eu: Path | None, cgaz_adm2: Path | None) -> dict:
    po_dir = zenodo_main_dir / "basins_27" / "08_Po"
    _require(po_dir.exists(), f"Expected Po Basin folder at {po_dir}")

    aud_script = REPO_ROOT / "scripts" / "evaluation" / "eval_conservation_audit.py"
    r = subprocess.run(
        [sys.executable, "-B", str(aud_script), "--basins-dir", str(zenodo_main_dir / "basins_27"), "--min-basins", "27"],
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
                    sys.executable, "-B", str(rec_script),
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
                    sys.executable, "-B", str(rec_script),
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
    print(f"[PASS] Compiled {n_py} tracked Python files in-memory, passed AST stdlib import audit, and verified rowas_auto imports + SHIFT_SEA_TO_ENDO=True")

    issues = check_hygiene(repo_files)
    if issues:
        print("[FAIL] Hygiene issues found:")
        for it in issues:
            print("  -", it)
        raise SystemExit(1)
    print(f"[PASS] Full-repository hygiene check ({len(repo_files)} files incl. .svg): 0 Chinese chars, 0 drive/home paths, 0 secrets, 0 internal codes, 0 legacy gate refs, 0 raw binaries")

    import pandas as pd
    b28 = pd.read_csv(REPO_ROOT / "configs" / "basins_28.csv")
    _require(len(b28) == 28, f"Expected 28 basins, got {len(b28)}")
    _require(int(b28["published_in_main_zenodo"].sum()) == 27, "Expected 27 non-Chinese basins in Main Zenodo")
    print("[PASS] configs/basins_28.csv verified (28 basins, 27 published in Zenodo Main Data Layer)")

    shap_script = REPO_ROOT / "scripts" / "evaluation" / "eval_shapley_and_benchmarks.py"
    r_sh = subprocess.run([sys.executable, "-B", str(shap_script)], capture_output=True, text=True, encoding="utf-8")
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
