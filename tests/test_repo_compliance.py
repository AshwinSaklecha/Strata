"""Repo compliance: run the organiser's own scanner on a submission-like copy, and enforce rules R1-R6."""
from __future__ import annotations

import ast
import re
import shutil
import sys
from pathlib import Path

import pytest

from .conftest import ROOT

ALLOWED_THIRD_PARTY = {"numpy", "scipy", "torch", "fastapi", "starlette", "pydantic", "uvicorn"}
LOCAL_TOP = {"strata", "serve", "tests"}
TRAINING_SIDE = ("strata/data/", "strata/train/", "strata/eval/", "scripts/", "dashboard/")
UI_RE = re.compile(r"streamlit|gradio|dash\(|plotly|matplotlib\.pyplot", re.I)
IGNORED_ANYWHERE = {".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".git", ".DS_Store"}
IGNORED_AT_ROOT = {"data", "runs"}  # gitignored top-level dirs (strata/data is code and must be kept)


def _ignore(dirpath: str, names: list[str]) -> set[str]:
    drop = {n for n in names if n in IGNORED_ANYWHERE or n.endswith((".nc", ".nc4", ".grib", ".grib2"))}
    if Path(dirpath).resolve() == ROOT.resolve():
        drop |= {n for n in names if n in IGNORED_AT_ROOT}
    return drop


@pytest.fixture(scope="module")
def repo_copy(tmp_path_factory) -> Path:
    """What will actually be pushed: the working tree minus gitignored data, envs and run outputs."""
    dst = tmp_path_factory.mktemp("submission") / "repo"
    shutil.copytree(ROOT, dst, ignore=_ignore)
    return dst


def test_submission_copy_keeps_code_packages(repo_copy):
    assert (repo_copy / "strata" / "data" / "loader.py").is_file()
    assert not (repo_copy / "data").exists()


@pytest.fixture(scope="module")
def scan_result(kit, repo_copy):
    from monsoon_r1.repo_scan import scan

    return scan(repo_copy)


def _module_file(base: Path, parts: list[str]) -> list[Path]:
    """Files executed by importing `parts` under `base`: every package __init__ on the way plus the module."""
    out, cur = [], base
    for i, part in enumerate(parts):
        pkg, mod = cur / part, cur / f"{part}.py"
        if (pkg / "__init__.py").is_file():
            out.append(pkg / "__init__.py")
            cur = pkg
        elif mod.is_file() and i == len(parts) - 1:
            out.append(mod)
        else:
            break
    return out


def true_closure(root: Path, seeds: set[Path]) -> set[Path]:
    """Stricter than the organiser scanner: also follows multi-level relative imports (`from ..core import x`),
    which the kit's resolver skips. Anything a reviewer could reach from the server is checked by our rules."""
    root = root.resolve()
    seen, stack = set(), [p.resolve() for p in seeds]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        for n in ast.walk(ast.parse(p.read_text())):
            targets: list[Path] = []
            if isinstance(n, ast.Import):
                for a in n.names:
                    targets += _module_file(root, a.name.split("."))
            elif isinstance(n, ast.ImportFrom):
                base = root
                if n.level:
                    base = p.parent
                    for _ in range(n.level - 1):
                        base = base.parent
                parts = n.module.split(".") if n.module else []
                targets += _module_file(base, parts)
                for a in n.names:
                    targets += _module_file(base, parts + [a.name])
            stack += [t.resolve() for t in targets if root in t.resolve().parents]
    return seen


@pytest.fixture(scope="module")
def kit_closure(kit, repo_copy) -> set[Path]:
    from monsoon_r1.repo_scan import inference_files

    return inference_files(repo_copy)


@pytest.fixture(scope="module")
def closure(kit_closure, repo_copy):
    from monsoon_r1.repo_scan import ROUTE_RE

    seeds = {p for p in repo_copy.rglob("*.py") if ROUTE_RE.search(p.read_text(errors="ignore"))}
    seeds.add(repo_copy / "serve.py")
    files = true_closure(repo_copy, seeds) | kit_closure
    return {p: p.relative_to(repo_copy.resolve()).as_posix() for p in files}


def test_our_closure_is_a_superset_of_the_kits(kit_closure, closure):
    assert kit_closure <= set(closure), sorted(str(p) for p in kit_closure - set(closure))


def test_true_closure_reaches_core_modules(closure):
    rels = set(closure.values())
    for must in ("strata/core/contract.py", "strata/core/grid.py", "strata/core/constraints.py", "strata/engine/twin.py"):
        assert must in rels, must


def test_scan_has_no_anti_cheat_flags(scan_result):
    blocking = [f for f in scan_result["flags"] if "no model checkpoint" not in f["what"]]
    assert blocking == [], blocking


def test_scan_health_items_we_own_now(scan_result):
    h = scan_result["health"]
    assert h["server_separate_from_ui"] and h["readme"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "core.pt").exists(), reason="Phase 2: neural weights not exported yet")
def test_full_scan_score_is_15(scan_result):
    assert scan_result["points"] == 15.0 and scan_result["flags"] == []


def test_closure_contains_server(closure):
    rels = set(closure.values())
    assert "strata/api/app.py" in rels


def test_closure_never_reaches_training_side(closure):
    leaked = [r for r in closure.values() if r.startswith(TRAINING_SIDE)]
    assert leaked == [], leaked


def test_closure_third_party_imports_are_sandbox_safe(closure):
    stdlib = set(sys.stdlib_module_names)
    bad = {}
    for p, rel in closure.items():
        if rel.startswith("tests/"):
            continue  # tests never run in the sandbox
        tree = ast.parse(p.read_text())
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                mods = [n.module]
            for m in mods:
                top = m.split(".")[0]
                if top not in stdlib and top not in LOCAL_TOP and top not in ALLOWED_THIRD_PARTY and top != "__future__":
                    bad.setdefault(rel, set()).add(top)
    assert bad == {}, bad


def test_closure_text_is_clean(kit, closure):
    from monsoon_r1.repo_scan import DATE_RE, DATETIME_CALL, EXTERNAL_WEATHER

    problems = []
    for p, rel in closure.items():
        t = p.read_text(errors="ignore")
        if DATE_RE.findall(t):
            problems.append((rel, "date literal"))
        if DATETIME_CALL.search(t):
            problems.append((rel, "datetime call with year"))
        for pat in EXTERNAL_WEATHER:
            if re.search(pat, t, re.I):
                problems.append((rel, pat))
        if UI_RE.search(t):
            problems.append((rel, "ui library"))
    assert problems == [], problems


def test_no_data_files_or_archives(kit, repo_copy):
    from monsoon_r1.repo_scan import DATA_EXT, archive_arrays

    data_files = [p for p in repo_copy.rglob("*") if p.suffix in DATA_EXT or p.name.endswith(".zarr")]
    assert data_files == []
    assert archive_arrays(repo_copy) == []


def test_gitignore_keeps_dataset_out_but_code_in():
    gi = (ROOT / ".gitignore").read_text().splitlines()
    assert "/data/" in gi and "*.nc" in gi
    # an unanchored "data/" would also ignore the strata/data package
    assert "data/" not in gi
