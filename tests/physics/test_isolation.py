"""Physics/architecture gate: enforce isolation between analysis and synthetic truth."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


def _load_check_isolation() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "check_isolation.py"
    spec = importlib.util.spec_from_file_location("check_isolation", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_analysis_package_has_no_isolation_violations() -> None:
    mod = _load_check_isolation()
    src_root = Path(__file__).resolve().parents[2] / "src" / "refineguard"
    violations: list[str] = mod.find_isolation_violations(src_root)
    assert violations == []


def test_isolation_checker_detects_forbidden_import_and_ground_truth(tmp_path: Path) -> None:
    mod = _load_check_isolation()
    bad_pkg = tmp_path / "engineering"
    bad_pkg.mkdir()
    bad_file = bad_pkg / "bad_mod.py"
    bad_file.write_text(
        "from refineguard.synthetic.truth_model import TruthParameters\n"
        'PATH = "data/ground_truth/run.csv"\n',
        encoding="utf-8",
    )
    violations: list[str] = mod.find_isolation_violations(tmp_path)
    assert len(violations) == 2
    assert any("truth_model" in v for v in violations)
    assert any("ground_truth" in v for v in violations)
