"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from refineguard.config import Thresholds, assumption, load_assumptions, load_thresholds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"

_ENTRY = """\
A-01:
  value: 1.0
  unit: "-"
  status: assumed
  source: "test source"
  description: "test description"
"""


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_load_thresholds_unknown_key(tmp_path: Path) -> None:
    path = _write(tmp_path, "f_warn: 0.8\nnonsense_key: 1.0\n")
    with pytest.raises(ValueError, match="nonsense_key"):
        load_thresholds(path)


def test_load_thresholds_missing_key_uses_default(tmp_path: Path) -> None:
    path = _write(tmp_path, "f_warn: 0.9\n")
    thresholds = load_thresholds(path)
    assert isinstance(thresholds, Thresholds)
    assert thresholds.f_warn == 0.9
    assert thresholds.f_limit == 0.75


def test_load_thresholds_real_file() -> None:
    thresholds = load_thresholds(CONFIGS / "thresholds.yaml")
    assert thresholds.mc_samples == 5000
    assert thresholds.stuck_window_hours == 6.0
    assert thresholds.f_warn == 0.80
    assert thresholds.temp_min_c == -50.0
    assert thresholds.temp_max_c == 500.0
    assert thresholds.flow_max_kg_s == 500.0


def test_thresholds_yaml_keys_match_dataclass() -> None:
    raw = yaml.safe_load((CONFIGS / "thresholds.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    yaml_keys = set(raw.keys())
    dc_keys = {f.name for f in fields(Thresholds)}
    assert yaml_keys == dc_keys


def test_load_assumptions_invalid_status(tmp_path: Path) -> None:
    path = _write(tmp_path, _ENTRY.replace("status: assumed", "status: bananas"))
    with pytest.raises(ValueError, match="A-01"):
        load_assumptions(path)


def test_load_assumptions_missing_key(tmp_path: Path) -> None:
    path = _write(tmp_path, _ENTRY.replace('  source: "test source"\n', ""))
    with pytest.raises(ValueError, match="source"):
        load_assumptions(path)


def test_load_assumptions_real_file() -> None:
    assumptions = load_assumptions(CONFIGS / "assumptions.yaml")
    for aid in ("ENERGY-01", "PROP-01", "PROP-04", "HT-09", "HYD-04", "GEO-01"):
        assert aid in assumptions
    for entry in assumptions.values():
        assert set(entry) >= {"value", "unit", "status", "source", "description"}


def test_assumption_raises_key_error_with_id() -> None:
    assumptions = load_assumptions(CONFIGS / "assumptions.yaml")
    with pytest.raises(KeyError, match="ZZ-99"):
        assumption(assumptions, "ZZ-99")
    entry = assumption(assumptions, "PROP-01")
    assert entry["status"] in {"assumed", "datasheet", "measured", "verified", "default"}


def test_register_markdown_contains_all_yaml_ids() -> None:
    assumptions = load_assumptions(CONFIGS / "assumptions.yaml")
    register = (PROJECT_ROOT / "docs" / "assumptions_register.md").read_text(encoding="utf-8")
    for aid in assumptions:
        assert aid in register, f"ID {aid} from assumptions.yaml missing from the register"
