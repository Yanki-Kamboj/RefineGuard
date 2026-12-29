"""Unit tests for synthetic scenario loading and driving-input generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from refineguard.synthetic.scenarios import build_inputs, load_scenario

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_DIR = PROJECT_ROOT / "configs" / "scenarios"


def test_all_four_scenarios_load_and_build_inputs() -> None:
    expected_days = {
        "normal_operation.yaml": 120,
        "gradual_fouling.yaml": 240,
        "cleaning_partial.yaml": 240,
        "sensor_drift_no_fouling.yaml": 180,
    }
    for filename, days in expected_days.items():
        scenario = load_scenario(SCENARIOS_DIR / filename)
        inputs = build_inputs(scenario)
        expected_len = days * 24 * 60 // scenario.step_minutes
        assert len(inputs.time_h) == expected_len
        assert len(inputs.m_cold) == expected_len
        assert len(inputs.t_hot_in) == expected_len


def test_load_scenario_rejects_unknown_key(tmp_path: Path) -> None:
    base = (SCENARIOS_DIR / "normal_operation.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(base + "\nextra_unknown_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extra_unknown_key"):
        load_scenario(bad)


def test_load_scenario_rejects_cleaning_day_outside_duration(tmp_path: Path) -> None:
    base = (SCENARIOS_DIR / "normal_operation.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad_clean.yaml"
    bad.write_text(base.replace("cleaning_days: []", "cleaning_days: [150]"), encoding="utf-8")
    with pytest.raises(ValueError, match="cleaning_day"):
        load_scenario(bad)
