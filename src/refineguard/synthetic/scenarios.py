"""Synthetic scenario YAML loader and driving time-series builder."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from refineguard.synthetic.sensor_model import SensorSpec
from refineguard.synthetic.truth_model import TruthInputs, TruthParameters

_REQUIRED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "seed",
        "duration_days",
        "step_minutes",
        "truth",
        "driving",
        "cleaning_days",
        "sensors",
        "expected",
    }
)


@dataclass(frozen=True)
class DrivingConfig:
    """Driving-condition parameters for synthetic scenario generation."""

    crude_flow_mean_kg_s: float
    crude_flow_amplitude_rel: float
    hot_flow_mean_kg_s: float
    hot_flow_amplitude_rel: float
    t_hot_in_mean_c: float
    t_cold_in_mean_c: float
    flow_variation_period_days: float


@dataclass(frozen=True)
class Scenario:
    """Validated synthetic scenario specification."""

    name: str
    description: str
    seed: int
    duration_days: int
    step_minutes: int
    truth: TruthParameters
    driving: DrivingConfig
    cleaning_days: tuple[int, ...]
    sensors: dict[str, dict[str, float]]
    expected: dict[str, object]


def load_scenario(path: Path) -> Scenario:
    """Load and validate a synthetic scenario YAML file."""
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Scenario file {path} must contain a mapping.")

    top_keys = {str(k) for k in data}
    unknown = sorted(top_keys - _REQUIRED_TOP_KEYS)
    if unknown:
        raise ValueError(f"Unknown scenario key(s) in {path}: {unknown}")
    missing = sorted(_REQUIRED_TOP_KEYS - top_keys)
    if missing:
        raise ValueError(f"Missing scenario key(s) in {path}: {missing}")

    duration_days = int(data["duration_days"])
    step_minutes = int(data["step_minutes"])
    if duration_days <= 0:
        raise ValueError(f"duration_days must be > 0, got {duration_days!r}")
    if step_minutes <= 0:
        raise ValueError(f"step_minutes must be > 0, got {step_minutes!r}")

    truth_raw = data["truth"]
    if not isinstance(truth_raw, dict):
        raise ValueError(f"'truth' in {path} must be a mapping.")
    truth_fields = {f.name for f in fields(TruthParameters)}
    truth_keys = {str(k) for k in truth_raw}
    if truth_keys != truth_fields:
        raise ValueError(
            f"'truth' keys in {path} mismatch TruthParameters: "
            f"unknown={sorted(truth_keys - truth_fields)}, "
            f"missing={sorted(truth_fields - truth_keys)}"
        )
    truth = TruthParameters(**{str(k): float(v) for k, v in truth_raw.items()})

    driving_raw = data["driving"]
    if not isinstance(driving_raw, dict):
        raise ValueError(f"'driving' in {path} must be a mapping.")
    driving_fields = {f.name for f in fields(DrivingConfig)}
    driving_keys = {str(k) for k in driving_raw}
    if driving_keys != driving_fields:
        raise ValueError(
            f"'driving' keys in {path} mismatch DrivingConfig: "
            f"unknown={sorted(driving_keys - driving_fields)}, "
            f"missing={sorted(driving_fields - driving_keys)}"
        )
    driving = DrivingConfig(**{str(k): float(v) for k, v in driving_raw.items()})

    cleaning_raw = data["cleaning_days"]
    if not isinstance(cleaning_raw, list):
        raise ValueError(f"'cleaning_days' in {path} must be a list.")
    cleaning_days: list[int] = []
    for day in cleaning_raw:
        day_int = int(day)
        if not (0 < day_int < duration_days):
            raise ValueError(
                f"cleaning_day {day_int} must be in (0, {duration_days}) in {path}"
            )
        cleaning_days.append(day_int)

    sensors_raw = data["sensors"]
    if not isinstance(sensors_raw, dict):
        raise ValueError(f"'sensors' in {path} must be a mapping.")
    valid_sensor_fields = {f.name for f in fields(SensorSpec)}
    sensors: dict[str, dict[str, float]] = {}
    for ch, overrides in sensors_raw.items():
        if not isinstance(overrides, dict):
            raise ValueError(f"sensors.{ch} in {path} must be a mapping.")
        bad_fields = sorted(str(k) for k in overrides if str(k) not in valid_sensor_fields)
        if bad_fields:
            raise ValueError(f"Unknown SensorSpec field(s) in sensors.{ch}: {bad_fields}")
        sensors[str(ch)] = {str(k): float(v) for k, v in overrides.items()}

    expected_raw = data["expected"]
    if not isinstance(expected_raw, dict):
        raise ValueError(f"'expected' in {path} must be a mapping.")
    expected: dict[str, object] = {str(k): v for k, v in expected_raw.items()}

    return Scenario(
        name=str(data["name"]),
        description=str(data["description"]),
        seed=int(data["seed"]),
        duration_days=duration_days,
        step_minutes=step_minutes,
        truth=truth,
        driving=driving,
        cleaning_days=tuple(cleaning_days),
        sensors=sensors,
        expected=expected,
    )


def apply_sensor_overrides(
    base_specs: dict[str, SensorSpec],
    overrides: dict[str, dict[str, float]],
) -> dict[str, SensorSpec]:
    """Merge per-channel ``SensorSpec`` overrides into ``base_specs``."""
    merged = dict(base_specs)
    for ch, fields_map in overrides.items():
        if ch not in merged:
            raise ValueError(f"Sensor override references unknown channel {ch!r}")
        merged[ch] = replace(merged[ch], **fields_map)
    return merged


def build_inputs(scenario: Scenario) -> TruthInputs:
    """Construct sinusoidal driving time series for ``scenario``."""
    step_h = scenario.step_minutes / 60.0
    total_h = float(scenario.duration_days * 24)
    time_h = np.arange(0.0, total_h, step_h, dtype=float)
    t_days = time_h / 24.0
    period = scenario.driving.flow_variation_period_days
    phase = 2.0 * np.pi * t_days / period

    m_cold = scenario.driving.crude_flow_mean_kg_s * (
        1.0 + scenario.driving.crude_flow_amplitude_rel * np.sin(phase)
    )
    m_hot = scenario.driving.hot_flow_mean_kg_s * (
        1.0 + scenario.driving.hot_flow_amplitude_rel * np.sin(phase + 0.5)
    )
    t_hot_in = scenario.driving.t_hot_in_mean_c + 1.5 * np.sin(phase)
    t_cold_in = np.full(len(time_h), scenario.driving.t_cold_in_mean_c, dtype=float)
    cleaning_times_h = tuple(float(day) * 24.0 for day in scenario.cleaning_days)

    return TruthInputs(
        time_h=time_h,
        m_cold=m_cold,
        m_hot=m_hot,
        t_hot_in=t_hot_in,
        t_cold_in=t_cold_in,
        cleaning_times_h=cleaning_times_h,
    )
