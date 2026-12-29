"""Sensor model converting synthetic truth outputs into observed historian data.

Sensor errors (bias, drift, Gaussian noise, outliers, stuck runs, quantization,
and dropouts) are applied here and never in ``truth_model.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from refineguard.data.schema import REQUIRED_COLUMNS
from refineguard.synthetic.truth_model import TruthInputs, TruthOutput

_HOURS_PER_YEAR: float = 365.0 * 24.0
_HOURS_PER_DAY: float = 24.0
_START_TIMESTAMP_UTC: str = "2026-01-01T00:00:00Z"

_TEMP_CHANNELS: tuple[str, ...] = (
    "t_hot_in_c",
    "t_hot_out_c",
    "t_cold_in_c",
    "t_cold_out_c",
)
_FLOW_CHANNELS: tuple[str, ...] = ("m_cold_kg_s", "m_hot_kg_s")


@dataclass(frozen=True)
class SensorSpec:
    """Sensor error and fault specification for a single historian channel."""

    noise_sd_temp_c: float
    noise_sd_flow_rel: float
    bias_temp_c: float
    drift_temp_c_per_year: float
    quantization_temp_c: float
    dropout_prob: float
    outlier_prob: float
    outlier_magnitude_c: float
    stuck_prob_per_day: float
    stuck_duration_hours: float


def default_sensor_specs() -> dict[str, SensorSpec]:
    """Return placeholder sensor specifications for all required channels.

    Placeholder sensor spec. Not calibrated to any instrument.
    """
    temp_spec = SensorSpec(
        noise_sd_temp_c=0.5,
        noise_sd_flow_rel=0.0,
        bias_temp_c=0.0,
        drift_temp_c_per_year=0.1,
        quantization_temp_c=0.1,
        dropout_prob=0.001,
        outlier_prob=0.0005,
        outlier_magnitude_c=5.0,
        stuck_prob_per_day=0.00005,
        stuck_duration_hours=6.0,
    )
    flow_spec = SensorSpec(
        noise_sd_temp_c=0.0,
        noise_sd_flow_rel=0.01,
        bias_temp_c=0.0,
        drift_temp_c_per_year=0.0,
        quantization_temp_c=0.0,
        dropout_prob=0.001,
        outlier_prob=0.0,
        outlier_magnitude_c=0.0,
        stuck_prob_per_day=0.00005,
        stuck_duration_hours=6.0,
    )
    specs: dict[str, SensorSpec] = {ch: temp_spec for ch in _TEMP_CHANNELS}
    for ch in _FLOW_CHANNELS:
        specs[ch] = flow_spec
    return specs


def _apply_stuck_runs(
    vals: np.ndarray,
    time_h: np.ndarray,
    stuck_prob_per_day: float,
    stuck_duration_hours: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace values in randomly triggered stuck runs with the start value."""
    if stuck_prob_per_day <= 0.0 or stuck_duration_hours <= 0.0 or len(vals) < 2:
        return np.asarray(vals, dtype=float)

    out = vals.copy()
    n = len(out)
    i = 0
    while i < n - 1:
        dt_h = max(0.0, float(time_h[i + 1] - time_h[i]))
        p_start = min(1.0, stuck_prob_per_day * dt_h / _HOURS_PER_DAY)
        if rng.random() < p_start:
            end_time = float(time_h[i]) + stuck_duration_hours
            stuck_val = out[i]
            j = i + 1
            while j < n and float(time_h[j]) <= end_time:
                out[j] = stuck_val
                j += 1
            i = j
        else:
            i += 1
    return out


def _apply_temp_channel(
    raw: np.ndarray,
    time_h: np.ndarray,
    spec: SensorSpec,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(raw)
    # 1. Drift and bias
    vals = raw + spec.bias_temp_c + spec.drift_temp_c_per_year * (time_h / _HOURS_PER_YEAR)
    # 2. Gaussian noise
    if spec.noise_sd_temp_c > 0.0:
        vals = vals + rng.normal(0.0, spec.noise_sd_temp_c, size=n)
    # 3. Outliers
    if spec.outlier_prob > 0.0 and spec.outlier_magnitude_c != 0.0:
        spike_mask = rng.random(n) < spec.outlier_prob
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        vals = np.where(spike_mask, vals + signs * spec.outlier_magnitude_c, vals)
    # 4. Stuck runs
    vals = _apply_stuck_runs(
        vals, time_h, spec.stuck_prob_per_day, spec.stuck_duration_hours, rng
    )
    # 5. Quantization
    if spec.quantization_temp_c > 0.0:
        q = spec.quantization_temp_c
        vals = np.round(vals / q) * q
    # 6. Dropouts
    if spec.dropout_prob > 0.0:
        drop_mask = rng.random(n) < spec.dropout_prob
        vals = np.where(drop_mask, np.nan, vals)
    return np.asarray(vals, dtype=float)


def _apply_flow_channel(
    raw: np.ndarray,
    time_h: np.ndarray,
    spec: SensorSpec,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(raw)
    vals = raw.copy()
    if spec.noise_sd_flow_rel > 0.0:
        vals = vals * (1.0 + rng.normal(0.0, spec.noise_sd_flow_rel, size=n))
    vals = _apply_stuck_runs(
        vals, time_h, spec.stuck_prob_per_day, spec.stuck_duration_hours, rng
    )
    if spec.dropout_prob > 0.0:
        drop_mask = rng.random(n) < spec.dropout_prob
        vals = np.where(drop_mask, np.nan, vals)
    return np.asarray(vals, dtype=float)


def apply_sensors(
    truth: TruthOutput,
    inputs: TruthInputs,
    specs: dict[str, SensorSpec],
    seed: int,
) -> pd.DataFrame:
    """Apply sensor errors to ``truth`` and return an observed DataFrame.

    The returned DataFrame contains only observed historian columns matching
    ``REQUIRED_COLUMNS`` and never exposes truth columns.
    """
    rng = np.random.default_rng(seed)
    time_h = np.asarray(inputs.time_h, dtype=float)
    n = len(time_h)
    timestamps = pd.Timestamp(_START_TIMESTAMP_UTC) + pd.to_timedelta(time_h, unit="h")

    raw_channels: dict[str, np.ndarray] = {
        "t_hot_in_c": np.asarray(inputs.t_hot_in, dtype=float),
        "t_hot_out_c": np.asarray(truth.t_hot_out_true, dtype=float),
        "t_cold_in_c": np.asarray(inputs.t_cold_in, dtype=float),
        "t_cold_out_c": np.asarray(truth.t_cold_out_true, dtype=float),
        "m_cold_kg_s": np.asarray(inputs.m_cold, dtype=float),
        "m_hot_kg_s": np.asarray(inputs.m_hot, dtype=float),
    }

    data: dict[str, object] = {"timestamp": timestamps}
    for ch in _TEMP_CHANNELS:
        data[ch] = _apply_temp_channel(raw_channels[ch], time_h, specs[ch], rng)
    for ch in _FLOW_CHANNELS:
        data[ch] = _apply_flow_channel(raw_channels[ch], time_h, specs[ch], rng)

    if inputs.op_mode is not None:
        if len(inputs.op_mode) != n:
            raise ValueError(
                f"inputs.op_mode length ({len(inputs.op_mode)}) != time_h length ({n})"
            )
        data["op_mode"] = list(inputs.op_mode)
    else:
        data["op_mode"] = ["normal"] * n

    return pd.DataFrame(data, columns=list(REQUIRED_COLUMNS))


def observed_and_truth(
    truth: TruthOutput,
    inputs: TruthInputs,
    specs: dict[str, SensorSpec],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(observed_df, truth_df)`` for evaluation and tests.

    Used only in evaluation and tests. Analysis code must not call this function.
    """
    observed_df = apply_sensors(truth, inputs, specs, seed)
    truth_df = pd.DataFrame(
        {
            "timestamp": observed_df["timestamp"],
            "t_hot_out_true": np.asarray(truth.t_hot_out_true, dtype=float),
            "t_cold_out_true": np.asarray(truth.t_cold_out_true, dtype=float),
            "q_true": np.asarray(truth.q_true, dtype=float),
            "rf_true": np.asarray(truth.rf_true, dtype=float),
            "u_true": np.asarray(truth.u_true, dtype=float),
        }
    )
    return observed_df, truth_df
