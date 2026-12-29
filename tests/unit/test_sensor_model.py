"""Unit tests for the synthetic sensor model and isolation updates."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from refineguard.data.schema import REQUIRED_COLUMNS, validate_columns
from refineguard.engineering.performance import ExchangerGeometry
from refineguard.synthetic.sensor_model import (
    SensorSpec,
    apply_sensors,
    default_sensor_specs,
    observed_and_truth,
)
from refineguard.synthetic.truth_model import (
    TruthInputs,
    TruthOutput,
    TruthParameters,
    simulate_truth,
)


def _zero_spec(
    *,
    quantization_temp_c: float = 0.0,
    dropout_prob: float = 0.0,
    drift_temp_c_per_year: float = 0.0,
    outlier_prob: float = 0.0,
    outlier_magnitude_c: float = 0.0,
    stuck_prob_per_day: float = 0.0,
    stuck_duration_hours: float = 0.0,
) -> SensorSpec:
    return SensorSpec(
        noise_sd_temp_c=0.0,
        noise_sd_flow_rel=0.0,
        bias_temp_c=0.0,
        drift_temp_c_per_year=drift_temp_c_per_year,
        quantization_temp_c=quantization_temp_c,
        dropout_prob=dropout_prob,
        outlier_prob=outlier_prob,
        outlier_magnitude_c=outlier_magnitude_c,
        stuck_prob_per_day=stuck_prob_per_day,
        stuck_duration_hours=stuck_duration_hours,
    )


def _all_specs(spec: SensorSpec) -> dict[str, SensorSpec]:
    return {
        "t_hot_in_c": spec,
        "t_hot_out_c": spec,
        "t_cold_in_c": spec,
        "t_cold_out_c": spec,
        "m_cold_kg_s": spec,
        "m_hot_kg_s": spec,
    }


def _make_simple_truth(n: int = 100) -> tuple[TruthOutput, TruthInputs]:
    time_h = np.arange(n, dtype=float)
    inputs = TruthInputs(
        time_h=time_h,
        m_cold=np.full(n, 60.0),
        m_hot=np.full(n, 55.0),
        t_hot_in=np.full(n, 300.0),
        t_cold_in=np.full(n, 150.0),
    )
    truth = TruthOutput(
        t_hot_out_true=240.0 + 0.01 * time_h,
        t_cold_out_true=210.0 - 0.01 * time_h,
        q_true=np.full(n, 7.5e6),
        rf_true=np.zeros(n),
        u_true=np.full(n, 500.0),
        cleaning_times_occurred=(),
        closure_residual=0.0,
    )
    return truth, inputs


def test_determinism_and_schema_validity() -> None:
    area = 120 * 2 * 6.0 * math.pi * 0.01905
    geom = ExchangerGeometry(
        n_tubes_per_pass=120,
        n_passes=2,
        tube_length_per_pass=6.0,
        d_outer=0.01905,
        d_inner=0.0157,
        k_wall=45.0,
        shell_pitch=0.0254,
        shell_diameter=0.5,
        n_baffles=20,
        area_outside_datasheet=area,
        pitch_layout="triangular",
    )
    params = TruthParameters(2e-7, 1e-4, 10.0, 0.8, 0.02, 0.25, 1500.0, 0.03)
    inputs = TruthInputs(
        time_h=np.arange(48, dtype=float),
        m_cold=np.full(48, 60.0),
        m_hot=np.full(48, 55.0),
        t_hot_in=np.full(48, 300.0),
        t_cold_in=np.full(48, 150.0),
    )
    truth = simulate_truth(params, geom, inputs, seed=1)
    specs = default_sensor_specs()

    df1 = apply_sensors(truth, inputs, specs, seed=10)
    df2 = apply_sensors(truth, inputs, specs, seed=10)
    pd.testing.assert_frame_equal(df1, df2)
    assert tuple(df1.columns) == REQUIRED_COLUMNS
    validate_columns(list(df1.columns))

    obs_df, truth_df = observed_and_truth(truth, inputs, specs, seed=10)
    pd.testing.assert_frame_equal(obs_df, df1)
    assert "rf_true" in truth_df.columns
    assert "rf_true" not in obs_df.columns


def test_quantization_only_matches_truth() -> None:
    truth, inputs = _make_simple_truth(200)
    specs = _all_specs(_zero_spec(quantization_temp_c=0.1))
    obs = apply_sensors(truth, inputs, specs, seed=1)
    diff = np.abs(obs["t_hot_out_c"].to_numpy() - truth.t_hot_out_true)
    assert np.all(diff <= 0.05 + 1e-12)


def test_dropout_rate_20000_samples() -> None:
    truth, inputs = _make_simple_truth(20000)
    specs = _all_specs(_zero_spec(dropout_prob=0.1))
    obs = apply_sensors(truth, inputs, specs, seed=7)
    frac = float(obs["t_hot_out_c"].isna().mean())
    assert frac == pytest.approx(0.1, abs=0.01)


def test_drift_one_year() -> None:
    n = 365 * 24 + 1
    truth, inputs = _make_simple_truth(n)
    specs = _all_specs(_zero_spec(drift_temp_c_per_year=1.0))
    obs = apply_sensors(truth, inputs, specs, seed=3)
    end_offset = float(obs["t_hot_out_c"].iloc[-1] - truth.t_hot_out_true[-1])
    assert end_offset == pytest.approx(1.0, abs=0.1)


def test_outlier_count_within_30_pct() -> None:
    n = 20000
    truth, inputs = _make_simple_truth(n)
    specs = _all_specs(_zero_spec(outlier_prob=0.01, outlier_magnitude_c=5.0))
    obs = apply_sensors(truth, inputs, specs, seed=9)
    n_outliers = int((np.abs(obs["t_hot_out_c"].to_numpy() - truth.t_hot_out_true) > 4.0).sum())
    expected = n * 0.01
    assert abs(n_outliers - expected) <= 0.30 * expected


def test_stuck_run_triggered_and_constant() -> None:
    # Using seed=1 with stuck_prob_per_day=0.5 over 240 hourly samples triggers a stuck run >= 6h.
    truth, inputs = _make_simple_truth(240)
    specs = _all_specs(_zero_spec(stuck_prob_per_day=0.5, stuck_duration_hours=6.0))
    obs = apply_sensors(truth, inputs, specs, seed=1)
    diffs = np.diff(obs["t_hot_out_c"].to_numpy())
    # A 6h stuck run on hourly data produces at least 6 consecutive identical steps (5 zero diffs).
    zero_run = 0
    max_zero_run = 0
    for d in diffs:
        if abs(float(d)) < 1e-12:
            zero_run += 1
            max_zero_run = max(max_zero_run, zero_run)
        else:
            zero_run = 0
    assert max_zero_run >= 6
