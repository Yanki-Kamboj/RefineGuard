"""Unit tests for run-level time-series physics evaluation."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from refineguard.analysis.series import compute_series, summarize_run
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def _make_df(n: int = 24) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "t_hot_in_c": np.full(n, 300.0),
            "t_hot_out_c": np.full(n, 240.0),
            "t_cold_in_c": np.full(n, 150.0),
            "t_cold_out_c": np.full(n, 210.0),
            "m_cold_kg_s": np.full(n, 60.0),
            "m_hot_kg_s": np.full(n, 55.0),
            "op_mode": ["normal"] * n,
            "row_critical": [False] * n,
        }
    )


def test_compute_series_columns_preserves_rows_and_transient_values() -> None:
    geom = load_exchanger(E101A)
    df = _make_df(20)
    # Mark row 10 as temperature cross
    df.loc[10, "t_cold_out_c"] = 310.0
    df_orig = df.copy(deep=True)

    out = compute_series(
        df=df,
        geom=geom,
        cp_coeffs=DEFAULT_CP_COEFFICIENTS,
        viscosity_points=_VISC_POINTS,
        rho_cold_fn=lambda t: density_from_api(30.0, t),
        thresholds=Thresholds(),
    )

    pd.testing.assert_frame_equal(df, df_orig)
    assert len(out) == len(df)

    expected_cols = {
        "timestamp",
        "steady",
        "row_critical",
        "flags",
        "q_cold_kw",
        "q_hot_kw",
        "balance_error_pct",
        "lmtd_k",
        "f_factor",
        "u_act_w_m2k",
        "u_clean_phys_w_m2k",
        "rf_phys_m2kw",
        "h_tube_w_m2k",
        "h_shell_w_m2k",
        "dp_tube_kpa_pred",
        "assumption_ids",
    }
    assert expected_cols.issubset(set(out.columns))

    # Row 0 is edge (steady=False) yet still has finite computed physics
    assert bool(out.loc[0, "steady"]) is False
    assert math.isfinite(float(out.loc[0, "u_act_w_m2k"]))

    # Row 10 has temperature cross -> NaN u_act and flag "temperature_cross"
    assert math.isnan(float(out.loc[10, "u_act_w_m2k"]))
    assert "temperature_cross" in str(out.loc[10, "flags"])

    summary = summarize_run(out)
    assert summary["n_rows"] == 20
    assert summary["n_steady"] == int(out["steady"].sum())
    assert summary["n_critical"] == int(out["row_critical"].sum())
    assert "median_rf_phys_uncalibrated_m2kw" in summary


def test_compute_series_5000_rows_runtime_under_60s() -> None:
    # Benchmark 5000 rows: typically completes in < 2s (budget < 60s).
    geom = load_exchanger(E101A)
    df = _make_df(5000)
    t0 = time.perf_counter()
    out = compute_series(
        df=df,
        geom=geom,
        cp_coeffs=DEFAULT_CP_COEFFICIENTS,
        viscosity_points=_VISC_POINTS,
        rho_cold_fn=lambda t: density_from_api(30.0, t),
        thresholds=Thresholds(),
    )
    elapsed = time.perf_counter() - t0
    assert len(out) == 5000
    assert elapsed < 60.0
