"""Unit tests for forecast gating rules and priority order."""

from __future__ import annotations

import pandas as pd

from refineguard.config import Thresholds
from refineguard.forecasting.gating import gate_forecast, gate_reason_text


def _base_series() -> tuple[pd.Series, pd.Series]:
    ts = pd.Series(pd.date_range("2026-01-01", periods=100, freq="1D", tz="UTC"))
    rf = pd.Series([1e-5 * i for i in range(100)])
    return rf, ts


def test_g1_suppression_and_priority_over_g2() -> None:
    rf, ts = _base_series()
    th = Thresholds()

    s_g1 = gate_forecast(rf, ts, 30.0, 0.001, 1e-6, True, "ok", True, "ok", th)
    assert s_g1.state == "suppressed"
    assert any("60" in r for r in s_g1.reasons)
    assert gate_reason_text(s_g1)

    # G1 suppresses even when G2 (no significant trend) would return benchmark_only
    s_g1_g2 = gate_forecast(rf, ts, 30.0, 0.5, 0.0, True, "ok", True, "ok", th)
    assert s_g1_g2.state == "suppressed"


def test_g2_g3_g4_and_supported() -> None:
    rf, ts = _base_series()
    th = Thresholds()

    s_g2 = gate_forecast(rf, ts, 100.0, 0.5, 1e-6, True, "ok", True, "ok", th)
    assert s_g2.state == "benchmark_only"
    assert "no significant growth trend" in s_g2.reasons
    assert gate_reason_text(s_g2)

    s_g3 = gate_forecast(rf, ts, 100.0, 0.001, 1e-6, False, "failed MAE", True, "ok", th)
    assert s_g3.state == "benchmark_only"
    assert "failed MAE" in s_g3.reasons

    s_g4 = gate_forecast(rf, ts, 100.0, 0.001, 1e-6, True, "ok", False, "flow out of band", th)
    assert s_g4.state == "suppressed"
    assert "flow out of band" in s_g4.reasons

    s_ok = gate_forecast(rf, ts, 100.0, 0.001, 1e-6, True, "ok", True, "ok", th)
    assert s_ok.state == "supported"
    assert s_ok.reasons == ()
    assert s_ok.physics_model == "kern_seaton"
    assert gate_reason_text(s_ok)
