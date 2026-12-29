"""Phase 1 integration gate tests for steady-point exchanger evaluation."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.performance import (
    ExchangerGeometry,
    OperatingPoint,
    evaluate_steady_point,
)


def _sample_geometry(n_passes: int = 2) -> ExchangerGeometry:
    area = 120 * 2 * 6.0 * math.pi * 0.01905
    return ExchangerGeometry(
        n_tubes_per_pass=120,
        n_passes=n_passes,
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


def _sample_operating_point(t_cold_out: float = 210.0) -> OperatingPoint:
    # Placeholder synthetic test values (NOT plant data).
    # Adjusted from prompt defaults (m_hot=40, t_hot_out=220, t_cold_out=230):
    # - m_hot=40 vs m_cold=60 gave ~31% energy balance mismatch (now m_hot=55 -> ~0.4%).
    # - t_cold_out=230 > t_hot_out=220 caused a 10 C cross (F < 0.75, temperature_cross_penalty);
    #   using t_hot_out=240, t_cold_out=210 gives P=0.4, R=1.0 (healthy 1-2 TEMA E F-factor).
    return OperatingPoint(
        m_cold=60.0,
        m_hot=55.0,
        t_hot_in=300.0,
        t_hot_out=240.0,
        t_cold_in=150.0,
        t_cold_out=t_cold_out,
        cp_cold=2100.0,
        cp_hot=2300.0,
        rho_cold=800.0,
        mu_cold_bulk=0.004,
        mu_cold_wall=0.0035,
        k_cold=0.13,
        mu_hot_bulk=0.002,
        mu_hot_wall=0.0018,
        k_hot=0.12,
        rho_hot=780.0,
    )


def test_evaluate_steady_point_nominal() -> None:
    geom = _sample_geometry()
    assert geom.geometry_check() == ()
    op = _sample_operating_point()

    res = evaluate_steady_point(geom, op)
    assert res.q_cold.value > 0.0
    assert res.q_hot.value > 0.0
    assert abs(res.balance_error_pct.value) < 15.0
    assert res.u_act.value > 0.0
    assert math.isfinite(res.u_act.value)
    assert res.rf_phys.method.endswith("_uncalibrated")

    # Determinism check
    res2 = evaluate_steady_point(geom, op)
    assert res == res2


def test_evaluate_steady_point_temperature_cross() -> None:
    geom = _sample_geometry()
    op = _sample_operating_point(t_cold_out=310.0)
    res = evaluate_steady_point(geom, op)
    assert math.isnan(res.u_act.value)
    assert math.isnan(res.lmtd.value)
    assert "temperature_cross" in res.flags


def test_geometry_rejects_non_1_2_passes() -> None:
    with pytest.raises(ValueError, match="MVP supports 1-2 TEMA E only"):
        _sample_geometry(n_passes=4)
