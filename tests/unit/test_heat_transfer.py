"""Unit tests for outside-basis overall U and thermal resistance network."""

from __future__ import annotations

import pytest

from refineguard.engineering.heat_transfer import (
    actual_u_from_duty,
    clean_u_outside,
    overall_u_outside,
    resistance_network,
)


def test_thin_wall_no_fouling_approximation() -> None:
    h_out, h_in = 1000.0, 2000.0
    res = overall_u_outside(
        h_out=h_out,
        h_in=h_in,
        d_outer=0.0200,
        d_inner=0.0196,
        k_wall=1e6,
    )
    approx_r = (1.0 / h_out) + (1.0 / h_in)
    assert (1.0 / res.value) == pytest.approx(approx_r, rel=1e-2)
    assert res.method == "overall_u_outside_basis"


def test_fouling_decreases_u() -> None:
    u_clean = overall_u_outside(1000.0, 2000.0, 0.01905, 0.0157, 45.0)
    u_fouled = overall_u_outside(1000.0, 2000.0, 0.01905, 0.0157, 45.0, rf_out=1e-4)
    assert u_fouled.value < u_clean.value


def test_resistance_network_matches_clean_u() -> None:
    net = resistance_network(1200.0, 2500.0, 0.01905, 0.0157, 45.0)
    u_clean = clean_u_outside(1200.0, 2500.0, 0.01905, 0.0157, 45.0)
    assert net["total"] == pytest.approx(1.0 / u_clean.value, rel=1e-9)
    assert set(net.keys()) == {"shell_film", "wall", "tube_film", "total"}


def test_actual_u_from_duty() -> None:
    res = actual_u_from_duty(q=1e6, area_outside=10.0, f=0.9, lmtd=50.0)
    assert res.value == pytest.approx(1e6 / (10.0 * 0.9 * 50.0), abs=0.01)
    assert res.method == "actual_u_from_lmtd"


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        overall_u_outside(-100.0, 2000.0, 0.02, 0.016, 45.0)
    with pytest.raises(ValueError):
        overall_u_outside(1000.0, 2000.0, 0.016, 0.02, 45.0)
    with pytest.raises(ValueError):
        actual_u_from_duty(1e5, 10.0, 1.2, 50.0)
