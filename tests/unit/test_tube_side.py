"""Unit tests for tube-side convective heat transfer correlations."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.tube_side import (
    friction_petukhov,
    nusselt_gnielinski,
    nusselt_sieder_tate_laminar,
    nusselt_sieder_tate_turbulent,
    prandtl,
    reynolds_tube,
    select_tube_regime,
    tube_h,
)


def test_reynolds_tube_hand_value() -> None:
    expected = 4.0 * 0.01 / (math.pi * 0.02 * 0.001)
    assert reynolds_tube(0.01, 0.02, 0.001) == pytest.approx(expected, rel=1e-12)
    assert reynolds_tube(0.01, 0.02, 0.001) == pytest.approx(636.62, abs=0.1)


def test_prandtl_water_reference() -> None:
    assert prandtl(4182.0, 1.0e-3, 0.6) == pytest.approx(6.97, abs=0.01)


def test_friction_petukhov() -> None:
    assert friction_petukhov(1e4) == pytest.approx(0.0316, abs=0.001)
    with pytest.raises(ValueError):
        friction_petukhov(2000.0)


def test_nusselt_gnielinski_monotonic_and_bounds() -> None:
    nus = [nusselt_gnielinski(re, 10.0) for re in (3500.0, 5000.0, 8000.0, 2e4)]
    assert all(nus[i] < nus[i + 1] for i in range(len(nus) - 1))
    with pytest.raises(ValueError):
        nusselt_gnielinski(5000.0, 0.1)
    with pytest.raises(ValueError):
        nusselt_gnielinski(5000.0, 5000.0)


def test_nusselt_sieder_tate_turbulent_monotonic_and_bounds() -> None:
    nus_re = [nusselt_sieder_tate_turbulent(re, 50.0, 1.2) for re in (1e4, 2e4, 5e4)]
    assert all(nus_re[i] < nus_re[i + 1] for i in range(len(nus_re) - 1))
    nus_pr = [nusselt_sieder_tate_turbulent(2e4, pr, 1.2) for pr in (10.0, 100.0, 1000.0)]
    assert all(nus_pr[i] < nus_pr[i + 1] for i in range(len(nus_pr) - 1))
    with pytest.raises(ValueError):
        nusselt_sieder_tate_turbulent(2e4, 20000.0, 1.0)


def test_nusselt_sieder_tate_laminar_bound() -> None:
    nu = nusselt_sieder_tate_laminar(1000.0, 50.0, 0.02, 4.0, 1.1)
    assert nu > 0.0
    with pytest.raises(ValueError):
        nusselt_sieder_tate_laminar(3000.0, 50.0, 0.02, 4.0, 1.1)


def test_select_tube_regime() -> None:
    assert select_tube_regime(1000.0, 50.0) == "laminar"
    assert select_tube_regime(2500.0, 50.0) == "transition"
    assert select_tube_regime(5000.0, 50.0) == "turbulent_gnielinski"
    assert select_tube_regime(2e4, 50.0) == "turbulent_sieder_tate"
    assert select_tube_regime(2e4, 20000.0) == "unsupported"
    assert select_tube_regime(5000.0, 0.2) == "unsupported"


def test_tube_h_crude_like_and_unsupported() -> None:
    res = tube_h(
        m_dot_per_tube=0.05,
        d_inner=0.0254,
        k=0.13,
        cp=2100.0,
        mu_bulk=0.005,
        mu_wall=0.004,
        length=6.0,
    )
    assert math.isfinite(res.value)
    assert res.method in {
        "sieder_tate_laminar",
        "transition_interpolated",
        "turbulent_gnielinski",
        "turbulent_sieder_tate",
    }

    bad = tube_h(
        m_dot_per_tube=50.0,
        d_inner=0.0254,
        k=0.01,
        cp=2100.0,
        mu_bulk=0.1,
        mu_wall=0.1,
        length=6.0,
    )
    assert math.isnan(bad.value)
    assert "unsupported_regime" in bad.flags


def test_tube_h_turbulent_monotonic_in_flow() -> None:
    h_vals = [
        tube_h(
            m_dot_per_tube=m,
            d_inner=0.0157,
            k=0.13,
            cp=2100.0,
            mu_bulk=0.002,
            mu_wall=0.0018,
            length=6.0,
        ).value
        for m in (0.3, 0.5, 0.8, 1.2)
    ]
    assert all(h_vals[i] < h_vals[i + 1] for i in range(len(h_vals) - 1))
