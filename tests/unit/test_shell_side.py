"""Unit tests for Kern shell-side heat transfer calculations."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.shell_side import (
    SHELL_MODEL_FORM_SIGMA_LN,
    equivalent_diameter_square,
    equivalent_diameter_triangular,
    shell_h,
    shell_nusselt_kern,
)


def test_equivalent_diameters() -> None:
    pitch, d_outer = 0.0254, 0.01905
    expected_tri = (
        4.0
        * ((math.sqrt(3.0) / 4.0) * pitch**2 - math.pi * d_outer**2 / 8.0)
        / (math.pi * d_outer / 2.0)
    )
    de_tri = equivalent_diameter_triangular(pitch, d_outer)
    assert 0.0 < de_tri < pitch
    assert de_tri == pytest.approx(expected_tri, abs=1e-9)

    expected_sq = 4.0 * (pitch**2 - math.pi * d_outer**2 / 4.0) / (math.pi * d_outer)
    de_sq = equivalent_diameter_square(pitch, d_outer)
    assert 0.0 < de_sq < pitch
    assert de_sq == pytest.approx(expected_sq, abs=1e-9)


def test_equivalent_diameter_validation() -> None:
    with pytest.raises(ValueError):
        equivalent_diameter_triangular(0.01905, 0.01905)
    with pytest.raises(ValueError):
        equivalent_diameter_square(0.015, 0.01905)


def test_shell_nusselt_kern_bounds_and_monotonicity() -> None:
    with pytest.raises(ValueError):
        shell_nusselt_kern(100.0, 20.0, 1.0)
    with pytest.raises(ValueError):
        shell_nusselt_kern(5000.0, 2000.0, 1.0)

    nus = [shell_nusselt_kern(re, 20.0, 1.1) for re in (2500.0, 5000.0, 1e4, 5e4)]
    assert all(nus[i] < nus[i + 1] for i in range(len(nus) - 1))


def test_shell_h_uncertainty_and_regime_check() -> None:
    res = shell_h(
        g_shell=500.0,
        d_equiv=0.018,
        mu=0.002,
        cp=2200.0,
        k=0.12,
        mu_ratio=1.1,
    )
    assert res.is_valid()
    assert res.method == "kern_shell_side"
    assert res.uncertainty is not None
    assert res.uncertainty / res.value == pytest.approx(SHELL_MODEL_FORM_SIGMA_LN)

    low_re = shell_h(
        g_shell=50.0,
        d_equiv=0.018,
        mu=0.002,
        cp=2200.0,
        k=0.12,
        mu_ratio=1.1,
        re_range_check=True,
    )
    assert math.isnan(low_re.value)
    assert "unsupported_regime" in low_re.flags

    low_re_unchecked = shell_h(
        g_shell=50.0,
        d_equiv=0.018,
        mu=0.002,
        cp=2200.0,
        k=0.12,
        mu_ratio=1.1,
        re_range_check=False,
    )
    assert math.isfinite(low_re_unchecked.value)
