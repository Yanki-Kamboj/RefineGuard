"""Unit tests for unit validation and conversion helpers."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.units import (
    degC_to_K,
    degF_to_degC,
    degF_to_K,
    psi_to_kPa,
    require_finite,
    require_fraction,
    require_positive,
)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_require_positive_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="mass_flow"):
        require_positive("mass_flow", bad)


def test_require_positive_accepts_positive() -> None:
    require_positive("x", 1e-12)
    require_positive("x", 100.0)


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_require_fraction_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="frac"):
        require_fraction("frac", bad)


def test_require_fraction_accepts_bounds() -> None:
    require_fraction("f", 0.0)
    require_fraction("f", 0.5)
    require_fraction("f", 1.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_require_finite_raises(bad: float) -> None:
    with pytest.raises(ValueError, match="temp"):
        require_finite("temp", bad)


def test_require_finite_accepts_valid() -> None:
    require_finite("temp", -100.0)
    require_finite("temp", 0.0)
    require_finite("temp", 500.0)


def test_degF_to_K() -> None:  # noqa: N802
    assert degF_to_K(32.0) == pytest.approx(273.15, abs=1e-9)
    assert degF_to_K(212.0) == pytest.approx(373.15, abs=1e-9)


def test_degF_to_degC() -> None:  # noqa: N802
    assert degF_to_degC(212.0) == pytest.approx(100.0, abs=1e-9)
    assert degF_to_degC(32.0) == pytest.approx(0.0, abs=1e-9)
    assert degF_to_degC(-40.0) == pytest.approx(-40.0, abs=1e-9)


def test_degC_to_K() -> None:  # noqa: N802
    assert degC_to_K(0.0) == pytest.approx(273.15, abs=1e-9)
    assert degC_to_K(100.0) == pytest.approx(373.15, abs=1e-9)


def test_psi_to_kPa() -> None:  # noqa: N802
    assert psi_to_kPa(1.0) == pytest.approx(6.894757)
    assert psi_to_kPa(0.0) == 0.0
