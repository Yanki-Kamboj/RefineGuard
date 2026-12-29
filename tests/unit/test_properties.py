"""Unit tests for crude oil property correlations."""

from __future__ import annotations

import math

import pytest

from refineguard.engineering.properties import (
    DEFAULT_CP_COEFFICIENTS,
    CpCoefficients,
    PropertyValue,
    Provenance,
    density_from_api,
    flag_property_uncertainty,
    specific_heat_cp,
    thermal_conductivity_default,
    viscosity_walther,
)

# Known Walther model used for round-trip tests (arbitrary but realistic A, B).
_WALTHER_A: float = 8.0
_WALTHER_B: float = 3.0


def _model_nu_cst(t_c: float) -> float:
    """Generate kinematic viscosity (cSt) from the known Walther model."""
    y = _WALTHER_A - _WALTHER_B * math.log10(t_c + 273.15)
    return 10.0 ** (10.0**y) - 0.7


def test_density_from_api_at_60f() -> None:
    # Expected value computed from the formula (not hard-coded).
    sg60 = 141.5 / (30.0 + 131.5)
    expected = sg60 * 999.016
    res = density_from_api(30.0, 15.56)
    assert abs(res.value - expected) < 0.5
    assert 850.0 < res.value < 900.0
    assert res.provenance is Provenance.CORRELATED
    assert res.assumption_id == "PROP-01"
    assert res.unit == "kg/m3"


def test_density_decreases_with_temperature() -> None:
    temps = [20.0, 60.0, 100.0, 150.0, 200.0]
    vals = [density_from_api(30.0, t).value for t in temps]
    assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))


@pytest.mark.parametrize("api", [0.0, -5.0, 90.0])
def test_density_rejects_invalid_api(api: float) -> None:
    with pytest.raises(ValueError, match="api_gravity"):
        density_from_api(api, 20.0)


@pytest.mark.parametrize("t_c", [400.0, -30.0])
def test_density_rejects_invalid_temperature(t_c: float) -> None:
    with pytest.raises(ValueError, match="t_c"):
        density_from_api(30.0, t_c)


def test_specific_heat_default_coefficients() -> None:
    res = specific_heat_cp(DEFAULT_CP_COEFFICIENTS, 20.0)
    assert res.value == pytest.approx(1900.0 + 3.0 * 20.0, rel=1e-12)
    assert res.provenance is Provenance.DEFAULT
    assert res.assumption_id == "PROP-02"


def test_specific_heat_custom_coefficients_correlated() -> None:
    coeffs = CpCoefficients(a0=1850.0, a1=3.5, a2=0.0, t_ref_c=20.0)
    res = specific_heat_cp(coeffs, 100.0)
    assert res.value == pytest.approx(1850.0 + 3.5 * 100.0, rel=1e-12)
    assert res.provenance is Provenance.CORRELATED


def test_viscosity_walther_round_trip() -> None:
    rho1, rho2, rho3 = 860.0, 840.0, 850.0
    p1 = (100.0, _model_nu_cst(100.0) * 1e-6 * rho1, rho1)
    p2 = (150.0, _model_nu_cst(150.0) * 1e-6 * rho2, rho2)
    t3 = 125.0
    expected_mu = _model_nu_cst(t3) * 1e-6 * rho3

    res = viscosity_walther((p1, p2), t3, rho3)
    assert res.value == pytest.approx(expected_mu, rel=0.01)
    assert res.provenance is Provenance.LAB
    assert res.assumption_id == "PROP-03"
    assert res.unit == "Pa·s"


def test_viscosity_walther_raises_for_equal_temperatures() -> None:
    p = (100.0, 0.01, 850.0)
    with pytest.raises(ValueError, match="distinct temperatures"):
        viscosity_walther((p, p), 120.0, 850.0)


def test_viscosity_walther_monotonic_decreasing() -> None:
    rho1, rho2 = 860.0, 840.0
    p1 = (80.0, _model_nu_cst(80.0) * 1e-6 * rho1, rho1)
    p2 = (160.0, _model_nu_cst(160.0) * 1e-6 * rho2, rho2)
    temps = [90.0, 110.0, 130.0, 150.0]
    mus = [viscosity_walther((p1, p2), t, 850.0).value for t in temps]
    assert all(mus[i] > mus[i + 1] for i in range(len(mus) - 1))


def test_thermal_conductivity_default() -> None:
    res = thermal_conductivity_default(150.0)
    assert res.value == pytest.approx(0.13)
    assert res.provenance is Provenance.DEFAULT
    assert res.assumption_id == "PROP-04"


def test_flag_property_uncertainty() -> None:
    default_pv = PropertyValue(
        value=0.13, unit="W/(m·K)", provenance=Provenance.DEFAULT,
        assumption_id="PROP-04", source_note="note",
    )
    assert flag_property_uncertainty(default_pv) == ("default_property",)

    unavailable_pv = PropertyValue(
        value=float("nan"), unit="-", provenance=Provenance.UNAVAILABLE,
        assumption_id="PROP-04", source_note="note",
    )
    assert flag_property_uncertainty(unavailable_pv) == ("unavailable",)

    lab_pv = PropertyValue(
        value=0.01, unit="Pa·s", provenance=Provenance.LAB,
        assumption_id="PROP-03", source_note="note",
    )
    assert flag_property_uncertainty(lab_pv) == ()

    correlated = density_from_api(30.0, 20.0)
    assert flag_property_uncertainty(correlated) == ()
