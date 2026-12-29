"""Crude oil property correlations with provenance tags.

Every correlation in this module is approximate. Constants that are not
verified against an original source carry assumption IDs ``PROP-01`` through
``PROP-04`` (see docs/assumptions_register.md and docs/correlations.md).
No property value may be used in performance calculations without a
provenance tag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from refineguard.engineering.units import require_finite, require_positive

_API_NUMERATOR: float = 141.5
_API_OFFSET: float = 131.5
_WATER_DENSITY_60F: float = 999.016  # kg/m3, water density at 60 °F (15.56 °C)
_T_REF_60F_C: float = 15.56
_ALPHA_DENSITY_PER_K: float = 0.00075  # 1/K, ASSUMED (PROP-01)
_CST_TO_M2S: float = 1e-6  # 1 cSt = 1e-6 m2/s
_WALTHER_OFFSET: float = 0.7
_ZERO_C_IN_K: float = 273.15
_ABS_ZERO_C: float = -273.15
_WALTHER_MIN_NU_CST: float = 0.3  # Walther domain: log10(nu + 0.7) > 0 requires nu > 0.3 cSt
_THERMAL_CONDUCTIVITY_PLACEHOLDER: float = 0.13  # W/(m·K), placeholder (PROP-04)


class Provenance(StrEnum):
    """Origin classification for a physical property value."""

    MEASURED_CONTINUOUS = "measured_continuous"
    LAB = "lab"
    CORRELATED = "correlated"
    DEFAULT = "default"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PropertyValue:
    """A physical property value with provenance metadata.

    Attributes
    ----------
    value : float
        Property value in the stated unit.
    unit : str
        Physical unit string (e.g. ``"kg/m3"``, ``"Pa·s"``).
    provenance : Provenance
        Origin classification of the value.
    assumption_id : str
        Assumption register entry ID (e.g. ``"PROP-01"``).
    source_note : str
        Human-readable note describing the source and verification status.
    """

    value: float
    unit: str
    provenance: Provenance
    assumption_id: str
    source_note: str


@dataclass(frozen=True)
class CpCoefficients:
    """Coefficients of the placeholder linear specific heat correlation.

    Notes
    -----
    ``t_ref_c`` records the reference temperature at which the coefficient
    set was defined. It is retained for provenance only; the correlation
    uses the absolute temperature in °C.
    """

    a0: float
    a1: float
    a2: float
    t_ref_c: float


# Placeholder coefficients (NOT verified against any source). Replace in Phase 2 review.
DEFAULT_CP_COEFFICIENTS: CpCoefficients = CpCoefficients(
    a0=1900.0, a1=3.0, a2=0.0, t_ref_c=20.0
)


def density_from_api(api_gravity: float, t_c: float) -> PropertyValue:
    """Compute crude density from API gravity and temperature.

    Formula
    -------
    - Specific gravity at 60 °F (standard API definition):
      ``sg60 = 141.5 / (api_gravity + 131.5)``
    - Density at 15.56 °C (60 °F): ``rho_60 = sg60 * 999.016`` kg/m³
      (999.016 kg/m³ is the density of water at 60 °F).
    - Temperature correction (ASSUMED, PROP-01):
      ``rho(T) = rho_60 * (1 - alpha * (T - 15.56))`` with
      ``alpha = 0.00075`` 1/K. Verify against ASTM D1250 tables.

    Parameters
    ----------
    api_gravity : float
        API gravity, must satisfy ``0 < api_gravity <= 80``.
    t_c : float
        Temperature in °C, must lie in ``[-20, 300]``.

    Returns
    -------
    PropertyValue
        Density in kg/m³ with provenance ``"correlated"`` and assumption ID
        ``"PROP-01"``.

    Raises
    ------
    ValueError
        If any input is non-finite or outside its validity range.
    """
    require_finite("api_gravity", api_gravity)
    require_finite("t_c", t_c)
    if not (0.0 < api_gravity <= 80.0):
        raise ValueError(f"api_gravity must be in (0, 80], got {api_gravity!r}")
    if not (-20.0 <= t_c <= 300.0):
        raise ValueError(f"t_c must be in [-20, 300] °C, got {t_c!r}")

    sg60 = _API_NUMERATOR / (api_gravity + _API_OFFSET)
    rho_60 = sg60 * _WATER_DENSITY_60F
    rho = rho_60 * (1.0 - _ALPHA_DENSITY_PER_K * (t_c - _T_REF_60F_C))

    return PropertyValue(
        value=rho,
        unit="kg/m3",
        provenance=Provenance.CORRELATED,
        assumption_id="PROP-01",
        source_note=(
            "API-gravity definition with ASSUMED linear temperature "
            "coefficient alpha=0.00075 1/K; verify against ASTM D1250 tables."
        ),
    )


def specific_heat_cp(coeffs: CpCoefficients, t_c: float) -> PropertyValue:
    """Compute crude specific heat capacity from a linear coefficient set.

    Formula
    -------
    ``cp(T) = a0 + a1 * T + a2 * T**2`` (T in °C, cp in J/(kg·K)).

    Parameters
    ----------
    coeffs : CpCoefficients
        Coefficient set. ``DEFAULT_CP_COEFFICIENTS`` are placeholders and are
        not verified against any source.
    t_c : float
        Temperature in °C. Must be finite.

    Returns
    -------
    PropertyValue
        Specific heat in J/(kg·K) with assumption ID ``"PROP-02"`` and
        provenance ``"default"`` when the default coefficient set is used,
        ``"correlated"`` otherwise.
    """
    require_finite("t_c", t_c)
    require_finite("a0", coeffs.a0)
    require_finite("a1", coeffs.a1)
    require_finite("a2", coeffs.a2)

    cp = coeffs.a0 + coeffs.a1 * t_c + coeffs.a2 * t_c * t_c
    is_default = coeffs == DEFAULT_CP_COEFFICIENTS

    return PropertyValue(
        value=cp,
        unit="J/(kg·K)",
        provenance=Provenance.DEFAULT if is_default else Provenance.CORRELATED,
        assumption_id="PROP-02",
        source_note=(
            "placeholder linear form; replace with verified correlation in Phase 2 review."
        ),
    )


def viscosity_walther(
    points: tuple[tuple[float, float, float], tuple[float, float, float]],
    t_c: float,
    rho_at_t_c: float,
) -> PropertyValue:
    """Interpolate dynamic viscosity using the ASTM D341 (Walther) form.

    The Walther form is widely used for petroleum fractions. Verify the
    constant form against ASTM D341 before validation.

    Formula
    -------
    ``log10(log10(nu + 0.7)) = A - B * log10(T_K)`` with kinematic viscosity
    ``nu`` in cSt and ``T_K`` in kelvin. ``A`` and ``B`` are fitted from the
    two supplied lab points.

    Unit conversions (stated explicitly):
    - Kinematic from dynamic viscosity:
      ``nu [cSt] = mu [Pa·s] / rho [kg/m³] * 1e6``
    - ``1 cSt = 1e-6 m²/s``, so ``mu [Pa·s] = nu [cSt] * 1e-6 * rho [kg/m³]``.

    Parameters
    ----------
    points : tuple[tuple[float, float, float], tuple[float, float, float]]
        Two lab points, each ``(t_c, mu_pa_s, rho_kg_m3)``: temperature in °C,
        dynamic viscosity in Pa·s, and density in kg/m³ at that point.
        Requires distinct temperatures and valid positive viscosities.
    t_c : float
        Target temperature in °C.
    rho_at_t_c : float
        Density in kg/m³ at the target temperature, supplied by the caller to
        keep this function pure (no coupling to density_from_api).

    Returns
    -------
    PropertyValue
        Dynamic viscosity in Pa·s with provenance ``"lab"`` and assumption ID
        ``"PROP-03"``.

    Raises
    ------
    ValueError
        If temperatures coincide, inputs are non-finite or non-positive, the
        kinematic viscosity falls below the Walther domain (0.3 cSt), or the
        interpolated result is non-finite or non-positive.
    """
    (t1_c, mu1, rho1), (t2_c, mu2, rho2) = points
    require_finite("t1_c", t1_c)
    require_finite("t2_c", t2_c)
    require_finite("t_c", t_c)
    require_positive("mu1", mu1)
    require_positive("mu2", mu2)
    require_positive("rho1", rho1)
    require_positive("rho2", rho2)
    require_positive("rho_at_t_c", rho_at_t_c)

    if t1_c == t2_c:
        raise ValueError("Lab points must have distinct temperatures for the Walther fit.")
    if t1_c <= _ABS_ZERO_C or t2_c <= _ABS_ZERO_C or t_c <= _ABS_ZERO_C:
        raise ValueError("All temperatures must be above absolute zero.")

    # Dynamic -> kinematic viscosity in cSt.
    nu1_cst = mu1 / rho1 * 1e6
    nu2_cst = mu2 / rho2 * 1e6
    if nu1_cst <= _WALTHER_MIN_NU_CST or nu2_cst <= _WALTHER_MIN_NU_CST:
        raise ValueError(
            "Kinematic viscosity at each lab point must exceed 0.3 cSt "
            f"for the Walther form, got {nu1_cst!r} and {nu2_cst!r} cSt."
        )

    y1 = math.log10(math.log10(nu1_cst + _WALTHER_OFFSET))
    y2 = math.log10(math.log10(nu2_cst + _WALTHER_OFFSET))
    x1 = math.log10(t1_c + _ZERO_C_IN_K)
    x2 = math.log10(t2_c + _ZERO_C_IN_K)

    # Fit y = A - B * x.
    b = (y1 - y2) / (x2 - x1)
    a = y1 + b * x1

    x_t = math.log10(t_c + _ZERO_C_IN_K)
    y_t = a - b * x_t
    nu_t_cst = 10.0 ** (10.0**y_t) - _WALTHER_OFFSET

    if not math.isfinite(nu_t_cst) or nu_t_cst <= 0.0:
        raise ValueError(f"Walther interpolation produced invalid viscosity {nu_t_cst!r} cSt.")

    mu_t = nu_t_cst * _CST_TO_M2S * rho_at_t_c
    if not math.isfinite(mu_t) or mu_t <= 0.0:
        raise ValueError(f"Walther interpolation produced invalid dynamic viscosity {mu_t!r}.")

    return PropertyValue(
        value=mu_t,
        unit="Pa·s",
        provenance=Provenance.LAB,
        assumption_id="PROP-03",
        source_note=(
            "ASTM D341 Walther form fitted from two lab points; "
            "verify constant form against ASTM D341 before validation."
        ),
    )


def thermal_conductivity_default(t_c: float) -> PropertyValue:
    """Return the constant default crude thermal conductivity.

    The temperature argument is accepted for interface symmetry but is
    unused in the MVP: a temperature-independent placeholder value of
    0.13 W/(m·K) is returned (assumption PROP-04).

    Parameters
    ----------
    t_c : float
        Temperature in °C (unused in the MVP; must be finite).

    Returns
    -------
    PropertyValue
        Thermal conductivity in W/(m·K) with provenance ``"default"`` and
        assumption ID ``"PROP-04"``.
    """
    require_finite("t_c", t_c)
    return PropertyValue(
        value=_THERMAL_CONDUCTIVITY_PLACEHOLDER,
        unit="W/(m·K)",
        provenance=Provenance.DEFAULT,
        assumption_id="PROP-04",
        source_note="constant placeholder; temperature accepted but unused in MVP.",
    )


def flag_property_uncertainty(pv: PropertyValue) -> tuple[str, ...]:
    """Flag property values whose provenance limits their usability.

    Parameters
    ----------
    pv : PropertyValue
        Property value to inspect.

    Returns
    -------
    tuple[str, ...]
        ``("default_property",)`` for default provenance,
        ``("unavailable",)`` for unavailable provenance, otherwise ``()``.
    """
    if pv.provenance is Provenance.DEFAULT:
        return ("default_property",)
    if pv.provenance is Provenance.UNAVAILABLE:
        return ("unavailable",)
    return ()
