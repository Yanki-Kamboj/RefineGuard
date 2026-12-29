"""Unit validation and explicit boundary conversion helpers."""

from __future__ import annotations

import math

_PSI_TO_KPA: float = 6.894757
_ZERO_C_IN_K: float = 273.15


def require_finite(name: str, value: float) -> None:
    """Validate that a numeric input is finite (not NaN or infinite).

    Parameters
    ----------
    name : str
        Parameter name included in the error message.
    value : float
        Value to validate.

    Raises
    ------
    ValueError
        If ``value`` is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def require_positive(name: str, value: float) -> None:
    """Validate that a numeric input is finite and strictly positive.

    Parameters
    ----------
    name : str
        Parameter name included in the error message.
    value : float
        Value to validate.

    Raises
    ------
    ValueError
        If ``value`` is not finite or ``value <= 0``.
    """
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def require_fraction(name: str, value: float) -> None:
    """Validate that a numeric input is finite and lies in ``[0, 1]``.

    Parameters
    ----------
    name : str
        Parameter name included in the error message.
    value : float
        Value to validate.

    Raises
    ------
    ValueError
        If ``value`` is not finite or outside ``[0, 1]``.
    """
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")


def degF_to_K(t: float) -> float:  # noqa: N802
    """Convert temperature from degrees Fahrenheit to Kelvin.

    Formula
    -------
    ``K = (t - 32) * 5 / 9 + 273.15``

    References
    ----------
    Exact SI definition of the Celsius-Kelvin offset (273.15 K) and the
    Fahrenheit-Celsius scale factor (5/9).

    Parameters
    ----------
    t : float
        Temperature in degrees Fahrenheit.

    Returns
    -------
    float
        Temperature in Kelvin.
    """
    require_finite("t", t)
    return (t - 32.0) * 5.0 / 9.0 + _ZERO_C_IN_K


def degF_to_degC(t: float) -> float:  # noqa: N802
    """Convert temperature from degrees Fahrenheit to degrees Celsius.

    Formula
    -------
    ``C = (t - 32) * 5 / 9``

    References
    ----------
    Exact Fahrenheit-Celsius scale factor (5/9) and offset (32 °F = 0 °C).

    Parameters
    ----------
    t : float
        Temperature in degrees Fahrenheit.

    Returns
    -------
    float
        Temperature in degrees Celsius.
    """
    require_finite("t", t)
    return (t - 32.0) * 5.0 / 9.0


def degC_to_K(t: float) -> float:  # noqa: N802
    """Convert temperature from degrees Celsius to Kelvin.

    Formula
    -------
    ``K = t + 273.15``

    References
    ----------
    Exact SI definition of the Celsius-Kelvin offset (273.15 K).

    Parameters
    ----------
    t : float
        Temperature in degrees Celsius.

    Returns
    -------
    float
        Temperature in Kelvin.
    """
    require_finite("t", t)
    return t + _ZERO_C_IN_K


def psi_to_kPa(p: float) -> float:  # noqa: N802
    """Convert pressure from pounds per square inch to kilopascals.

    Formula
    -------
    ``kPa = p * 6.894757``

    References
    ----------
    NIST SP 811 conversion factor: 1 lbf/in² (psi) = 6.894757 kPa (rounded to 7 significant digits).

    Parameters
    ----------
    p : float
        Pressure in psi.

    Returns
    -------
    float
        Pressure in kPa.
    """
    require_finite("p", p)
    return p * _PSI_TO_KPA
