"""Shell-side convective heat transfer coefficient using Kern's method.

Scope limitation
----------------
Only Kern's idealized segmental-baffle correlation is implemented in the MVP.
Bell-Delaware is out of scope for the MVP.
"""

from __future__ import annotations

import math

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_positive

SHELL_MODEL_FORM_SIGMA_LN: float = 0.15
RE_SHELL_MIN: float = 2000.0
RE_SHELL_MAX: float = 1e6
PR_SHELL_MIN: float = 0.5
PR_SHELL_MAX: float = 1000.0


def equivalent_diameter_triangular(pitch: float, d_outer: float) -> float:
    """Compute Kern equivalent diameter for triangular tube pitch layout.

    Formula
    -------
    ``De = 4 * (sqrt(3)/4 * pitch^2 - pi * d_outer^2 / 8) / (pi * d_outer / 2)``
    """
    require_positive("pitch", pitch)
    require_positive("d_outer", d_outer)
    if pitch <= d_outer:
        raise ValueError(f"pitch must be > d_outer, got pitch={pitch!r}, d_outer={d_outer!r}")
    return (
        4.0
        * ((math.sqrt(3.0) / 4.0) * pitch * pitch - math.pi * d_outer * d_outer / 8.0)
        / (math.pi * d_outer / 2.0)
    )


def equivalent_diameter_square(pitch: float, d_outer: float) -> float:
    """Compute Kern equivalent diameter for square tube pitch layout.

    Formula
    -------
    ``De = 4 * (pitch^2 - pi * d_outer^2 / 4) / (pi * d_outer)``
    """
    require_positive("pitch", pitch)
    require_positive("d_outer", d_outer)
    if pitch <= d_outer:
        raise ValueError(f"pitch must be > d_outer, got pitch={pitch!r}, d_outer={d_outer!r}")
    return (
        4.0
        * (pitch * pitch - math.pi * d_outer * d_outer / 4.0)
        / (math.pi * d_outer)
    )


def shell_nusselt_kern(re_shell: float, pr: float, mu_ratio: float) -> float:
    """Compute shell-side Nusselt number using Kern's correlation.

    Coefficients are the commonly cited Kern-type form. They MUST be verified
    against the original Kern (1950) source or a current textbook edition
    before validation. See assumptions register entry HT-06.
    """
    require_positive("re_shell", re_shell)
    require_positive("pr", pr)
    require_positive("mu_ratio", mu_ratio)
    if not (RE_SHELL_MIN <= re_shell <= RE_SHELL_MAX):
        raise ValueError(
            f"Kern correlation requires 2000 <= Re_shell <= 1e6, got {re_shell!r}"
        )
    if not (PR_SHELL_MIN <= pr <= PR_SHELL_MAX):
        raise ValueError(
            f"Kern correlation requires 0.5 <= Pr <= 1000, got {pr!r}"
        )
    return float(0.36 * (re_shell**0.55) * (pr ** (1.0 / 3.0)) * (mu_ratio**0.14))


def shell_h(
    g_shell: float,
    d_equiv: float,
    mu: float,
    cp: float,
    k: float,
    mu_ratio: float,
    re_range_check: bool = True,
) -> CalcResult:
    """Compute shell-side convective heat transfer coefficient ``h_o``.

    Uncertainty note
    ----------------
    ``uncertainty`` is populated as ``h * SHELL_MODEL_FORM_SIGMA_LN``, a
    first-order approximation of 1-sigma model-form uncertainty. Phase 5 Monte
    Carlo propagation applies the lognormal factor directly rather than
    relying on this first-order field.

    Returns
    -------
    CalcResult
        Shell-side film coefficient in W/(m²·K) with assumption IDs
        ``("HT-06", "HT-07")``.
    """
    require_positive("g_shell", g_shell)
    require_positive("d_equiv", d_equiv)
    require_positive("mu", mu)
    require_positive("cp", cp)
    require_positive("k", k)
    require_positive("mu_ratio", mu_ratio)

    re_shell = g_shell * d_equiv / mu
    pr = cp * mu / k

    in_re_range = RE_SHELL_MIN <= re_shell <= RE_SHELL_MAX
    in_pr_range = PR_SHELL_MIN <= pr <= PR_SHELL_MAX

    if re_range_check and not (in_re_range and in_pr_range):
        return CalcResult(
            value=math.nan,
            unit="W/(m2·K)",
            flags=("unsupported_regime",),
            assumption_ids=("HT-06", "HT-07"),
            method="kern_shell_side",
        )

    if in_re_range and in_pr_range:
        nu = shell_nusselt_kern(re_shell, pr, mu_ratio)
    else:
        nu = 0.36 * (re_shell**0.55) * (pr ** (1.0 / 3.0)) * (mu_ratio**0.14)

    h_val = nu * k / d_equiv
    return CalcResult(
        value=h_val,
        unit="W/(m2·K)",
        uncertainty=h_val * SHELL_MODEL_FORM_SIGMA_LN,
        assumption_ids=("HT-06", "HT-07"),
        method="kern_shell_side",
    )
