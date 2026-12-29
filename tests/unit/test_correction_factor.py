"""Unit tests for TEMA 1-2 LMTD correction factor F."""

from __future__ import annotations

import math
import random

import pytest

from refineguard.engineering.correction_factor import (
    F_LIMIT,
    F_WARN,
    f_factor_1_2,
    f_factor_status,
)


def _direct_formula(p: float, r: float) -> float:
    """Published Bowman et al. (1940) general formula for verification."""
    s = math.sqrt(r * r + 1.0)
    return (
        (s / (r - 1.0))
        * math.log((1.0 - p) / (1.0 - p * r))
        / math.log((2.0 - p * (r + 1.0 - s)) / (2.0 - p * (r + 1.0 + s)))
    )


def test_limit_form_matches_general_near_r_eq_1() -> None:
    for p in (0.1, 0.25, 0.4):
        th_in = 200.0
        tc_in = 100.0
        tc_out = tc_in + p * (th_in - tc_in)
        th_out_eq = th_in - 1.0 * (tc_out - tc_in)
        th_out_near = th_in - (1.0 + 1e-6) * (tc_out - tc_in)

        f_lim = f_factor_1_2(th_in, th_out_eq, tc_in, tc_out)
        f_gen = f_factor_1_2(th_in, th_out_near, tc_in, tc_out)
        assert f_lim.is_valid()
        assert f_gen.is_valid()
        assert f_lim.value == pytest.approx(f_gen.value, rel=1e-4)


def test_asymptote_small_p_approaches_one() -> None:
    th_in = 200.0
    tc_in = 100.0
    p = 1e-6
    tc_out = tc_in + p * (th_in - tc_in)
    th_out = th_in - 2.0 * (tc_out - tc_in)
    res = f_factor_1_2(th_in, th_out, tc_in, tc_out)
    assert res.is_valid()
    assert res.value == pytest.approx(1.0, abs=1e-4)


def test_f_in_unit_interval_random_100() -> None:
    rng = random.Random(11)
    for _ in range(100):
        th_in = 300.0
        tc_in = 100.0
        p = rng.uniform(0.05, 0.35)
        r = rng.uniform(0.5, 2.0)
        # Ensure denominator 2 - P*(R + 1 + sqrt(R^2 + 1)) > 0
        s = math.sqrt(r * r + 1.0)
        if 2.0 - p * (r + 1.0 + s) <= 0.05 or p * r >= 0.95:
            continue
        tc_out = tc_in + p * (th_in - tc_in)
        th_out = th_in - r * (tc_out - tc_in)
        res = f_factor_1_2(th_in, th_out, tc_in, tc_out)
        assert res.is_valid()
        assert 0.0 < res.value <= 1.0 + 1e-12


def test_benchmark_direct_formula() -> None:
    # Verify against Bowman et al. (1940) charts during Phase 1 review.
    # Valid interior point: P = 0.4, R = 1.5 (P*R = 0.6 < 1, denominator arg > 0).
    th_in, tc_in, tc_out, th_out = 200.0, 100.0, 140.0, 140.0
    p = (tc_out - tc_in) / (th_in - tc_in)
    r = (th_in - th_out) / (tc_out - tc_in)
    expected = _direct_formula(p, r)
    res = f_factor_1_2(th_in, th_out, tc_in, tc_out)
    assert res.value == pytest.approx(expected, abs=1e-9)
    assert 0.0 < res.value <= 1.0

    # Note: P = 0.5, R = 2.0 gives P*R = 1.0 (zero counter-flow approach),
    # which yields a singular logarithm and must be returned as invalid/NaN.
    boundary = f_factor_1_2(200.0, 100.0, 100.0, 150.0)
    assert math.isnan(boundary.value)
    assert "invalid" in boundary.flags


def test_invalid_p_and_temperature_validation() -> None:
    # P >= 1 (tc_out >= th_in)
    res = f_factor_1_2(200.0, 150.0, 100.0, 210.0)
    assert math.isnan(res.value)
    assert "invalid_p_range" in res.flags

    # Inconsistent temperature directions raise ValueError
    with pytest.raises(ValueError):
        f_factor_1_2(200.0, 150.0, 120.0, 100.0)
    with pytest.raises(ValueError):
        f_factor_1_2(200.0, 210.0, 100.0, 150.0)


def test_f_factor_status_thresholds() -> None:
    assert F_WARN == 0.80
    assert F_LIMIT == 0.75
    assert f_factor_status(0.90) == ()
    assert f_factor_status(0.78) == ("low_F",)
    assert f_factor_status(0.70) == ("temperature_cross_penalty",)
    assert f_factor_status(math.nan) == ("invalid",)
    assert f_factor_status(1.20) == ("invalid",)
