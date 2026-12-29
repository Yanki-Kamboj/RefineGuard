"""Unit tests for cleaning options, ΔJ, breakeven growth rate, and recommendations."""

from __future__ import annotations

import math

import pytest

from refineguard.economics.decision import (
    P_CANDIDATE,
    P_NOT_SUPPORTED,
    DecisionInputs,
    breakeven_growth_rate,
    delta_j,
    evaluate_options,
    recommend,
)

_FORBIDDEN_WORDS: tuple[str, ...] = ("shutdown", "must clean", "schedule")


def _make_inputs(rate_per_h: float, post_rate_per_h: float = 0.0) -> DecisionInputs:
    return DecisionInputs(
        cost_rate_fn=lambda _t: rate_per_h,
        cost_rate_post_fn=lambda _t: post_rate_per_h,
        c_clean=10_000.0,
        downtime_h=24.0,
        margin_per_h=500.0,
        horizon_h=1000.0,
        t_since_clean_now_h=500.0,
        assumption_ids=("ECON-01", "ECON-02"),
    )


def test_evaluate_options_and_delta_j() -> None:
    inp = _make_inputs(rate_per_h=100.0, post_rate_per_h=0.0)
    opts = evaluate_options(inp)

    assert opts["clean_now"].expected_cost == pytest.approx(10_000.0 + 24.0 * 500.0, abs=1e-6)
    assert opts["continue"].expected_cost == pytest.approx(100.0 * 1000.0, abs=1e-6)
    assert math.isnan(opts["continue"].p10)
    assert delta_j(opts) < 0.0


def test_breakeven_growth_rate_bisection_and_no_bracket() -> None:
    def make_b(b: float) -> DecisionInputs:
        # Cost rate rises monotonically with b: continue costs (b * 1e7) * 1000
        return _make_inputs(rate_per_h=b * 1e7, post_rate_per_h=0.0)

    b_star = breakeven_growth_rate(make_b, b_low=1e-7, b_high=1e-4, tol=1e-9)
    assert b_star is not None
    dj_lo = delta_j(evaluate_options(make_b(b_star * 0.99)))
    dj_hi = delta_j(evaluate_options(make_b(b_star * 1.01)))
    assert dj_lo > 0.0 > dj_hi

    assert breakeven_growth_rate(make_b, b_low=1e-4, b_high=2e-4) is None


def test_recommend_rules_and_no_forbidden_words() -> None:
    assert P_CANDIDATE == 0.8
    assert P_NOT_SUPPORTED == 0.5
    opts = evaluate_options(_make_inputs(rate_per_h=100.0))

    cases = [
        recommend(opts, -1000.0, 0.9, 1e-4, 2e-4, "supported", False),
        recommend(opts, -1000.0, 0.9, 1e-4, 2e-4, "benchmark_only", True),
        recommend(opts, -1000.0, None, 1e-4, 2e-4, "supported", True),
        recommend(opts, -1000.0, 0.9, 1e-4, 2e-4, "supported", True),
        recommend(opts, 1000.0, 0.3, 1e-4, 5e-5, "supported", True),
        recommend(opts, -500.0, 0.65, 1e-4, 1.1e-4, "supported", True),
    ]

    assert cases[0].state == "suppressed"
    assert cases[1].state == "suppressed"
    assert cases[2].state == "suppressed"
    assert cases[3].state == "candidate_for_review"
    assert cases[4].state == "cleaning_not_supported"
    assert cases[5].state == "inconclusive"

    for rec in cases:
        lower = rec.text.lower()
        for word in _FORBIDDEN_WORDS:
            assert word not in lower, f"Forbidden word {word!r} in {rec.text!r}"
