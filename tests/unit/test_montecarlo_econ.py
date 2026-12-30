"""Unit tests for Monte Carlo economic decision analysis."""

from __future__ import annotations

import numpy as np
import pytest

from refineguard.economics.decision import DecisionInputs
from refineguard.economics.montecarlo_econ import (
    EconDistributions,
    default_econ_distributions,
    mc_decision,
    sample_beta_mean_sd,
)
from refineguard.forecasting.kern_seaton import KernSeatonFit


def _make_ks_fit(a: float = 1e-6, b: float = 8e-4, cov_scale: float = 1e-15) -> KernSeatonFit:
    cov = np.array([[cov_scale, 0.0], [0.0, cov_scale]], dtype=np.float64)
    return KernSeatonFit(
        a=a,
        b=b,
        r0=0.0,
        rss=1e-8,
        n=100,
        cov=cov,
        converged=True,
        message="ok",
    )


def _make_dists(ks_fit: KernSeatonFit | None = None) -> EconDistributions:
    return default_econ_distributions(
        fuel_price_per_gj=8.0,
        c_clean=50000.0,
        downtime_h=48.0,
        margin_per_h=1000.0,
        eta_clean_mean=0.80,
        eta_clean_sd=0.05,
        b_growth_fit=ks_fit or _make_ks_fit(),
        furnace_efficiency=0.85,
    )


def test_sample_beta_mean_sd_recovers_moments() -> None:
    rng = np.random.default_rng(1)
    samples = sample_beta_mean_sd(mean=0.75, sd=0.08, n=20000, rng=rng)
    assert np.mean(samples) == pytest.approx(0.75, rel=0.02)
    assert np.std(samples, ddof=1) == pytest.approx(0.08, rel=0.02)


def test_sample_beta_mean_sd_raises_infeasible_sd() -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="Infeasible sd"):
        sample_beta_mean_sd(mean=0.5, sd=0.6, n=100, rng=rng)


def test_mc_decision_constant_margin_clean_always_better_or_worse() -> None:
    dists = _make_dists()

    def make_clean_better(draw: dict[str, float]) -> DecisionInputs:
        # continue costs 1000/h * 100h = 100,000; clean_now costs 0 + 0 = 0
        return DecisionInputs(
            cost_rate_fn=lambda _t: 1000.0,
            cost_rate_post_fn=lambda _t: 0.0,
            c_clean=0.0,
            downtime_h=0.0,
            margin_per_h=0.0,
            horizon_h=100.0,
            t_since_clean_now_h=0.0,
            assumption_ids=("ECON-03",),
        )

    def make_clean_worse(draw: dict[str, float]) -> DecisionInputs:
        # continue costs 0; clean_now costs 10,000
        return DecisionInputs(
            cost_rate_fn=lambda _t: 0.0,
            cost_rate_post_fn=lambda _t: 0.0,
            c_clean=10000.0,
            downtime_h=0.0,
            margin_per_h=0.0,
            horizon_h=100.0,
            t_since_clean_now_h=0.0,
            assumption_ids=("ECON-03",),
        )

    res_better = mc_decision(make_clean_better, dists, n=50, seed=42)
    assert res_better["p_clean_better"] == 1.0
    assert res_better["interval_label"] == "P10-P90"

    res_worse = mc_decision(make_clean_worse, dists, n=50, seed=42)
    assert res_worse["p_clean_better"] == 0.0


def test_mc_decision_determinism_same_seed() -> None:
    dists = _make_dists()

    def make_inputs(draw: dict[str, float]) -> DecisionInputs:
        return DecisionInputs(
            cost_rate_fn=lambda t: draw["fuel_price_per_gj"] * (1.0 + draw["b_growth"] * t),
            cost_rate_post_fn=lambda t: draw["fuel_price_per_gj"] * (1.0 - draw["eta_clean"]) * 0.1,
            c_clean=draw["c_clean"],
            downtime_h=draw["downtime_h"],
            margin_per_h=draw["margin_per_h"],
            horizon_h=500.0,
            t_since_clean_now_h=100.0,
            assumption_ids=("ECON-03",),
        )

    res1 = mc_decision(make_inputs, dists, n=40, seed=123)
    res2 = mc_decision(make_inputs, dists, n=40, seed=123)
    assert res1["p_clean_better"] == res2["p_clean_better"]
    assert res1["delta_j_p50"] == res2["delta_j_p50"]


def test_b_sampling_raises_when_invalid_fraction_exceeds_5_percent() -> None:
    # Mean b = 1e-4 with huge variance -> ~50 % of draws have b <= 0
    bad_fit = KernSeatonFit(
        a=1e-6,
        b=1e-4,
        r0=0.0,
        rss=1e-4,
        n=100,
        cov=np.array([[1e-12, 0.0], [0.0, 1.0]], dtype=np.float64),
        converged=True,
        message="ok",
    )
    dists = _make_dists(ks_fit=bad_fit)

    def make_inputs(draw: dict[str, float]) -> DecisionInputs:
        return DecisionInputs(
            cost_rate_fn=lambda _t: 100.0,
            cost_rate_post_fn=lambda _t: 10.0,
            c_clean=draw["c_clean"],
            downtime_h=draw["downtime_h"],
            margin_per_h=draw["margin_per_h"],
            horizon_h=100.0,
            t_since_clean_now_h=0.0,
            assumption_ids=("ECON-03",),
        )

    with pytest.raises(RuntimeError, match="exceeds 5 %"):
        mc_decision(make_inputs, dists, n=100, seed=5)
