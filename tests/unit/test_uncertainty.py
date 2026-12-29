"""Unit tests for Monte Carlo input distributions and summary utilities."""

from __future__ import annotations

import numpy as np
import pytest

from refineguard.engineering.uncertainty import (
    InputDistribution,
    convergence_ratio,
    percentile_summary,
    sample_inputs,
)


def test_normal_rel_sample_sd() -> None:
    dist = InputDistribution("flow", "normal_rel", 100.0, 0.01, "UNC-01")
    rng = np.random.default_rng(1)
    samples = sample_inputs([dist], n=20000, rng=rng)["flow"]
    assert float(np.std(samples)) == pytest.approx(1.0, rel=0.05)


def test_lognormal_always_positive() -> None:
    dist = InputDistribution("factor", "lognormal", 1.0, 0.5, "HT-06")
    rng = np.random.default_rng(2)
    samples = sample_inputs([dist], n=5000, rng=rng)["factor"]
    assert np.all(samples > 0.0)


def test_strictly_positive_rejects_negative_sample() -> None:
    dist = InputDistribution("wide", "normal_abs", 1.0, 5.0, "UNC-02", strictly_positive=True)
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="strictly_positive"):
        sample_inputs([dist], n=100, rng=rng)


def test_percentile_summary_rejects_nan_and_matches_median() -> None:
    arr = np.linspace(0.0, 10.0, 201)
    summary = percentile_summary(arr)
    assert summary["p50"] == pytest.approx(float(np.median(arr)), abs=1e-12)
    assert summary["interval_width"] == pytest.approx(summary["p95"] - summary["p5"], abs=1e-12)

    bad = arr.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        percentile_summary(bad)


def test_convergence_ratio_zero_for_identical() -> None:
    s = {"p5": 0.0001, "p50": 0.0002, "p95": 0.0003}
    assert convergence_ratio(s, s) == 0.0
