"""Unit tests for Monte Carlo sensitivity ranking and tornado swings."""

from __future__ import annotations

import numpy as np
import pytest

from refineguard.economics.sensitivity import spearman_ranking, top_driver, tornado_from_mc


def test_spearman_ranking_monotone_input_rho_one() -> None:
    rng = np.random.default_rng(42)
    x1 = np.linspace(1.0, 100.0, 200)
    x2 = rng.normal(0.0, 1.0, size=200)
    output = 3.0 * x1 + 5.0  # perfectly monotone with x1

    ranking = spearman_ranking({"x2": x2, "x1": x1}, output)
    assert ranking[0][0] == "x1"
    assert ranking[0][1] == pytest.approx(1.0, abs=1e-12)
    assert top_driver(ranking) == "x1"


def test_tornado_from_mc_swing_and_sorting() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    a = rng.uniform(0.0, 10.0, size=n)
    b = rng.uniform(0.0, 10.0, size=n)
    output = 10.0 * a + 1.0 * b

    tornado = tornado_from_mc({"b": b, "a": a}, output, low_pct=10.0, high_pct=90.0)
    assert len(tornado) == 2
    assert tornado[0]["name"] == "a"
    assert tornado[1]["name"] == "b"
    assert float(tornado[0]["swing"]) >= float(tornado[1]["swing"])
    for row in tornado:
        assert float(row["swing"]) == pytest.approx(
            float(row["high_output"]) - float(row["low_output"]), abs=1e-12
        )


def test_spearman_ranking_raises_on_length_mismatch_or_non_finite() -> None:
    draws = {"a": np.array([1.0, 2.0, 3.0])}
    with pytest.raises(ValueError, match="Length mismatch"):
        spearman_ranking(draws, np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="finite"):
        spearman_ranking(draws, np.array([1.0, np.nan, 3.0]))
