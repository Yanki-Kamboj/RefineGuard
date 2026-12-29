"""Unit tests for fouling resistance calculations and sample summaries."""

from __future__ import annotations

import numpy as np
import pytest

from refineguard.engineering.fouling_resistance import (
    classify_rf,
    fouling_resistance,
    fouling_resistance_with_samples,
)


def test_fouling_resistance_positive_and_negative() -> None:
    u_act, u_clean = 1000.0, 1200.0
    res = fouling_resistance(u_act, u_clean)
    assert res.value == pytest.approx((1.0 / u_act) - (1.0 / u_clean), abs=1e-12)
    assert res.flags == ()
    assert res.method == "fouling_resistance_difference"

    neg = fouling_resistance(1200.0, 1000.0)
    assert neg.value < 0.0
    assert "negative_rf" in neg.flags


def test_fouling_resistance_with_samples() -> None:
    u_clean = np.full(1000, 1000.0)
    u_act = np.linspace(800.0, 1000.0, 1000)
    summary = fouling_resistance_with_samples(u_act, u_clean)
    rf_expected = (1.0 / u_act) - (1.0 / u_clean)
    assert summary["p50"] == pytest.approx(float(np.percentile(rf_expected, 50.0)), abs=1e-9)
    assert summary["p5"] == pytest.approx(float(np.percentile(rf_expected, 5.0)), abs=1e-9)
    assert summary["p95"] == pytest.approx(float(np.percentile(rf_expected, 95.0)), abs=1e-9)
    assert set(summary.keys()) == {"p5", "p50", "p95", "mean", "snr"}


def test_fouling_resistance_with_samples_rejects_short() -> None:
    with pytest.raises(ValueError, match="length >= 100"):
        fouling_resistance_with_samples(np.ones(50), np.ones(50))


def test_classify_rf() -> None:
    assert classify_rf(1e-5, 2e-5, 3e-5) == "detectable_positive"
    assert classify_rf(-3e-5, -2e-5, -1e-5) == "detectable_negative"
    assert classify_rf(-1e-5, 0.5e-5, 2e-5) == "indistinguishable_from_zero"
