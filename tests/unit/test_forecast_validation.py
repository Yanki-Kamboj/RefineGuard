"""Unit tests for rolling-origin splits, adoption decision, and envelope checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from refineguard.forecasting.kern_seaton import kern_seaton_predict
from refineguard.forecasting.validation import (
    OriginScore,
    adoption_decision,
    envelope_check,
    evaluate_rolling,
    rolling_origin_splits,
)


def test_rolling_origin_splits_count_and_no_leakage() -> None:
    splits = rolling_origin_splits(n=500, min_train=100, horizon=50, step=50, gap=0)
    expected: list[tuple[int, int, int]] = []
    train_end = 100
    while train_end + 50 <= 500:
        expected.append((train_end, train_end, train_end + 50))
        train_end += 50
    assert splits == expected

    splits_gap = rolling_origin_splits(n=500, min_train=100, horizon=50, step=50, gap=12)
    for tr_end, te_start, te_end in splits_gap:
        assert te_start >= tr_end + 12
        assert te_end == te_start + 50


def test_adoption_decision_rules() -> None:
    s1 = OriginScore(0, 1e-6, 2e-6, 1e-6, 2e-6, 0.90, 0.90)
    s2 = OriginScore(1, 1e-6, 2e-6, 1e-6, 2e-6, 0.90, 0.90)
    ok, reason = adoption_decision([s1, s2], min_origins=3)
    assert ok is False
    assert "minimum origins" in reason

    s_bad = OriginScore(2, 5e-6, 2e-6, 5e-6, 2e-6, 0.90, 0.90)
    ok_mae, reason_mae = adoption_decision([s_bad, s_bad, s_bad], min_origins=3)
    assert ok_mae is False
    assert "MAE" in reason_mae

    s_good = OriginScore(2, 1e-6, 2e-6, 1e-6, 2e-6, 0.90, 0.90)
    ok_yes, _ = adoption_decision([s1, s2, s_good], min_origins=3)
    assert ok_yes is True


def test_envelope_check() -> None:
    fit_df = pd.DataFrame(
        {
            "m_cold_kg_s": [60.0, 60.0],
            "m_hot_kg_s": [55.0, 55.0],
            "t_hot_in_c": [300.0, 300.0],
            "t_cold_in_c": [150.0, 150.0],
        }
    )
    ok_same, _ = envelope_check(fit_df, fit_df, rel=0.20)
    assert ok_same is True

    fc_high = fit_df.copy()
    fc_high["m_cold_kg_s"] = 78.0  # +30%
    ok_bad, reason_bad = envelope_check(fit_df, fc_high, rel=0.20)
    assert ok_bad is False
    assert "m_cold_kg_s" in reason_bad


def test_evaluate_rolling_noise_free_kern_seaton() -> None:
    t = np.arange(0.0, 500.0, 1.0)
    r = kern_seaton_predict(t, a=1e-6, b=0.002, r0=0.0)
    scores = evaluate_rolling(t, r, min_train=150, horizon=50, step=100, gap=0)
    assert len(scores) >= 3
    scale = float(np.max(r) - np.min(r))
    for sc in scores:
        assert sc.mae_kern / scale == pytest.approx(0.0, abs=1e-9)
