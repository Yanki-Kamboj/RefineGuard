"""Unit tests for regular-grid resampling, gap filling, and gap summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from refineguard.data.preprocess import fill_short_gaps, gap_summary, resample_regular


def test_resample_regular_time_weighted_mean_and_gaps() -> None:
    # Bin 00:00..00:05 has samples at 00:00 (val=10, holds 4 min) and 00:04 (val=20, holds 1 min)
    # Time-weighted mean = (10*4 + 20*1) / 5 = 12.0.
    # Bin 00:05..00:10 and 00:10..00:15 are empty (10-min gap) -> NaN.
    # Bin 00:15..00:20 has sample at 00:15 (val=30).
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:04:00Z",
                    "2026-01-01T00:15:00Z",
                ]
            ),
            "t_hot_in_c": [10.0, 20.0, 30.0],
            "row_critical": [False, True, False],
            "op_mode": ["startup", "normal", "normal"],
        }
    )
    df_orig = df.copy(deep=True)

    out = resample_regular(df, step_minutes=5, value_columns=["t_hot_in_c"])
    pd.testing.assert_frame_equal(df, df_orig)

    assert len(out) == 4
    assert out["t_hot_in_c"].iloc[0] == pytest.approx(12.0)
    assert np.isnan(out["t_hot_in_c"].iloc[1])
    assert np.isnan(out["t_hot_in_c"].iloc[2])
    assert out["t_hot_in_c"].iloc[3] == pytest.approx(30.0)
    assert bool(out["row_critical"].iloc[0]) is True
    assert bool(out["row_critical"].iloc[1]) is False
    # Tie between "normal" and "startup" breaks alphabetically -> "normal".
    assert out["op_mode"].iloc[0] == "normal"


def test_fill_short_gaps_respects_max_gap_and_critical_bins() -> None:
    n = 15
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="1h")
    vals = np.arange(n, dtype=float)
    # 2-step gap at indices 2, 3
    vals[2:4] = np.nan
    # 5-step gap at indices 6..10
    vals[6:11] = np.nan

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "t_hot_in_c": vals,
            "op_mode": ["normal"] * n,
            "row_critical": [False] * n,
        }
    )
    df_orig = df.copy(deep=True)

    out = fill_short_gaps(df, columns=["t_hot_in_c"], max_gap_steps=3)
    pd.testing.assert_frame_equal(df, df_orig)

    assert out["t_hot_in_c"].iloc[2] == pytest.approx(2.0)
    assert out["t_hot_in_c"].iloc[3] == pytest.approx(3.0)
    assert out["interpolated_t_hot_in_c"].iloc[2:4].all()
    assert not out["interpolated_t_hot_in_c"].iloc[0:2].any()
    assert out["t_hot_in_c"].iloc[6:11].isna().all()
    assert not out["interpolated_t_hot_in_c"].iloc[6:11].any()


def test_fill_short_gaps_does_not_fill_critical_bin_or_op_mode_change() -> None:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=8, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "t_hot_in_c": [10.0, np.nan, 12.0, 13.0, 14.0, np.nan, 16.0, 17.0],
            "op_mode": [
                "normal", "normal", "normal", "normal",
                "normal", "normal", "startup", "startup",
            ],
            "row_critical": [False, True, False, False, False, False, False, False],
        }
    )
    out = fill_short_gaps(df, columns=["t_hot_in_c"], max_gap_steps=3)
    assert np.isnan(out["t_hot_in_c"].iloc[1])
    assert np.isnan(out["t_hot_in_c"].iloc[5])
    assert not out["interpolated_t_hot_in_c"].any()


def test_gap_summary() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, np.nan, 2.0, np.nan, np.nan, np.nan, np.nan, 3.0]})
    df_orig = df.copy(deep=True)
    summary = gap_summary(df, "x")
    pd.testing.assert_frame_equal(df, df_orig)
    assert summary == {"n_missing": 6, "n_runs": 2, "longest_run_steps": 4}
