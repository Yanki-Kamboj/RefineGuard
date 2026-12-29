"""Unit tests for centered-window steady-state detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from refineguard.config import Thresholds
from refineguard.data.steady_state import (
    breaks_at_cleaning,
    steady_mask,
    steady_segments,
)


def _make_steady_df(n: int = 48) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "t_hot_in_c": np.full(n, 300.0),
            "t_hot_out_c": np.full(n, 240.0),
            "t_cold_in_c": np.full(n, 150.0),
            "t_cold_out_c": np.full(n, 210.0),
            "m_cold_kg_s": np.full(n, 60.0),
            "m_hot_kg_s": np.full(n, 55.0),
            "op_mode": ["normal"] * n,
            "row_critical": [False] * n,
        }
    )


def test_steady_48h_constant_except_edges() -> None:
    df = _make_steady_df(48)
    mask = steady_mask(df, Thresholds())
    # 4h window at 1h step -> window_n = 5 -> first 2 and last 2 rows are False.
    assert not mask.iloc[:2].any()
    assert not mask.iloc[-2:].any()
    assert mask.iloc[2:-2].all()


def test_step_change_in_m_cold_and_m_hot() -> None:
    df_cold = _make_steady_df(48)
    df_cold.loc[24:, "m_cold_kg_s"] = 66.0  # +10%
    mask_cold = steady_mask(df_cold, Thresholds())
    assert not mask_cold.iloc[24]
    assert mask_cold.iloc[5]
    assert mask_cold.iloc[40]

    df_hot = _make_steady_df(48)
    df_hot.loc[24:, "m_hot_kg_s"] = 60.5  # +10%
    mask_hot = steady_mask(df_hot, Thresholds())
    assert not mask_hot.iloc[24]


def test_temperature_ramp_rate_rule() -> None:
    df_fast = _make_steady_df(48)
    df_fast["t_hot_in_c"] = 300.0 + np.arange(48, dtype=float) * 1.0  # 1 C/h > 0.2 C/h
    assert not steady_mask(df_fast, Thresholds()).any()

    df_slow = _make_steady_df(48)
    df_slow["t_hot_in_c"] = 300.0 + np.arange(48, dtype=float) * 0.05  # 0.05 C/h <= 0.2 C/h
    assert steady_mask(df_slow, Thresholds()).iloc[2:-2].all()


def test_op_mode_and_critical_and_coverage_rules() -> None:
    df_mode = _make_steady_df(48)
    df_mode.loc[24, "op_mode"] = "startup"
    mask_mode = steady_mask(df_mode, Thresholds())
    assert not mask_mode.iloc[24]
    assert mask_mode.iloc[5]

    df_crit = _make_steady_df(48)
    df_crit.loc[24, "row_critical"] = True
    mask_crit = steady_mask(df_crit, Thresholds())
    assert not mask_crit.iloc[24]

    # Missing > 20% of window samples around hour 24 fails coverage rule (min_samples=4 of 5).
    df_gap = _make_steady_df(48)
    df_gap.loc[23:24, "m_cold_kg_s"] = np.nan  # 2 missing in 5-sample window -> 3 < 4
    mask_gap = steady_mask(df_gap, Thresholds())
    assert not mask_gap.iloc[24]


def test_steady_segments() -> None:
    df = _make_steady_df(12)
    mask = pd.Series(
        [False, True, True, True, False, True, True, False, True, True, True, True]
    )
    segs = steady_segments(df, mask, min_rows=3)
    assert segs == [(1, 4), (8, 12)]


def test_breaks_at_cleaning() -> None:
    df = _make_steady_df(20)
    clean_t = df["timestamp"].iloc[5]
    excluded = breaks_at_cleaning([clean_t], df, post_clean_hours=4.0)
    assert not excluded.iloc[:5].any()
    assert excluded.iloc[5:10].all()
    assert not excluded.iloc[10:].any()
