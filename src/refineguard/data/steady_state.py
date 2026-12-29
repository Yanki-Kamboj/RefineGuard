"""Centered-window steady-state detection and cleaning transient masking."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from refineguard.config import Thresholds

_TEMP_COLUMNS: tuple[str, ...] = (
    "t_hot_in_c",
    "t_hot_out_c",
    "t_cold_in_c",
    "t_cold_out_c",
)
_MIN_COVERAGE_FRACTION: float = 0.80


def _centered_ols_abs_slope_ok(
    t_hours: np.ndarray,
    values: np.ndarray,
    window_n: int,
    max_abs_rate: float,
    min_samples: int,
) -> np.ndarray:
    """Vectorized centered-window degree-1 OLS slope check (equivalent to polyfit deg 1)."""
    n = len(values)
    ok = np.zeros(n, dtype=bool)
    if n < window_n or window_n < 2:
        return ok

    left_pad = (window_n - 1) // 2
    right_pad = window_n - 1 - left_pad

    t_win = sliding_window_view(t_hours, window_n)
    y_win = sliding_window_view(values, window_n)

    valid = np.isfinite(y_win) & np.isfinite(t_win)
    counts = valid.sum(axis=1)

    t_masked = np.where(valid, t_win, 0.0)
    y_masked = np.where(valid, y_win, 0.0)

    denom_cnt = np.maximum(counts, 1)
    t_mean = t_masked.sum(axis=1) / denom_cnt
    y_mean = y_masked.sum(axis=1) / denom_cnt

    dt = np.where(valid, t_win - t_mean[:, None], 0.0)
    dy = np.where(valid, y_win - y_mean[:, None], 0.0)

    sxx = (dt * dt).sum(axis=1)
    sxy = (dt * dy).sum(axis=1)

    valid_slope = (counts >= min_samples) & (sxx > 0.0)
    slope = np.where(valid_slope, sxy / np.where(sxx > 0.0, sxx, 1.0), np.inf)
    win_ok = valid_slope & (np.abs(slope) <= max_abs_rate)

    ok[left_pad : n - right_pad] = win_ok
    return ok


def steady_mask(df: pd.DataFrame, thresholds: Thresholds) -> pd.Series:
    """Detect steady-state rows over a centered window of ``thresholds.steady_min_hours``.

    Implemented with vectorized rolling and NumPy sliding-window operations (no
    Python loops over rows). Start and end edge rows where a full centered
    window cannot be formed are always ``False``.
    """
    n = len(df)
    if n < 2:
        return pd.Series(False, index=df.index, dtype=bool)

    dt_seconds = df["timestamp"].diff().dt.total_seconds().dropna()
    median_step_s = float(dt_seconds.median()) if not dt_seconds.empty else 0.0
    if median_step_s <= 0.0:
        return pd.Series(False, index=df.index, dtype=bool)

    step_hours = median_step_s / 3600.0
    expected_samples = thresholds.steady_min_hours / step_hours
    # Centered window covering steady_min_hours: e.g. 4h at 1h step -> 5 samples ([t-2h, t+2h]).
    window_n = max(2, int(round(expected_samples)) + 1)
    if n < window_n:
        return pd.Series(False, index=df.index, dtype=bool)

    min_samples = max(2, math.ceil(_MIN_COVERAGE_FRACTION * expected_samples))

    # Edge mask: False where a full centered window cannot be formed.
    left_pad = (window_n - 1) // 2
    right_pad = window_n - 1 - left_pad
    edge_ok = np.zeros(n, dtype=bool)
    edge_ok[left_pad : n - right_pad] = True
    steady = pd.Series(edge_ok, index=df.index, dtype=bool)

    # (a, b) Flow relative range <= steady_flow_rel & (f) sample count >= 80% expected.
    for flow_col in ("m_cold_kg_s", "m_hot_kg_s"):
        roller = df[flow_col].rolling(window_n, center=True, min_periods=min_samples)
        f_max = roller.max()
        f_min = roller.min()
        f_mean = roller.mean()
        f_cnt = roller.count()
        rel_range = (f_max - f_min) / f_mean
        flow_ok = (
            (f_cnt >= min_samples)
            & (f_mean > 0.0)
            & (rel_range <= thresholds.steady_flow_rel)
        )
        steady &= flow_ok.fillna(False).to_numpy(dtype=bool)

    # (c) |linear slope| <= steady_temp_rate_c_per_h for each temperature column.
    t_hours = (
        (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds().to_numpy(dtype=float)
        / 3600.0
    )
    for temp_col in _TEMP_COLUMNS:
        vals = df[temp_col].to_numpy(dtype=float)
        slope_ok = _centered_ols_abs_slope_ok(
            t_hours=t_hours,
            values=vals,
            window_n=window_n,
            max_abs_rate=thresholds.steady_temp_rate_c_per_h,
            min_samples=min_samples,
        )
        steady &= slope_ok

    # (d) op_mode == "normal" for all rows in the window.
    is_normal = (df["op_mode"] == "normal").astype(float)
    normal_ok = (
        is_normal.rolling(window_n, center=True, min_periods=window_n).min() == 1.0
    )
    steady &= normal_ok.fillna(False).to_numpy(dtype=bool)

    # (e) No row_critical in the window.
    if "row_critical" in df.columns:
        not_crit = (~df["row_critical"].astype(bool)).astype(float)
        crit_ok = (
            not_crit.rolling(window_n, center=True, min_periods=window_n).min() == 1.0
        )
        steady &= crit_ok.fillna(False).to_numpy(dtype=bool)

    return steady.astype(bool)


def steady_segments(
    df: pd.DataFrame,
    mask: pd.Series,
    min_rows: int,
) -> list[tuple[int, int]]:
    """Return ``(start, end_exclusive)`` index pairs for contiguous steady runs."""
    _ = df  # retained in signature per contract
    if min_rows <= 0:
        raise ValueError(f"min_rows must be > 0, got {min_rows!r}")
    arr = mask.to_numpy(dtype=bool)
    if arr.size == 0:
        return []

    padded = np.concatenate(([False], arr, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    return [
        (int(s), int(e))
        for s, e in zip(starts, ends, strict=True)
        if int(e - s) >= min_rows
    ]


def breaks_at_cleaning(
    cleaning_times: Sequence[pd.Timestamp],
    df: pd.DataFrame,
    post_clean_hours: float,
) -> pd.Series:
    """Return boolean mask True for rows within ``post_clean_hours`` after cleaning."""
    if post_clean_hours < 0.0:
        raise ValueError(f"post_clean_hours must be >= 0, got {post_clean_hours!r}")

    excluded = pd.Series(False, index=df.index, dtype=bool)
    if not cleaning_times or df.empty:
        return excluded

    window = pd.Timedelta(hours=post_clean_hours)
    ts = df["timestamp"]
    for clean_ts in cleaning_times:
        delta = ts - clean_ts
        excluded |= (delta >= pd.Timedelta(0)) & (delta <= window)
    return excluded
