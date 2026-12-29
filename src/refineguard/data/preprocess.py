"""Regular-grid resampling and bounded gap handling for historian data.

Resampling computes time-weighted means within each bin without filling empty
bins. Gap filling linearly interpolates only short runs (``<= max_gap_steps``)
and never crosses ``op_mode`` changes or ``row_critical`` bins.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _deterministic_mode(series: pd.Series) -> object:
    """Return the mode of non-null values, breaking ties alphabetically."""
    non_null = series.dropna()
    if non_null.empty:
        return np.nan
    counts = non_null.astype(str).value_counts()
    max_count = int(counts.max())
    tied = sorted(str(val) for val, cnt in counts.items() if int(cnt) == max_count)
    return tied[0]


def resample_regular(
    df: pd.DataFrame,
    step_minutes: int,
    value_columns: Sequence[str],
) -> pd.DataFrame:
    """Resample an irregular time series to a regular grid via time-weighted means.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing a UTC-aware ``timestamp`` column.
    step_minutes : int
        Target regular grid spacing in minutes (must be > 0).
    value_columns : Sequence[str]
        Numeric columns to aggregate using time-weighted mean within each bin.

    Returns
    -------
    pd.DataFrame
        Resampled DataFrame with a regular ``timestamp`` column. Empty bins
        receive ``NaN`` for value columns, ``False`` for ``row_critical`` (if
        present), and ``NaN`` for ``op_mode`` (if present).

    Notes
    -----
    For ``op_mode``, ties in bin mode are broken deterministically by selecting
    the first value sorted alphabetically.
    """
    if step_minutes <= 0:
        raise ValueError(f"step_minutes must be > 0, got {step_minutes!r}")
    if df.empty:
        cols = ["timestamp", *value_columns]
        if "row_critical" in df.columns:
            cols.append("row_critical")
        if "op_mode" in df.columns:
            cols.append("op_mode")
        return pd.DataFrame(columns=cols)

    work = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    freq = f"{step_minutes}min"
    step_td = pd.Timedelta(minutes=step_minutes)

    bins = work["timestamp"].dt.floor(freq)
    bin_ends = bins + step_td
    next_ts = work["timestamp"].shift(-1)
    same_bin = bins == bins.shift(-1)
    effective_end = bin_ends.where(~same_bin, next_ts)
    weights = (effective_end - work["timestamp"]).dt.total_seconds().clip(lower=0.0)

    work = work.copy()
    work["_bin"] = bins
    work["_weight"] = weights

    grid = pd.date_range(start=bins.min(), end=bins.max(), freq=freq, tz="UTC")
    out = pd.DataFrame({"timestamp": grid})

    for col in value_columns:
        valid = work[col].notna() & (work["_weight"] > 0.0)
        if not valid.any():
            out[col] = np.nan
            continue
        sub = pd.DataFrame(
            {
                "_bin": work.loc[valid, "_bin"],
                "_wy": work.loc[valid, col].astype(float) * work.loc[valid, "_weight"],
                "_w": work.loc[valid, "_weight"],
            }
        )
        grouped = sub.groupby("_bin", sort=False).sum()
        mean_series = (grouped["_wy"] / grouped["_w"]).reindex(grid)
        out[col] = mean_series.to_numpy(dtype=float)

    if "row_critical" in df.columns:
        crit = (
            work.groupby("_bin", sort=False)["row_critical"]
            .max()
            .reindex(grid, fill_value=False)
        )
        out["row_critical"] = crit.to_numpy(dtype=bool)

    if "op_mode" in df.columns:
        modes = work.groupby("_bin", sort=False)["op_mode"].apply(_deterministic_mode).reindex(grid)
        out["op_mode"] = modes.to_numpy()

    return out


def fill_short_gaps(
    df: pd.DataFrame,
    columns: Sequence[str],
    max_gap_steps: int,
) -> pd.DataFrame:
    """Linearly interpolate NaN runs of length ``<= max_gap_steps`` only.

    Longer runs remain ``NaN``. Interpolation never crosses ``row_critical``
    bins or ``op_mode`` changes, and never fills a critical bin. Adds a boolean
    column ``interpolated_<column>`` for each column in ``columns``.
    """
    if max_gap_steps < 0:
        raise ValueError(f"max_gap_steps must be >= 0, got {max_gap_steps!r}")

    out = df.copy()
    has_critical = "row_critical" in out.columns
    has_op_mode = "op_mode" in out.columns
    n = len(out)

    for col in columns:
        interp_col = f"interpolated_{col}"
        interp_mask = np.zeros(n, dtype=bool)
        values = out[col].to_numpy(dtype=float, copy=True)

        i = 0
        while i < n:
            if not np.isnan(values[i]):
                i += 1
                continue
            start = i
            while i < n and np.isnan(values[i]):
                i += 1
            end = i - 1
            run_len = end - start + 1

            # Must have valid endpoints on both sides and length <= max_gap_steps.
            if run_len > max_gap_steps or start == 0 or end == n - 1:
                continue

            if has_critical:
                if bool(out["row_critical"].iloc[start - 1 : end + 2].any()):
                    continue

            if has_op_mode:
                span_modes = out["op_mode"].iloc[start - 1 : end + 2].dropna().astype(str)
                if span_modes.empty or span_modes.nunique() > 1:
                    continue
                left_mode = out["op_mode"].iloc[start - 1]
                right_mode = out["op_mode"].iloc[end + 1]
                if pd.isna(left_mode) or pd.isna(right_mode) or str(left_mode) != str(right_mode):
                    continue

            y0 = values[start - 1]
            y1 = values[end + 1]
            if np.isnan(y0) or np.isnan(y1):
                continue

            steps = np.arange(1, run_len + 1, dtype=float)
            values[start : end + 1] = y0 + (y1 - y0) * (steps / (run_len + 1))
            interp_mask[start : end + 1] = True

        out[col] = values
        out[interp_col] = interp_mask

    return out


def gap_summary(df: pd.DataFrame, column: str) -> dict[str, int]:
    """Summarize missing-value runs in ``column``."""
    is_na = df[column].isna().to_numpy(dtype=bool)
    n_missing = int(is_na.sum())
    if n_missing == 0:
        return {"n_missing": 0, "n_runs": 0, "longest_run_steps": 0}

    padded = np.concatenate(([False], is_na, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    lengths = ends - starts
    return {
        "n_missing": n_missing,
        "n_runs": int(len(lengths)),
        "longest_run_steps": int(lengths.max()),
    }
