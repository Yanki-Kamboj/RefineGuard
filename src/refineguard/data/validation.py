"""Data validation rules and quality flags for historian time-series data.

Validation is strictly non-destructive: it adds quality flags and boolean
flag columns without modifying values, dropping rows, or filling gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from refineguard.config import Thresholds
from refineguard.data.schema import REQUIRED_COLUMNS

Severity = Literal["info", "warning", "critical"]

_TEMP_COLUMNS: tuple[str, ...] = (
    "t_hot_in_c",
    "t_hot_out_c",
    "t_cold_in_c",
    "t_cold_out_c",
)
_FLOW_COLUMNS: tuple[str, ...] = ("m_cold_kg_s", "m_hot_kg_s")
_STUCK_MIN_SAMPLES: int = 4
_DEFAULT_MAX_ABS_RATE_C_PER_H: float = 50.0

RULES: dict[str, dict[str, str]] = {
    "V-01_hot": {"code": "hot_not_cooling", "severity": "critical"},
    "V-01_cold": {"code": "cold_not_heating", "severity": "critical"},
    "V-02": {"code": "temperature_cross", "severity": "critical"},
    "V-10": {"code": "stuck", "severity": "warning"},
    "V-11": {"code": "rate_outlier", "severity": "warning"},
    "RANGE": {"code": "out_of_range", "severity": "critical"},
    "MISSING": {"code": "missing", "severity": "warning"},
    "NEG_FLOW": {"code": "negative_flow", "severity": "critical"},
}


@dataclass(frozen=True)
class QualityFlag:
    """Immutable data-quality flag emitted by validation checks."""

    code: str
    column: str | None
    severity: Severity
    detail: str


def check_range(df: pd.DataFrame, column: str, lo: float, hi: float) -> list[QualityFlag]:
    """Flag rows where ``column`` falls outside ``[lo, hi]``."""
    series = df[column]
    mask = series.notna() & ((series < lo) | (series > hi))
    flags: list[QualityFlag] = []
    for idx in df.index[mask]:
        val = series.loc[idx]
        flags.append(
            QualityFlag(
                code="out_of_range",
                column=column,
                severity="critical",
                detail=f"row {idx}: {val!r} outside [{lo}, {hi}]",
            )
        )
    return flags


def check_direction(df: pd.DataFrame) -> list[QualityFlag]:
    """Flag rows violating hot cooling or cold heating temperature directions."""
    flags: list[QualityFlag] = []

    hot_valid = df["t_hot_in_c"].notna() & df["t_hot_out_c"].notna()
    hot_bad = hot_valid & (df["t_hot_out_c"] >= df["t_hot_in_c"])
    for idx in df.index[hot_bad]:
        flags.append(
            QualityFlag(
                code="hot_not_cooling",
                column="t_hot_out_c",
                severity="critical",
                detail=(
                    f"row {idx}: t_hot_out_c ({df.loc[idx, 't_hot_out_c']}) "
                    f">= t_hot_in_c ({df.loc[idx, 't_hot_in_c']})"
                ),
            )
        )

    cold_valid = df["t_cold_in_c"].notna() & df["t_cold_out_c"].notna()
    cold_bad = cold_valid & (df["t_cold_out_c"] <= df["t_cold_in_c"])
    for idx in df.index[cold_bad]:
        flags.append(
            QualityFlag(
                code="cold_not_heating",
                column="t_cold_out_c",
                severity="critical",
                detail=(
                    f"row {idx}: t_cold_out_c ({df.loc[idx, 't_cold_out_c']}) "
                    f"<= t_cold_in_c ({df.loc[idx, 't_cold_in_c']})"
                ),
            )
        )

    return flags


def check_terminal_approach(df: pd.DataFrame) -> list[QualityFlag]:
    """Vectorized terminal-approach check matching ``lmtd.check_terminal_approach``."""
    valid = (
        df["t_hot_in_c"].notna()
        & df["t_hot_out_c"].notna()
        & df["t_cold_in_c"].notna()
        & df["t_cold_out_c"].notna()
    )
    cross = valid & (
        ((df["t_hot_in_c"] - df["t_cold_out_c"]) <= 0.0)
        | ((df["t_hot_out_c"] - df["t_cold_in_c"]) <= 0.0)
    )
    flags: list[QualityFlag] = []
    for idx in df.index[cross]:
        flags.append(
            QualityFlag(
                code="temperature_cross",
                column=None,
                severity="critical",
                detail=f"row {idx}: counter-current terminal approach <= 0",
            )
        )
    return flags


def check_stuck(
    df: pd.DataFrame,
    column: str,
    window_hours: float,
    min_samples: int,
) -> pd.Series:
    """Return boolean mask where rolling std is zero with >= ``min_samples``."""
    if min_samples < 2:
        raise ValueError(f"min_samples must be >= 2, got {min_samples!r}")
    if window_hours <= 0.0:
        raise ValueError(f"window_hours must be > 0, got {window_hours!r}")

    indexed = pd.Series(df[column].to_numpy(), index=pd.DatetimeIndex(df["timestamp"]))
    window = pd.Timedelta(hours=window_hours)
    roller = indexed.rolling(window, min_periods=min_samples)
    rolling_std = roller.std(ddof=0)
    rolling_count = roller.count()
    stuck_mask = (rolling_count >= min_samples) & (rolling_std == 0.0)
    return pd.Series(stuck_mask.fillna(False).to_numpy(dtype=bool), index=df.index)


def check_rate(
    df: pd.DataFrame,
    column: str,
    max_abs_rate_per_h: float,
) -> pd.Series:
    """Return boolean mask where |d(column)/dt| > ``max_abs_rate_per_h``.

    The first row is never flagged.
    """
    if max_abs_rate_per_h <= 0.0:
        raise ValueError(
            f"max_abs_rate_per_h must be > 0, got {max_abs_rate_per_h!r}"
        )

    dt_hours = df["timestamp"].diff().dt.total_seconds() / 3600.0
    dv = df[column].diff()
    valid = dt_hours.notna() & (dt_hours > 0.0) & dv.notna()
    rate = (dv / dt_hours).abs()
    mask = (valid & (rate > max_abs_rate_per_h)).fillna(False)
    if len(mask) > 0:
        mask.iloc[0] = False
    return mask.astype(bool)


def check_missing(df: pd.DataFrame, columns: Sequence[str]) -> list[QualityFlag]:
    """Emit a warning ``QualityFlag`` for each column containing NaN values."""
    flags: list[QualityFlag] = []
    for col in columns:
        if col not in df.columns:
            continue
        nan_count = int(df[col].isna().sum())
        if nan_count > 0:
            flags.append(
                QualityFlag(
                    code="missing",
                    column=col,
                    severity="warning",
                    detail=f"{nan_count} missing value(s) in {col}",
                )
            )
    return flags


def run_validation(
    df: pd.DataFrame, thresholds: Thresholds
) -> tuple[pd.DataFrame, list[QualityFlag]]:
    """Run all validation checks without modifying original values or rows.

    Notes
    -----
    ``row_steady_candidate`` is initialized to ``False`` everywhere; steady-state
    window detection is implemented in Phase 5.
    """
    out = df.copy()
    all_flags: list[QualityFlag] = []

    # 1. Range checks (temperatures + flows)
    flag_out_of_range = pd.Series(False, index=out.index, dtype=bool)
    for col in _TEMP_COLUMNS:
        if col in out.columns:
            col_flags = check_range(out, col, thresholds.temp_min_c, thresholds.temp_max_c)
            all_flags.extend(col_flags)
            s = out[col]
            flag_out_of_range |= s.notna() & (
                (s < thresholds.temp_min_c) | (s > thresholds.temp_max_c)
            )

    flag_negative_flow = pd.Series(False, index=out.index, dtype=bool)
    for col in _FLOW_COLUMNS:
        if col in out.columns:
            s = out[col]
            neg_mask = s.notna() & (s < 0.0)
            flag_negative_flow |= neg_mask
            for idx in out.index[neg_mask]:
                all_flags.append(
                    QualityFlag(
                        code="negative_flow",
                        column=col,
                        severity="critical",
                        detail=f"row {idx}: {col} ({s.loc[idx]!r}) < 0",
                    )
                )
            over_mask = s.notna() & (s > thresholds.flow_max_kg_s)
            flag_out_of_range |= over_mask
            for idx in out.index[over_mask]:
                all_flags.append(
                    QualityFlag(
                        code="out_of_range",
                        column=col,
                        severity="critical",
                        detail=f"row {idx}: {s.loc[idx]!r} > {thresholds.flow_max_kg_s}",
                    )
                )

    # 2. Direction & terminal approach
    dir_flags = check_direction(out)
    all_flags.extend(dir_flags)
    flag_hot_not_cooling = (
        out["t_hot_in_c"].notna()
        & out["t_hot_out_c"].notna()
        & (out["t_hot_out_c"] >= out["t_hot_in_c"])
    )
    flag_cold_not_heating = (
        out["t_cold_in_c"].notna()
        & out["t_cold_out_c"].notna()
        & (out["t_cold_out_c"] <= out["t_cold_in_c"])
    )

    cross_flags = check_terminal_approach(out)
    all_flags.extend(cross_flags)
    flag_temperature_cross = (
        out["t_hot_in_c"].notna()
        & out["t_hot_out_c"].notna()
        & out["t_cold_in_c"].notna()
        & out["t_cold_out_c"].notna()
        & (
            ((out["t_hot_in_c"] - out["t_cold_out_c"]) <= 0.0)
            | ((out["t_hot_out_c"] - out["t_cold_in_c"]) <= 0.0)
        )
    )

    # 3. Stuck & rate checks across temperature columns
    flag_stuck = pd.Series(False, index=out.index, dtype=bool)
    flag_rate_outlier = pd.Series(False, index=out.index, dtype=bool)
    for col in _TEMP_COLUMNS:
        if col in out.columns:
            stuck_col = check_stuck(
                out, col, thresholds.stuck_window_hours, _STUCK_MIN_SAMPLES
            )
            flag_stuck |= stuck_col
            for idx in out.index[stuck_col]:
                all_flags.append(
                    QualityFlag(
                        code="stuck",
                        column=col,
                        severity="warning",
                        detail=f"row {idx}: {col} stuck over {thresholds.stuck_window_hours} h",
                    )
                )

            rate_col = check_rate(out, col, _DEFAULT_MAX_ABS_RATE_C_PER_H)
            flag_rate_outlier |= rate_col
            for idx in out.index[rate_col]:
                all_flags.append(
                    QualityFlag(
                        code="rate_outlier",
                        column=col,
                        severity="warning",
                        detail=f"row {idx}: {col} rate exceeds {_DEFAULT_MAX_ABS_RATE_C_PER_H} C/h",
                    )
                )

    # 4. Missing required columns
    req_cols = [c for c in REQUIRED_COLUMNS if c in out.columns]
    all_flags.extend(check_missing(out, req_cols))
    flag_missing = out[req_cols].isna().any(axis=1) if req_cols else pd.Series(
        False, index=out.index, dtype=bool
    )

    out["flag_out_of_range"] = flag_out_of_range
    out["flag_negative_flow"] = flag_negative_flow
    out["flag_hot_not_cooling"] = flag_hot_not_cooling
    out["flag_cold_not_heating"] = flag_cold_not_heating
    out["flag_temperature_cross"] = flag_temperature_cross
    out["flag_stuck"] = flag_stuck
    out["flag_rate_outlier"] = flag_rate_outlier
    out["flag_missing"] = flag_missing

    out["row_critical"] = (
        flag_out_of_range
        | flag_negative_flow
        | flag_hot_not_cooling
        | flag_cold_not_heating
        | flag_temperature_cross
    )
    # Steady-state window detection is deferred to Phase 5.
    out["row_steady_candidate"] = False

    return out, all_flags
