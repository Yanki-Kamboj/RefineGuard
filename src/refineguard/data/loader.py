"""Strict CSV loader for historian time-series data.

The loader never drops, fills, interpolates, or silently modifies values.
Rows are only sorted by timestamp; any data-quality problem is raised as an
error rather than silently repaired.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from refineguard.data.schema import OPTIONAL_COLUMNS, REQUIRED_COLUMNS, validate_columns
from refineguard.engineering.units import degF_to_degC, psi_to_kPa

_NON_NUMERIC_COLUMNS: frozenset[str] = frozenset({"timestamp", "op_mode"})
_NUMERIC_COLUMNS: tuple[str, ...] = (
    *(column for column in REQUIRED_COLUMNS if column not in _NON_NUMERIC_COLUMNS),
    *OPTIONAL_COLUMNS,
)

_CONVERTERS: dict[str, Callable[[float], float]] = {
    "degF": degF_to_degC,
    "psi": psi_to_kPa,
}


def load_historian_csv(path: Path) -> pd.DataFrame:
    """Load a historian CSV into a validated, sorted DataFrame.

    Behavior
    --------
    - Validates columns against the schema (unknown or missing columns are
      an error).
    - Parses the ``timestamp`` column as timezone-aware ISO 8601 and
      normalizes to UTC; naive timestamps raise ``ValueError``.
    - Sorts rows by timestamp and raises ``ValueError`` listing the count of
      duplicate timestamps (duplicates are never dropped silently).
    - Coerces numeric columns with ``pd.to_numeric(errors="raise")``; bad
      strings raise instead of becoming NaN. Blank cells become NaN, which
      is allowed and expected here (validation happens in a later step).
    - Records the median timestamp step in seconds in
      ``df.attrs["median_step_s"]`` (NaN for a single-row file). No
      resampling is performed.
    - Returns the DataFrame with ``timestamp`` as a column, not the index.

    Parameters
    ----------
    path : Path
        Path to a CSV file matching the historian schema.

    Returns
    -------
    pd.DataFrame
        Validated, time-sorted DataFrame.
    """
    df = pd.read_csv(path)
    validate_columns(list(df.columns))

    parsed = pd.to_datetime(df["timestamp"], errors="raise", format="ISO8601")
    if parsed.dt.tz is None:
        raise ValueError(
            f"timestamp column in {path} must contain timezone-aware ISO 8601 values (UTC)."
        )
    df["timestamp"] = parsed.dt.tz_convert("UTC")

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    duplicate_count = int(df["timestamp"].duplicated().sum())
    if duplicate_count > 0:
        raise ValueError(f"Found {duplicate_count} duplicate timestamp(s) in {path}.")

    for column in _NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="raise")

    steps = df["timestamp"].diff().dropna()
    if steps.empty:
        df.attrs["median_step_s"] = float("nan")
    else:
        df.attrs["median_step_s"] = float(steps.median().total_seconds())

    return df


def to_si_units(df: pd.DataFrame, unit_map: dict[str, str]) -> pd.DataFrame:
    """Convert field-unit columns to SI units, returning a new DataFrame.

    Supported conversions in the MVP: ``"degF"`` (to °C) and ``"psi"``
    (to kPa), applied through the pure helpers in
    ``refineguard.engineering.units``. Any other unit raises
    ``NotImplementedError``. NaN values pass through unchanged. Columns must
    contain numeric values or NaN.

    Note
    ----
    This function converts values only. Renaming columns to the SI schema
    names (for example ``t_hot_in`` to ``t_hot_in_c``) is the caller's
    responsibility.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame. It is never mutated.
    unit_map : dict[str, str]
        Mapping of column name to the unit currently used by that column,
        e.g. ``{"t_hot_in": "degF"}``.

    Returns
    -------
    pd.DataFrame
        New DataFrame with the converted columns.
    """
    result = df.copy()
    for column, unit in unit_map.items():
        if column not in result.columns:
            raise ValueError(
                f"unit_map references column {column!r}, which is not present in the DataFrame."
            )
        converter = _CONVERTERS.get(unit)
        if converter is None:
            raise NotImplementedError(
                f"Unsupported unit {unit!r}; supported units are {sorted(_CONVERTERS)}."
            )
        series = result[column]
        converted = series.copy()
        mask = series.notna()
        converted[mask] = series[mask].map(converter)
        result[column] = converted
    return result
