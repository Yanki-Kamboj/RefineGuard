"""Historian time-series schema definitions and column validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, field_validator

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "t_hot_in_c",
    "t_hot_out_c",
    "t_cold_in_c",
    "t_cold_out_c",
    "m_cold_kg_s",
    "m_hot_kg_s",
    "op_mode",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "dp_tube_kpa",
    "dp_shell_kpa",
    "p_cold_in_kpa",
    "p_cold_out_kpa",
    "throughput_m3_h",
    "bypass_flow_kg_s",
    "api_gravity",
    "rho_cold_kg_m3",
)

OP_MODES: tuple[str, ...] = (
    "normal",
    "startup",
    "shutdown",
    "bypass",
    "cleaning",
    "abnormal",
)

_TEMP_MIN_C: float = -50.0
_TEMP_MAX_C: float = 500.0


class HistorianRecord(BaseModel):
    """One validated row of historian time-series data, in SI units.

    All temperatures are in °C, flows in kg/s, pressures in kPa, and the
    timestamp must be timezone-aware (normalized to UTC). Optional fields
    may be ``None``. Unknown fields are rejected (``extra="forbid"``).
    """

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    t_hot_in_c: float
    t_hot_out_c: float
    t_cold_in_c: float
    t_cold_out_c: float
    m_cold_kg_s: float
    m_hot_kg_s: float
    op_mode: str
    dp_tube_kpa: float | None = None
    dp_shell_kpa: float | None = None
    p_cold_in_kpa: float | None = None
    p_cold_out_kpa: float | None = None
    throughput_m3_h: float | None = None
    bypass_flow_kg_s: float | None = None
    api_gravity: float | None = None
    rho_cold_kg_m3: float | None = None

    @field_validator("timestamp")
    @classmethod
    def _check_timestamp_utc(cls, value: datetime) -> datetime:
        """Reject naive timestamps; normalize aware ones to UTC."""
        if value.tzinfo is None:
            raise ValueError("timestamp must be a timezone-aware datetime (UTC)")
        return value.astimezone(UTC)

    @field_validator("t_hot_in_c", "t_hot_out_c", "t_cold_in_c", "t_cold_out_c")
    @classmethod
    def _check_temperature(cls, value: float) -> float:
        """Require finite temperatures within the physical range [-50, 500] °C."""
        if not math.isfinite(value) or not (_TEMP_MIN_C <= value <= _TEMP_MAX_C):
            raise ValueError(
                f"temperature must be finite and in "
                f"[{_TEMP_MIN_C}, {_TEMP_MAX_C}] °C, got {value!r}"
            )
        return value

    @field_validator("m_cold_kg_s", "m_hot_kg_s")
    @classmethod
    def _check_flow(cls, value: float) -> float:
        """Require finite, non-negative mass flows."""
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"flow must be finite and >= 0 kg/s, got {value!r}")
        return value

    @field_validator("op_mode")
    @classmethod
    def _check_op_mode(cls, value: str) -> str:
        """Require a known operating mode value."""
        if value not in OP_MODES:
            raise ValueError(f"op_mode must be one of {list(OP_MODES)}, got {value!r}")
        return value


def validate_columns(columns: Sequence[str]) -> None:
    """Validate that a column name set satisfies the historian schema.

    Parameters
    ----------
    columns : Sequence[str]
        Column names present in a data source (e.g. ``df.columns``).

    Raises
    ------
    ValueError
        Listing any missing required columns and any unknown columns.
        Unknown columns are an error in the MVP.
    """
    column_list = list(columns)
    missing = [column for column in REQUIRED_COLUMNS if column not in column_list]
    known = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS)
    unknown = sorted({column for column in column_list if column not in known})

    if missing or unknown:
        details: list[str] = []
        if missing:
            details.append(f"missing required column(s): {missing}")
        if unknown:
            details.append(f"unknown column(s): {unknown}")
        raise ValueError("; ".join(details))
