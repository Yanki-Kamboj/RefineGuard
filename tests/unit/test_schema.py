"""Unit tests for the historian record schema."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from refineguard.data.schema import (
    REQUIRED_COLUMNS,
    HistorianRecord,
    validate_columns,
)


def _valid_kwargs() -> dict[str, Any]:
    return {
        "timestamp": "2026-01-01T00:00:00Z",
        "t_hot_in_c": 300.0,
        "t_hot_out_c": 240.0,
        "t_cold_in_c": 150.0,
        "t_cold_out_c": 210.0,
        "m_cold_kg_s": 60.0,
        "m_hot_kg_s": 55.0,
        "op_mode": "normal",
    }


def test_valid_record_passes() -> None:
    record = HistorianRecord(**_valid_kwargs())
    assert record.t_hot_in_c == 300.0
    assert record.m_cold_kg_s == 60.0
    assert record.op_mode == "normal"
    assert record.dp_tube_kpa is None
    assert record.timestamp.tzinfo is not None


def test_temperature_out_of_range_fails() -> None:
    kwargs = _valid_kwargs() | {"t_hot_in_c": 600.0}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_temperature_nan_fails() -> None:
    kwargs = _valid_kwargs() | {"t_cold_out_c": float("nan")}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_negative_flow_fails() -> None:
    kwargs = _valid_kwargs() | {"m_cold_kg_s": -1.0}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_invalid_op_mode_fails() -> None:
    kwargs = _valid_kwargs() | {"op_mode": "party"}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_extra_field_fails() -> None:
    kwargs = _valid_kwargs() | {"surprise_field": 1.0}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_naive_timestamp_fails() -> None:
    kwargs = _valid_kwargs() | {"timestamp": "2026-01-01T00:00:00"}
    with pytest.raises(ValidationError):
        HistorianRecord(**kwargs)


def test_non_utc_timezone_normalized_to_utc() -> None:
    kwargs = _valid_kwargs() | {"timestamp": "2026-01-01T05:30:00+05:30"}
    record = HistorianRecord(**kwargs)
    assert record.timestamp.hour == 0
    assert str(record.timestamp.tzinfo) == "UTC"


def test_validate_columns_accepts_required_plus_optional() -> None:
    validate_columns((*REQUIRED_COLUMNS, "dp_tube_kpa", "rho_cold_kg_m3"))


def test_validate_columns_reports_missing_and_unknown() -> None:
    with pytest.raises(ValueError, match="m_hot_kg_s"):
        validate_columns([column for column in REQUIRED_COLUMNS if column != "m_hot_kg_s"])
    with pytest.raises(ValueError, match="nonsense_col"):
        validate_columns((*REQUIRED_COLUMNS, "nonsense_col"))
