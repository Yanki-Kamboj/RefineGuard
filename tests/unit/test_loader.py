"""Unit tests for the strict historian CSV loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from refineguard.data.loader import load_historian_csv, to_si_units

_HEADER = (
    "timestamp,t_hot_in_c,t_hot_out_c,t_cold_in_c,t_cold_out_c,"
    "m_cold_kg_s,m_hot_kg_s,op_mode"
)

# Rows deliberately out of order to verify sorting.
_VALID_CSV = (
    f"{_HEADER}\n"
    "2026-01-01T02:00:00Z,290,230,146,200,57,53,normal\n"
    "2026-01-01T00:00:00Z,300,240,150,210,60,55,normal\n"
    "2026-01-01T01:00:00Z,295,235,148,205,58,54,normal\n"
)


def _write_csv(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "historian.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_valid_csv_loads_sorted_with_median_step(tmp_path: Path) -> None:
    df = load_historian_csv(_write_csv(tmp_path, _VALID_CSV))

    assert "timestamp" in df.columns  # timestamp is a column, not the index
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-01-01T00:00:00Z")
    assert df["t_hot_in_c"].iloc[0] == 300  # sorted back to the first timestamp
    assert df.attrs["median_step_s"] == pytest.approx(3600.0)


def test_duplicate_timestamps_raise_with_count(tmp_path: Path) -> None:
    content = (
        f"{_HEADER}\n"
        "2026-01-01T00:00:00Z,300,240,150,210,60,55,normal\n"
        "2026-01-01T00:00:00Z,301,241,151,211,61,56,normal\n"
        "2026-01-01T01:00:00Z,295,235,148,205,58,54,normal\n"
    )
    with pytest.raises(ValueError, match="1 duplicate timestamp"):
        load_historian_csv(_write_csv(tmp_path, content))


def test_unknown_column_raises(tmp_path: Path) -> None:
    content = (
        f"{_HEADER},nonsense_col\n"
        "2026-01-01T00:00:00Z,300,240,150,210,60,55,normal,1.0\n"
    )
    with pytest.raises(ValueError, match="nonsense_col"):
        load_historian_csv(_write_csv(tmp_path, content))


def test_missing_required_column_raises(tmp_path: Path) -> None:
    content = (
        "timestamp,t_hot_in_c,t_hot_out_c,t_cold_in_c,t_cold_out_c,"
        "m_cold_kg_s,op_mode\n"
        "2026-01-01T00:00:00Z,300,240,150,210,60,normal\n"
    )
    with pytest.raises(ValueError, match="m_hot_kg_s"):
        load_historian_csv(_write_csv(tmp_path, content))


def test_non_numeric_string_in_numeric_column_raises(tmp_path: Path) -> None:
    content = (
        f"{_HEADER}\n"
        "2026-01-01T00:00:00Z,300,240,150,210,abc,55,normal\n"
    )
    with pytest.raises(ValueError):
        load_historian_csv(_write_csv(tmp_path, content))


def test_naive_timestamps_raise(tmp_path: Path) -> None:
    content = (
        f"{_HEADER}\n"
        "2026-01-01T00:00:00,300,240,150,210,60,55,normal\n"
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        load_historian_csv(_write_csv(tmp_path, content))


def test_blank_cells_become_nan(tmp_path: Path) -> None:
    content = (
        f"{_HEADER},dp_tube_kpa\n"
        "2026-01-01T00:00:00Z,300,240,150,210,60,55,normal,50.0\n"
        "2026-01-01T01:00:00Z,295,235,148,205,58,54,normal,\n"
    )
    df = load_historian_csv(_write_csv(tmp_path, content))
    assert int(df["dp_tube_kpa"].isna().sum()) == 1
    assert df["dp_tube_kpa"].iloc[0] == 50.0


def test_single_row_records_nan_median_step(tmp_path: Path) -> None:
    content = f"{_HEADER}\n2026-01-01T00:00:00Z,300,240,150,210,60,55,normal\n"
    df = load_historian_csv(_write_csv(tmp_path, content))
    assert pd.isna(df.attrs["median_step_s"])


def test_to_si_units_converts_degf() -> None:
    df = pd.DataFrame({"t_hot_in": [212.0, 32.0]})
    out = to_si_units(df, {"t_hot_in": "degF"})
    assert out["t_hot_in"].iloc[0] == pytest.approx(100.0, abs=1e-9)
    assert out["t_hot_in"].iloc[1] == pytest.approx(0.0, abs=1e-9)


def test_to_si_units_converts_psi_and_keeps_nan() -> None:
    df = pd.DataFrame({"p_cold_in": [100.0, float("nan")]})
    out = to_si_units(df, {"p_cold_in": "psi"})
    assert out["p_cold_in"].iloc[0] == pytest.approx(689.4757, rel=1e-6)
    assert pd.isna(out["p_cold_in"].iloc[1])


def test_to_si_units_unsupported_unit_raises() -> None:
    df = pd.DataFrame({"t_hot_in": [212.0]})
    with pytest.raises(NotImplementedError, match="kelvin"):
        to_si_units(df, {"t_hot_in": "kelvin"})


def test_to_si_units_missing_column_raises() -> None:
    df = pd.DataFrame({"t_hot_in": [212.0]})
    with pytest.raises(ValueError, match="missing_column"):
        to_si_units(df, {"missing_column": "degF"})


def test_to_si_units_does_not_mutate_input() -> None:
    df = pd.DataFrame({"t_hot_in": [212.0]})
    to_si_units(df, {"t_hot_in": "degF"})
    assert df["t_hot_in"].iloc[0] == 212.0
