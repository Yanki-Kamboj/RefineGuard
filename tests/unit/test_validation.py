"""Unit tests for non-destructive historian data validation."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from refineguard.config import Thresholds
from refineguard.data.validation import (
    check_direction,
    check_missing,
    check_range,
    check_rate,
    check_stuck,
    check_terminal_approach,
    run_validation,
)
from refineguard.engineering.lmtd import check_terminal_approach as lmtd_check_approach


def _make_df(n: int = 10) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "t_hot_in_c": np.linspace(300.0, 304.5, n),
            "t_hot_out_c": np.linspace(240.0, 244.5, n),
            "t_cold_in_c": np.linspace(150.0, 154.5, n),
            "t_cold_out_c": np.linspace(210.0, 214.5, n),
            "m_cold_kg_s": np.full(n, 60.0),
            "m_hot_kg_s": np.full(n, 55.0),
            "op_mode": ["normal"] * n,
        }
    )


def test_check_range_flags_exact_rows() -> None:
    df = _make_df(10)
    df.loc[2, "t_hot_in_c"] = -60.0
    df.loc[7, "t_hot_in_c"] = 550.0

    flags = check_range(df, "t_hot_in_c", lo=-50.0, hi=500.0)
    assert len(flags) == 2
    assert all(f.code == "out_of_range" and f.severity == "critical" for f in flags)
    assert "row 2" in flags[0].detail
    assert "row 7" in flags[1].detail


def test_check_direction_flags_violations() -> None:
    df = _make_df(4)
    df.loc[1, "t_hot_out_c"] = 305.0  # >= t_hot_in_c
    df.loc[2, "t_cold_out_c"] = 140.0  # <= t_cold_in_c

    flags = check_direction(df)
    codes = {f.code for f in flags}
    assert codes == {"hot_not_cooling", "cold_not_heating"}
    assert all(f.severity == "critical" for f in flags)


def test_check_terminal_approach_matches_lmtd_on_200_random_rows() -> None:
    rng = random.Random(21)
    rows = []
    for _ in range(200):
        rows.append(
            {
                "t_hot_in_c": rng.uniform(150.0, 350.0),
                "t_hot_out_c": rng.uniform(100.0, 300.0),
                "t_cold_in_c": rng.uniform(50.0, 200.0),
                "t_cold_out_c": rng.uniform(100.0, 320.0),
            }
        )
    df = pd.DataFrame(rows)
    vec_flags = check_terminal_approach(df)
    vec_rows = {int(f.detail.split(":")[0].replace("row ", "")) for f in vec_flags}

    scalar_rows = set()
    for idx, row in df.iterrows():
        res = lmtd_check_approach(
            float(row["t_hot_in_c"]),
            float(row["t_hot_out_c"]),
            float(row["t_cold_in_c"]),
            float(row["t_cold_out_c"]),
        )
        if "temperature_cross" in res:
            scalar_rows.add(int(idx))

    assert vec_rows == scalar_rows


def test_check_stuck_constant_vs_varying() -> None:
    df = _make_df(10)
    df["t_hot_in_c"] = 300.0
    stuck = check_stuck(df, "t_hot_in_c", window_hours=6.0, min_samples=4)
    assert stuck.iloc[3:].all()
    assert not stuck.iloc[:3].any()

    df_var = _make_df(10)
    varying = check_stuck(df_var, "t_hot_in_c", window_hours=6.0, min_samples=4)
    assert not varying.any()


def test_check_rate_flags_jump_and_not_first_row() -> None:
    df = _make_df(5)
    df["t_hot_in_c"] = [300.0, 305.0, 355.0, 356.0, 357.0]
    mask = check_rate(df, "t_hot_in_c", max_abs_rate_per_h=10.0)
    assert not bool(mask.iloc[0])
    assert not bool(mask.iloc[1])
    assert bool(mask.iloc[2])
    assert not bool(mask.iloc[3])


def test_check_missing_counts_nan() -> None:
    df = _make_df(6)
    df.loc[1, "m_cold_kg_s"] = np.nan
    df.loc[4, "m_cold_kg_s"] = np.nan

    flags = check_missing(df, ["m_cold_kg_s", "m_hot_kg_s"])
    assert len(flags) == 1
    assert flags[0].code == "missing"
    assert flags[0].column == "m_cold_kg_s"
    assert flags[0].severity == "warning"
    assert "2" in flags[0].detail


def test_run_validation_non_destructive_and_preserves_values() -> None:
    df = _make_df(10)
    df.loc[3, "m_hot_kg_s"] = -2.0
    df.loc[5, "t_cold_out_c"] = 310.0
    df_orig = df.copy(deep=True)

    out, flags = run_validation(df, Thresholds())

    pd.testing.assert_frame_equal(df, df_orig)
    assert len(out) == len(df)
    for col in df.columns:
        pd.testing.assert_series_equal(out[col], df[col])
    assert bool(out.loc[3, "row_critical"])
    assert bool(out.loc[5, "row_critical"])
    assert not out["row_steady_candidate"].any()
    assert len(flags) > 0
