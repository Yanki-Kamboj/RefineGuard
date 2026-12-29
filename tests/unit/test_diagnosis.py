"""Unit tests for rule-based diagnosis and trend classification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from refineguard.config import Thresholds
from refineguard.diagnosis.classes import DiagnosisClass
from refineguard.diagnosis.rules import classify_series, diagnose_record, diagnose_trend


def test_r1_to_r5_individual_rules_and_priorities() -> None:
    th = Thresholds()

    # R1: instrument_suspect (flag & balance)
    d_r1 = diagnose_record(
        {"flags": "stuck", "op_mode": "normal", "rf_cal_m2kw": 1e-4}, th, True, rf_band=1e-5
    )
    assert d_r1.cls is DiagnosisClass.INSTRUMENT_SUSPECT
    assert d_r1.evidence

    d_r1_bal = diagnose_record(
        {"balance_error_pct": 8.0, "op_mode": "normal", "rf_cal_m2kw": 0.0}, th, True, rf_band=1e-5
    )
    assert d_r1_bal.cls is DiagnosisClass.INSTRUMENT_SUSPECT

    # R1 beats R2 when both op_mode="startup" and stuck flag are present
    d_prio12 = diagnose_record(
        {"flags": "stuck", "op_mode": "startup", "rf_cal_m2kw": 1e-4}, th, True, rf_band=1e-5
    )
    assert d_prio12.cls is DiagnosisClass.INSTRUMENT_SUSPECT

    # R2: operational_change
    d_r2 = diagnose_record(
        {"flags": "", "op_mode": "startup", "rf_cal_m2kw": 1e-4}, th, True, rf_band=1e-5
    )
    assert d_r2.cls is DiagnosisClass.OPERATIONAL_CHANGE
    assert d_r2.evidence

    # R3: insufficient_data beats R5 even when rf > band
    d_r3 = diagnose_record(
        {"flags": "", "op_mode": "normal", "rf_cal_m2kw": 1e-3}, th, False, rf_band=1e-5
    )
    assert d_r3.cls is DiagnosisClass.INSUFFICIENT_DATA
    assert d_r3.evidence

    # R4: normal_variation
    d_r4 = diagnose_record(
        {"flags": "", "op_mode": "normal", "rf_cal_m2kw": 5e-6}, th, True, rf_band=1e-5
    )
    assert d_r4.cls is DiagnosisClass.NORMAL_VARIATION
    assert d_r4.evidence

    # R5: possible_fouling
    d_r5 = diagnose_record(
        {"flags": "", "op_mode": "normal", "rf_cal_m2kw": 5e-5}, th, True, rf_band=1e-5
    )
    assert d_r5.cls is DiagnosisClass.POSSIBLE_FOULING
    assert d_r5.evidence


def test_diagnose_trend_cases() -> None:
    th = Thresholds()

    # 20 days -> insufficient_data
    ts_20 = pd.Series(pd.date_range("2026-01-01", periods=20, freq="1D", tz="UTC"))
    rf_20 = pd.Series(np.linspace(0.0, 1e-4, 20))
    d_short = diagnose_trend(rf_20, ts_20, th)
    assert d_short.cls is DiagnosisClass.INSUFFICIENT_DATA
    assert "less than 30 days" in d_short.evidence[0]

    # 120-day monotonic upward with low noise (seed 2) -> confirmed
    rng = np.random.default_rng(2)
    ts_120 = pd.Series(pd.date_range("2026-01-01", periods=120, freq="1D", tz="UTC"))
    rf_up = pd.Series(np.linspace(0.0, 5e-4, 120) + rng.normal(0.0, 5e-6, 120))
    d_conf = diagnose_trend(rf_up, ts_120, th, has_instrument_suspect=False)
    assert d_conf.cls is DiagnosisClass.CONFIRMED_DETERIORATION_TREND
    assert "m2·K/(W·day)" in d_conf.evidence[0]

    # Upward slope with instrument flag -> possible_fouling
    d_inst = diagnose_trend(rf_up, ts_120, th, has_instrument_suspect=True)
    assert d_inst.cls is DiagnosisClass.POSSIBLE_FOULING

    # Flat series -> normal_variation
    rf_flat = pd.Series(np.full(120, 1e-5))
    d_flat = diagnose_trend(rf_flat, ts_120, th)
    assert d_flat.cls is DiagnosisClass.NORMAL_VARIATION
    assert d_flat.evidence


def test_classify_series_non_mutating() -> None:
    df = pd.DataFrame(
        {
            "flags": ["", "stuck"],
            "op_mode": ["normal", "normal"],
            "rf_cal_m2kw": [5e-5, 0.0],
        }
    )
    df_orig = df.copy(deep=True)
    out = classify_series(df, rf_band=1e-5, reference_ok=True, thresholds=Thresholds())
    pd.testing.assert_frame_equal(df, df_orig)
    assert list(out["diagnosis_class"]) == ["possible_fouling", "instrument_suspect"]
