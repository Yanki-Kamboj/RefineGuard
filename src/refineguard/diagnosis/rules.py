"""Pure rule-based diagnosis for steady-state records and fouling trends."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd
from scipy.stats import theilslopes

from refineguard.analysis.reference import mann_kendall_test
from refineguard.config import Thresholds
from refineguard.diagnosis.classes import (
    MIN_TREND_DAYS,
    MK_ALPHA,
    Diagnosis,
    DiagnosisClass,
)

_INSTRUMENT_FLAGS: frozenset[str] = frozenset(
    {"stuck", "out_of_range", "rate_outlier", "missing", "temperature_cross"}
)
_OPERATIONAL_FLAGS: frozenset[str] = frozenset({"post_clean", "transient"})
_SECONDS_PER_DAY: float = 86400.0


def _parse_flags(raw_flags: object) -> set[str]:
    if raw_flags is None or (isinstance(raw_flags, float) and math.isnan(raw_flags)):
        return set()
    if isinstance(raw_flags, str):
        return {f.strip() for f in raw_flags.split(",") if f.strip()}
    if isinstance(raw_flags, (list, tuple, set, frozenset)):
        return {str(f).strip() for f in raw_flags if str(f).strip()}
    return set()


def _get_float(row: Mapping[str, object], *keys: str) -> float:
    for key in keys:
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, (int, float)):
                return float(val)
    return math.nan


def diagnose_record(
    row: Mapping[str, object],
    thresholds: Thresholds,
    reference_ok: bool,
    rf_band: float = 0.0,
) -> Diagnosis:
    """Classify a single steady-state record by priority rules R1..R5.

    Priority order:
    - R1 ``instrument_suspect``
    - R2 ``operational_change``
    - R3 ``insufficient_data``
    - R4 ``normal_variation``
    - R5 ``possible_fouling``
    """
    flags = _parse_flags(row.get("flags"))
    for col_flag in _INSTRUMENT_FLAGS:
        if bool(row.get(f"flag_{col_flag}", False)):
            flags.add(col_flag)

    # R1: instrument_suspect
    r1_reasons: list[str] = []
    matched_inst = sorted(flags & _INSTRUMENT_FLAGS)
    if matched_inst:
        r1_reasons.append(f"instrument flags present: {','.join(matched_inst)}")

    bal_err = _get_float(row, "balance_error_pct")
    if math.isfinite(bal_err) and abs(bal_err) > thresholds.balance_tolerance_pct:
        r1_reasons.append(
            f"balance_error={bal_err:.2f}% exceeds ±{thresholds.balance_tolerance_pct:.2f}%"
        )

    if r1_reasons:
        return Diagnosis(
            cls=DiagnosisClass.INSTRUMENT_SUSPECT,
            evidence=tuple(r1_reasons),
            rules_fired=("R1",),
            confidence_note="Row flagged by instrument/balance checks.",
        )

    # R2: operational_change
    r2_reasons: list[str] = []
    op_mode = row.get("op_mode")
    if op_mode is not None and str(op_mode) != "normal":
        r2_reasons.append(f"op_mode={op_mode!s} (not normal)")
    matched_op = sorted(flags & _OPERATIONAL_FLAGS)
    if matched_op:
        r2_reasons.append(f"operational flags present: {','.join(matched_op)}")

    if r2_reasons:
        return Diagnosis(
            cls=DiagnosisClass.OPERATIONAL_CHANGE,
            evidence=tuple(r2_reasons),
            rules_fired=("R2",),
            confidence_note="Row excluded due to operational mode or transient.",
        )

    # R3: insufficient_data
    rf_val = _get_float(row, "rf_cal_m2kw", "rf_cal", "rf_phys_m2kw")
    if not reference_ok or not math.isfinite(rf_val):
        reason = (
            "reference_ok=False"
            if not reference_ok
            else "rf_cal is non-finite (NaN)"
        )
        return Diagnosis(
            cls=DiagnosisClass.INSUFFICIENT_DATA,
            evidence=(reason,),
            rules_fired=("R3",),
            confidence_note="Insufficient reference or valid Rf data.",
        )

    # R4 / R5: normal_variation vs possible_fouling
    raw_band = row.get("rf_band", rf_band)
    band = float(raw_band) if isinstance(raw_band, (int, float)) else rf_band

    if abs(rf_val) <= band:
        return Diagnosis(
            cls=DiagnosisClass.NORMAL_VARIATION,
            evidence=(
                f"rf_cal={rf_val:.3e} m2·K/W within uncertainty band ±{band:.3e} m2·K/W",
            ),
            rules_fired=("R4",),
            confidence_note="Within calibration uncertainty of zero.",
        )

    if rf_val > band:
        return Diagnosis(
            cls=DiagnosisClass.POSSIBLE_FOULING,
            evidence=(
                f"rf_cal={rf_val:.3e} m2·K/W exceeds upper band +{band:.3e} m2·K/W",
            ),
            rules_fired=("R5",),
            confidence_note="Single-row positive Rf above uncertainty band.",
        )

    # Unclipped negative Rf outside band
    return Diagnosis(
        cls=DiagnosisClass.NORMAL_VARIATION,
        evidence=(
            f"rf_cal={rf_val:.3e} m2·K/W below -{band:.3e} m2·K/W (negative Rf unclipped)",
        ),
        rules_fired=("R4",),
        confidence_note="Negative Rf outside band; not positive fouling.",
    )


def diagnose_trend(
    rf_series_steady: pd.Series,
    timestamps: pd.Series,
    thresholds: Thresholds,
    has_instrument_suspect: bool = False,
) -> Diagnosis:
    """Classify a steady-state fouling trajectory using Mann-Kendall and Theil-Sen."""
    _ = thresholds  # retained in signature per contract
    valid_mask = rf_series_steady.notna() & timestamps.notna()
    rf_vals = rf_series_steady.loc[valid_mask].to_numpy(dtype=float)
    ts_vals = pd.to_datetime(timestamps.loc[valid_mask], utc=True)

    if len(rf_vals) < 3:
        return Diagnosis(
            cls=DiagnosisClass.INSUFFICIENT_DATA,
            evidence=(f"less than 30 days of steady data ({len(rf_vals)} samples)",),
            rules_fired=("T1",),
            confidence_note="Too few steady points for trend test.",
        )

    span_days = float((ts_vals.max() - ts_vals.min()).total_seconds() / _SECONDS_PER_DAY)
    if span_days < MIN_TREND_DAYS:
        return Diagnosis(
            cls=DiagnosisClass.INSUFFICIENT_DATA,
            evidence=(
                f"less than 30 days of steady data "
                f"({span_days:.1f} days < {MIN_TREND_DAYS:.0f} days)",
            ),
            rules_fired=("T1",),
            confidence_note="Insufficient time span for trend confirmation.",
        )

    t_days = (ts_vals - ts_vals.iloc[0]).dt.total_seconds().to_numpy(dtype=float) / _SECONDS_PER_DAY
    _, _, p_val = mann_kendall_test(rf_vals)
    ts_res = theilslopes(rf_vals, t_days)
    slope_per_day = float(ts_res.slope)

    if p_val < MK_ALPHA and slope_per_day > 0.0 and not has_instrument_suspect:
        return Diagnosis(
            cls=DiagnosisClass.CONFIRMED_DETERIORATION_TREND,
            evidence=(
                f"Theil-Sen slope={slope_per_day:.3e} m2·K/(W·day), "
                f"Mann-Kendall p={p_val:.4f} (< {MK_ALPHA}) over {span_days:.1f} days",
            ),
            rules_fired=("T2",),
            confidence_note="Statistically significant upward fouling trend.",
        )

    if slope_per_day > 0.0:
        fail_reason = (
            "instrument_suspect flags present in window"
            if has_instrument_suspect
            else f"Mann-Kendall p={p_val:.4f} >= {MK_ALPHA}"
        )
        return Diagnosis(
            cls=DiagnosisClass.POSSIBLE_FOULING,
            evidence=(
                f"Theil-Sen slope={slope_per_day:.3e} m2·K/(W·day) > 0, "
                f"not confirmed ({fail_reason})",
            ),
            rules_fired=("T3",),
            confidence_note="Positive slope without clean statistical confirmation.",
        )

    return Diagnosis(
        cls=DiagnosisClass.NORMAL_VARIATION,
        evidence=(
            f"no trend: Theil-Sen slope={slope_per_day:.3e} m2·K/(W·day), "
            f"Mann-Kendall p={p_val:.4f}",
        ),
        rules_fired=("T4",),
        confidence_note="No positive fouling trend detected.",
    )


def classify_series(
    results: pd.DataFrame,
    rf_band: float,
    reference_ok: bool,
    thresholds: Thresholds,
) -> pd.DataFrame:
    """Apply row-level ``diagnose_record`` across ``results`` without mutation."""
    out = results.copy()
    classes: list[str] = []
    rules_col: list[str] = []
    evidence_col: list[str] = []

    for idx in range(len(out)):
        row_dict = out.iloc[idx].to_dict()
        diag = diagnose_record(
            row=row_dict,
            thresholds=thresholds,
            reference_ok=reference_ok,
            rf_band=rf_band,
        )
        classes.append(diag.cls.value)
        rules_col.append(",".join(diag.rules_fired))
        evidence_col.append(" | ".join(diag.evidence))

    out["diagnosis_class"] = classes
    out["diagnosis_rules"] = rules_col
    out["diagnosis_evidence"] = evidence_col
    return out
