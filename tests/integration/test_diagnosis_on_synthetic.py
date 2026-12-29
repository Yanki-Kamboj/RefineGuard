"""Integration tests for rule-based diagnosis on synthetic scenarios."""

from __future__ import annotations

from pathlib import Path

from refineguard.analysis.reference import calibrated_rf
from refineguard.analysis.series import compute_series
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.diagnosis.classes import DiagnosisClass
from refineguard.diagnosis.rules import classify_series, diagnose_trend
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.synthetic.scenarios import (
    apply_sensor_overrides,
    build_inputs,
    load_scenario,
)
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIOS = PROJECT_ROOT / "configs" / "scenarios"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def _run_scenario(name: str) -> tuple[object, object]:
    geom = load_exchanger(E101A)
    scenario = load_scenario(SCENARIOS / f"{name}.yaml")
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
    specs = apply_sensor_overrides(default_sensor_specs(), scenario.sensors)
    observed = apply_sensors(truth, inputs, specs, seed=scenario.seed)
    thresholds = Thresholds()
    validated, _ = run_validation(observed, thresholds)
    results = compute_series(
        df=validated,
        geom=geom,
        cp_coeffs=DEFAULT_CP_COEFFICIENTS,
        viscosity_points=_VISC_POINTS,
        rho_cold_fn=lambda t: density_from_api(30.0, t),
        thresholds=thresholds,
    )
    # Propagate validation flag_* and op_mode onto results for diagnosis
    for col in validated.columns:
        if col.startswith("flag_") or col == "op_mode":
            results[col] = validated[col].to_numpy()
    cal_df = calibrated_rf(results, kappa_result=None)
    return cal_df, thresholds


def test_diagnosis_on_normal_operation() -> None:
    cal_df, thresholds = _run_scenario("normal_operation")
    assert isinstance(thresholds, Thresholds)
    classified = classify_series(cal_df, rf_band=5e-5, reference_ok=True, thresholds=thresholds)
    steady = classified[classified["steady"].astype(bool)]

    n_poss = int((steady["diagnosis_class"] == DiagnosisClass.POSSIBLE_FOULING.value).sum())
    frac_poss = n_poss / max(len(steady), 1)
    print(f"normal_operation steady row possible_fouling fraction: {frac_poss:.4f}")

    has_inst = bool((steady["diagnosis_class"] == DiagnosisClass.INSTRUMENT_SUSPECT.value).any())
    trend = diagnose_trend(
        steady["rf_cal_m2kw"], steady["timestamp"], thresholds, has_instrument_suspect=has_inst
    )
    assert trend.cls is not DiagnosisClass.CONFIRMED_DETERIORATION_TREND
    assert frac_poss < 0.05


def test_diagnosis_on_sensor_drift_no_fouling() -> None:
    cal_df, thresholds = _run_scenario("sensor_drift_no_fouling")
    assert isinstance(thresholds, Thresholds)
    classified = classify_series(cal_df, rf_band=5e-5, reference_ok=True, thresholds=thresholds)
    steady = classified[classified["steady"].astype(bool)]

    has_inst = bool((steady["diagnosis_class"] == DiagnosisClass.INSTRUMENT_SUSPECT.value).any())
    trend = diagnose_trend(
        steady["rf_cal_m2kw"], steady["timestamp"], thresholds, has_instrument_suspect=has_inst
    )
    assert trend.cls is not DiagnosisClass.POSSIBLE_FOULING
    inst_rows = classified[
        classified["diagnosis_class"] == DiagnosisClass.INSTRUMENT_SUSPECT.value
    ]
    print(
        f"sensor_drift_no_fouling: trend={trend.cls.value}, "
        f"n_instrument_suspect={len(inst_rows)}"
    )
    assert len(inst_rows) >= 1
