"""Integration tests for transactional analysis_service and dashboard payloads."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.db.repositories import RunRepo
from refineguard.db.session import init_db, make_engine, make_session_factory
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS
from refineguard.services.analysis_service import (
    compute_input_hash,
    get_dashboard_payload,
    run_analysis,
)
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_NORMAL = PROJECT_ROOT / "configs" / "scenarios" / "normal_operation.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def _make_normal_observed() -> tuple[pd.DataFrame, object]:
    geom = load_exchanger(E101A)
    scenario = load_scenario(SCENARIO_NORMAL)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
    observed = apply_sensors(truth, inputs, default_sensor_specs(), seed=scenario.seed)
    # Trim to 12 days (288 hourly rows) to keep integration test fast while steady + valid
    return observed.iloc[:288].reset_index(drop=True), geom


def _assert_numeric_entries_have_unit_and_classification(obj: object, path: str = "") -> None:
    if isinstance(obj, dict):
        if "value" in obj and isinstance(obj["value"], (int, float)) and not isinstance(
            obj["value"], bool
        ):
            assert "unit" in obj, f"Missing 'unit' at {path}"
            assert "classification" in obj, f"Missing 'classification' at {path}"
        elif "values" in obj and any(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj["values"]
        ):
            assert "unit" in obj, f"Missing 'unit' at {path}"
            assert "classification" in obj, f"Missing 'classification' at {path}"
        for k, v in obj.items():
            if k in {"run_id", "steady"}:
                continue
            _assert_numeric_entries_have_unit_and_classification(v, f"{path}.{k}")


def test_input_hash_deterministic_and_sensitive_to_thresholds() -> None:
    observed, _ = _make_normal_observed()
    t1 = Thresholds()
    t2 = Thresholds(f_warn=0.85)
    h1a = compute_input_hash(observed, t1)
    h1b = compute_input_hash(observed, t1)
    h2 = compute_input_hash(observed, t2)
    assert h1a == h1b
    assert h1a != h2


def test_run_analysis_and_dashboard_payload_on_normal_operation() -> None:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    factory = make_session_factory(engine)
    observed, geom = _make_normal_observed()
    thresholds = Thresholds()

    with factory() as session:
        assert get_dashboard_payload(session, "E-101A") == {"status": "no_complete_run"}

        run_id = run_analysis(
            session=session,
            exchanger_id="E-101A",
            observed_df=observed,
            geom=geom,  # type: ignore[arg-type]
            thresholds=thresholds,
            cp_coeffs=DEFAULT_CP_COEFFICIENTS,
            viscosity_points=_VISC_POINTS,
            cleaning_times=(),
            horizon_days=30,
        )
        assert isinstance(run_id, int) and run_id > 0

        run_rec = RunRepo(session).get_run(run_id)
        assert run_rec is not None
        print(f"normal_operation run_id={run_id} status={run_rec.status} mode={run_rec.mode}")
        assert run_rec.status == "complete"

        payload = get_dashboard_payload(session, "E-101A")
        for key in (
            "run_id",
            "mode",
            "kappa",
            "rf_series",
            "forecast",
            "decision",
            "data_window",
            "flags_summary",
        ):
            assert key in payload, f"Missing key {key!r} in dashboard payload"
        _assert_numeric_entries_have_unit_and_classification(payload)


def test_failed_run_logs_error_and_does_not_replace_complete_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    factory = make_session_factory(engine)
    observed, geom = _make_normal_observed()
    thresholds = Thresholds()

    with factory() as session:
        good_run_id = run_analysis(
            session=session,
            exchanger_id="E-101A",
            observed_df=observed,
            geom=geom,  # type: ignore[arg-type]
            thresholds=thresholds,
            cp_coeffs=DEFAULT_CP_COEFFICIENTS,
            viscosity_points=_VISC_POINTS,
            cleaning_times=(),
            horizon_days=30,
        )

        # Drop a required temperature column to trigger a failure mid-pipeline
        bad_df = observed.drop(columns=["t_hot_in_c"])
        with caplog.at_level(logging.ERROR):
            with pytest.raises(KeyError):
                run_analysis(
                    session=session,
                    exchanger_id="E-101A",
                    observed_df=bad_df,
                    geom=geom,  # type: ignore[arg-type]
                    thresholds=thresholds,
                    cp_coeffs=DEFAULT_CP_COEFFICIENTS,
                    viscosity_points=_VISC_POINTS,
                    cleaning_times=(),
                    horizon_days=30,
                )
        assert any("error_type=" in rec.message for rec in caplog.records)

        latest = RunRepo(session).latest_run("E-101A")
        assert latest is not None and latest.status == "failed"

        payload = get_dashboard_payload(session, "E-101A")
        assert payload["run_id"] == good_run_id
