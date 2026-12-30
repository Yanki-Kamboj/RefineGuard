"""Integration tests for FastAPI upload, analysis trigger, dashboard, and pagination."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from refineguard.api.deps import get_session
from refineguard.api.main import create_app
from refineguard.data.geometry_io import load_exchanger
from refineguard.db.repositories import ExchangerRecord, ExchangerRepo
from refineguard.db.session import init_db, make_session_factory
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A_YAML = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_NORMAL = PROJECT_ROOT / "configs" / "scenarios" / "normal_operation.yaml"


def _make_client_with_tmp_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("REFINEGUARD_DATA_DIR", str(tmp_path))

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    init_db(engine)
    factory = make_session_factory(engine)

    geom = load_exchanger(E101A_YAML)
    with factory() as session:
        ExchangerRepo(session).upsert(
            ExchangerRecord(
                exchanger_id="E-101A",
                tag="E-101A",
                service="crude preheat",
                source=str(E101A_YAML),
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
                geometry_json=json.dumps(asdict(geom)),
            )
        )
        session.commit()

    app = create_app()

    def _override_session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app.dependency_overrides[get_session] = _override_session
    return TestClient(app)


def _normal_observed_csv_bytes(n_rows: int = 168) -> bytes:
    geom = load_exchanger(E101A_YAML)
    scenario = load_scenario(SCENARIO_NORMAL)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
    observed = apply_sensors(truth, inputs, default_sensor_specs(), seed=scenario.seed).iloc[
        :n_rows
    ]
    out = observed.copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out.to_csv(index=False).encode("utf-8")


def _assert_every_numeric_field_has_display_meta(obj: object, path: str = "") -> None:
    if isinstance(obj, dict):
        if "value" in obj and isinstance(obj["value"], (int, float)) and not isinstance(
            obj["value"], bool
        ):
            assert isinstance(obj.get("unit"), str) and obj["unit"], f"Missing unit at {path}"
            assert obj.get("classification") in {
                "measured",
                "calculated",
                "estimated",
                "predicted",
                "diagnosed",
            }, f"Invalid classification at {path}"
            return
        if "values" in obj and any(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj["values"]
        ):
            assert isinstance(obj.get("unit"), str) and obj["unit"], f"Missing unit at {path}"
            assert obj.get("classification") in {
                "measured",
                "calculated",
                "estimated",
                "predicted",
                "diagnosed",
            }, f"Invalid classification at {path}"
            return
        for key, val in obj.items():
            if key in {"run_id", "steady"}:
                continue
            _assert_every_numeric_field_has_display_meta(val, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, elem in enumerate(obj):
            if isinstance(elem, (int, float)) and not isinstance(elem, bool):
                raise AssertionError(f"Unwrapped numeric value at {path}[{idx}]: {elem!r}")
            _assert_every_numeric_field_has_display_meta(elem, f"{path}[{idx}]")


def test_upload_deduplication_and_bad_column_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client_with_tmp_storage(tmp_path, monkeypatch)
    csv_bytes = _normal_observed_csv_bytes(n_rows=48)

    resp1 = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("observed.csv", csv_bytes, "text/csv")},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert len(data1["sha256"]) == 64
    assert data1["rows"] == 48

    # Uploading identical bytes twice returns the same hash and keeps 1 saved file
    resp2 = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("observed_copy.csv", csv_bytes, "text/csv")},
    )
    assert resp2.status_code == 200
    assert resp2.json()["sha256"] == data1["sha256"]
    saved_files = list((tmp_path / "E-101A").glob("*.csv"))
    assert len(saved_files) == 1

    # Bad column CSV returns 422 with loader details
    bad_resp = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("bad.csv", b"timestamp,wrong_col\n2026-01-01T00:00:00Z,1.0\n", "text/csv")},
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "validation_failure"


def test_dashboard_before_analysis_and_error_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client_with_tmp_storage(tmp_path, monkeypatch)

    # Dashboard before any analysis -> 409 no_complete_run
    dash_empty = client.get("/api/v1/exchangers/E-101A/dashboard")
    assert dash_empty.status_code == 409
    assert dash_empty.json()["error"]["code"] == "no_complete_run"

    # Unknown sha256 -> 404
    missing_sha = "0" * 64
    ana_missing = client.post(
        "/api/v1/exchangers/E-101A/analysis",
        json={"sha256": missing_sha},
    )
    assert ana_missing.status_code == 404
    assert ana_missing.json()["error"]["code"] == "not_found"

    # Naive cleaning time -> 422
    csv_bytes = _normal_observed_csv_bytes(n_rows=48)
    up = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("obs.csv", csv_bytes, "text/csv")},
    ).json()
    naive_resp = client.post(
        "/api/v1/exchangers/E-101A/analysis",
        json={"sha256": up["sha256"], "cleaning_times": ["2026-01-01T12:00:00"]},
    )
    assert naive_resp.status_code == 422

    # steady-results limit > 2000 -> 422
    lim_resp = client.get("/api/v1/exchangers/E-101A/steady-results?offset=0&limit=5000")
    assert lim_resp.status_code == 422


def test_full_upload_analysis_dashboard_and_nan_null_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client_with_tmp_storage(tmp_path, monkeypatch)
    csv_bytes = _normal_observed_csv_bytes(n_rows=200)

    up_resp = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("obs.csv", csv_bytes, "text/csv")},
    )
    assert up_resp.status_code == 200
    sha256 = up_resp.json()["sha256"]

    ana_resp = client.post(
        "/api/v1/exchangers/E-101A/analysis",
        json={"sha256": sha256, "horizon_days": 30, "mc_samples": 500, "seed": 0},
    )
    assert ana_resp.status_code == 202
    assert ana_resp.json()["status"] == "complete"

    dash_resp = client.get("/api/v1/exchangers/E-101A/dashboard")
    assert dash_resp.status_code == 200
    assert "NaN" not in dash_resp.text
    dash_json = dash_resp.json()
    assert dash_json["mode"] in {"absolute", "relative"}
    assert dash_json["rf_series"]["rf_cal_m2kw"]["mode"] == dash_json["mode"]
    _assert_every_numeric_field_has_display_meta(dash_json)

    page_resp = client.get("/api/v1/exchangers/E-101A/steady-results?offset=0&limit=50")
    assert page_resp.status_code == 200
    assert "NaN" not in page_resp.text
    page_json = page_resp.json()
    assert page_json["total"] == 200
    assert len(page_json["items"]) == 50


def test_nan_helper_and_display_contract_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import math

    from refineguard.api.routers.results import _clean_float

    assert _clean_float(math.nan) is None
    assert _clean_float(math.inf) is None
    assert _clean_float(3.5) == 3.5

    client = _make_client_with_tmp_storage(tmp_path, monkeypatch)
    csv_bytes = _normal_observed_csv_bytes(n_rows=24)
    up = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("obs.csv", csv_bytes, "text/csv")},
    ).json()

    # Cleaning time outside uploaded window -> 422
    out_of_win = client.post(
        "/api/v1/exchangers/E-101A/analysis",
        json={"sha256": up["sha256"], "cleaning_times": ["2027-01-01T00:00:00Z"]},
    )
    assert out_of_win.status_code == 422

    # Force a display-contract violation from service payload -> 500 display_contract_violation
    monkeypatch.setattr(
        "refineguard.api.routers.results.get_dashboard_payload",
        lambda _s, _e: {
            "status": "complete",
            "run_id": 1,
            "mode": "relative",
            "kappa": {"value": 1.0},  # missing unit and classification
            "data_window": {"start": "2026-01-01", "end": "2026-01-02"},
        },
    )
    bad_dash = client.get("/api/v1/exchangers/E-101A/dashboard")
    assert bad_dash.status_code == 500
    assert bad_dash.json()["error"]["code"] == "display_contract_violation"


def test_reference_windows_and_forecast_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client_with_tmp_storage(tmp_path, monkeypatch)

    # 409 before analysis completes
    assert client.get("/api/v1/exchangers/E-101A/reference-windows").status_code == 409
    assert client.get("/api/v1/exchangers/E-101A/forecast").status_code == 409

    csv_bytes = _normal_observed_csv_bytes(n_rows=120)
    up = client.post(
        "/api/v1/exchangers/E-101A/measurements",
        files={"file": ("obs.csv", csv_bytes, "text/csv")},
    ).json()
    ana = client.post(
        "/api/v1/exchangers/E-101A/analysis",
        json={"sha256": up["sha256"], "horizon_days": 30, "mc_samples": 500, "seed": 0},
    )
    assert ana.status_code == 202

    ref_resp = client.get("/api/v1/exchangers/E-101A/reference-windows")
    assert ref_resp.status_code == 200
    assert ref_resp.json()["min_windows"] == 5

    fc_resp = client.get("/api/v1/exchangers/E-101A/forecast")
    assert fc_resp.status_code == 200
    fc_json = fc_resp.json()
    assert fc_json["state"] in {"supported", "benchmark_only", "suppressed"}
    assert fc_json["b_fit"]["classification"] == "estimated"

    dec_resp = client.get("/api/v1/exchangers/E-101A/decision")
    assert dec_resp.status_code == 200
    assert "NaN" not in dec_resp.text
    dec_json = dec_resp.json()
    assert dec_json["recommendation_state"] in {
        "suppressed",
        "candidate_for_review",
        "cleaning_not_supported",
        "inconclusive",
    }
    assert dec_json["b_star"]["unit"] == "1/h"
    assert dec_json["b_fitted"]["classification"] == "estimated"
