"""Integration tests for FastAPI skeleton, schemas, error envelope, and exchangers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from refineguard.api.deps import get_session
from refineguard.api.main import create_app
from refineguard.api.schemas import ValueWithMeta
from refineguard.db.repositories import ExchangerRecord, ExchangerRepo
from refineguard.db.session import init_db, make_session_factory


def _make_test_client_and_factory():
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

    app = create_app()

    def _override_session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app.dependency_overrides[get_session] = _override_session
    return app, factory


def test_health_endpoint() -> None:
    app, _ = _make_test_client_and_factory()
    client = TestClient(app)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": "0.1.0"}


def test_unknown_exchanger_returns_404_envelope_without_traceback() -> None:
    app, _ = _make_test_client_and_factory()
    client = TestClient(app)
    resp = client.get("/api/v1/exchangers/UNKNOWN")
    assert resp.status_code == 404
    body = resp.json()
    assert body["error"]["code"] == "not_found"
    assert "Traceback" not in resp.text


def test_exchanger_inserted_via_repo_appears_in_list_and_detail() -> None:
    app, factory = _make_test_client_and_factory()
    with factory() as session:
        ExchangerRepo(session).upsert(
            ExchangerRecord(
                exchanger_id="E-101A",
                tag="E-101A",
                service="crude preheat",
                source="configs/exchangers/E-101A.yaml",
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
                geometry_json=json.dumps({"n_tubes_per_pass": 120, "n_passes": 2}),
            )
        )
        session.commit()

    client = TestClient(app)
    list_resp = client.get("/api/v1/exchangers")
    assert list_resp.status_code == 200
    items = list_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["exchanger_id"] == "E-101A"
    assert items[0]["n_tubes_per_pass"] == 120
    assert items[0]["n_passes"] == 2

    detail_resp = client.get("/api/v1/exchangers/E-101A")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["tag"] == "E-101A"


def test_unhandled_exception_returns_500_internal_error_without_traceback() -> None:
    app, _ = _make_test_client_and_factory()

    @app.get("/api/v1/_test_boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("boom secret internal detail")

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/api/v1/_test_boom")
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "internal_error"
    assert "Traceback" not in resp.text
    assert "boom secret internal detail" not in resp.text


def test_openapi_schema_served_and_contains_health() -> None:
    app, _ = _make_test_client_and_factory()
    client = TestClient(app)
    resp = client.get("/api/v1/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert "/api/v1/health" in schema["paths"]


def test_value_with_meta_rejects_invalid_classification() -> None:
    ok = ValueWithMeta(value=1.0, unit="W/(m2*K)", classification="calculated")
    assert ok.classification == "calculated"

    with pytest.raises(ValidationError):
        ValueWithMeta(
            value=1.0,
            unit="W/(m2*K)",
            classification="guessed",  # type: ignore[arg-type]
        )
