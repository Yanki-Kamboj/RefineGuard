"""Unit tests for SQLAlchemy models and session management (SQLite MVP)."""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from refineguard.db.models import (
    AnalysisRun,
    Base,
    Exchanger,
    SteadyResult,
)
from refineguard.db.session import init_db, make_engine, make_session_factory

# The ORM stores naive UTC datetimes; rejecting naive inputs is a service-layer
# responsibility (not the ORM's), so the model tests use naive UTC values.
_TS = datetime(2026, 1, 2, 3, 4, 5)

_EXPECTED_TABLES = {
    "exchanger",
    "analysis_run",
    "steady_result",
    "reference_window",
    "forecast_result",
    "decision_result",
}


def _make_initialized_engine():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    return engine


def test_init_db_creates_all_six_tables() -> None:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    names = set(inspect(engine).get_table_names())
    assert names == _EXPECTED_TABLES


def test_foreign_key_enforcement_rejects_nonexistent_run() -> None:
    engine = _make_initialized_engine()
    factory = make_session_factory(engine)
    with factory() as session:
        session.add(
            SteadyResult(
                run_id=999999,
                timestamp=_TS,
                steady=True,
                row_critical=False,
                flags="",
                u_act_w_m2k=None,
                u_clean_cal_w_m2k=None,
                rf_cal_m2kw=None,
                rf_p5=None,
                rf_p95=None,
                diagnosis_class="normal_variation",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_exchanger_and_run_round_trip() -> None:
    engine = _make_initialized_engine()
    factory: sessionmaker = make_session_factory(engine)
    with factory() as session:
        session.add(
            Exchanger(
                exchanger_id="E-101A",
                tag="E-101A",
                service="crude-crude preheat",
                source="configs/exchangers/E-101A.yaml",
                created_at=_TS,
                geometry_json='{"n_tubes_per_pass": 100}',
            )
        )
        # Without a relationship(), the unit of work does not order inserts
        # across mappers, so persist the parent row first.
        session.flush()
        run = AnalysisRun(
            exchanger_id="E-101A",
            created_at=_TS,
            code_version="0.1.0",
            thresholds_json='{"balance_tolerance_pct": 5.0}',
            assumptions_hash="a" * 12,
            input_hash="b" * 12,
            data_window_start=_TS,
            data_window_end=_TS,
            mode="relative",
            kappa=None,
            status="complete",
        )
        session.add(run)
        session.commit()
        run_id = run.run_id
        assert run_id is not None and run_id > 0

    with factory() as session:
        ex = session.get(Exchanger, "E-101A")
        assert ex is not None
        assert ex.tag == "E-101A"
        assert ex.service == "crude-crude preheat"
        assert ex.source == "configs/exchangers/E-101A.yaml"
        assert ex.created_at == _TS
        assert ex.geometry_json == '{"n_tubes_per_pass": 100}'

        run2 = session.get(AnalysisRun, run_id)
        assert run2 is not None
        assert run2.exchanger_id == "E-101A"
        assert run2.created_at == _TS
        assert run2.code_version == "0.1.0"
        assert run2.thresholds_json == '{"balance_tolerance_pct": 5.0}'
        assert run2.assumptions_hash == "a" * 12
        assert run2.input_hash == "b" * 12
        assert run2.data_window_start == _TS
        assert run2.data_window_end == _TS
        assert run2.mode == "relative"
        assert run2.kappa is None
        assert run2.status == "complete"


def test_no_table_name_contains_truth() -> None:
    engine = _make_initialized_engine()
    for name in inspect(engine).get_table_names():
        assert "truth" not in name.lower(), f"table name {name!r} contains 'truth'"
    for name in Base.metadata.tables:
        assert "truth" not in name.lower(), f"table name {name!r} contains 'truth'"


def test_index_exists_on_steady_result_run_id_timestamp() -> None:
    engine = _make_initialized_engine()
    indexes = inspect(engine).get_indexes("steady_result")
    assert any(
        list(idx["column_names"]) == ["run_id", "timestamp"] for idx in indexes
    ), f"no (run_id, timestamp) index found; got {indexes}"


def test_init_db_is_idempotent() -> None:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    init_db(engine)  # must not raise
    assert set(inspect(engine).get_table_names()) == _EXPECTED_TABLES


def test_session_factory_uses_expire_on_commit_false() -> None:
    engine = _make_initialized_engine()
    factory = make_session_factory(engine)
    assert factory.kw.get("expire_on_commit") is False
