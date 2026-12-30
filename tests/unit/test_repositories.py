"""Unit tests for repository CRUD, chunked inserts, and UTC timestamp checks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from refineguard.db.repositories import (
    DecisionRepo,
    ExchangerRecord,
    ExchangerRepo,
    ForecastRepo,
    ResultRepo,
    RunRepo,
)
from refineguard.db.session import init_db, make_engine, make_session_factory


def _setup_session():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    factory = make_session_factory(engine)
    return factory()


def _seed_exchanger_and_run(
    session, *, created_at: datetime | None = None, status: str = "partial"
) -> int:
    ex_repo = ExchangerRepo(session)
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    if ex_repo.get("E-101A") is None:
        ex_repo.upsert(
            ExchangerRecord(
                exchanger_id="E-101A",
                tag="E-101A",
                service="crude preheat",
                source="test",
                created_at=t0,
                geometry_json="{}",
            )
        )
    return RunRepo(session).create_run(
        exchanger_id="E-101A",
        code_version="0.1.0",
        thresholds_json="{}",
        assumptions_hash="abc",
        input_hash="def",
        data_window_start=t0,
        data_window_end=t0 + timedelta(hours=1),
        mode="relative",
        kappa=None,
        status=status,
        created_at=created_at or t0,
    )


def test_bulk_insert_steady_chunks_12000_rows() -> None:
    with _setup_session() as session:
        run_id = _seed_exchanger_and_run(session, status="complete")
        n = 12_000
        ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="h", tz="UTC")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "steady": [True] * n,
                "row_critical": [False] * n,
                "flags": [""] * n,
                "u_act_w_m2k": [float(300.0 + i * 0.001) for i in range(n)],
                "u_clean_cal_w_m2k": [400.0] * n,
                "rf_cal_m2kw": [float(i * 1e-7) for i in range(n)],
                "rf_p5": [0.0] * n,
                "rf_p95": [1e-4] * n,
                "diagnosis_class": ["normal_variation"] * n,
            }
        )
        repo = ResultRepo(session)
        repo.bulk_insert_steady(run_id, df)
        session.commit()

        assert repo.count_steady(run_id) == n
        out = repo.read_steady(run_id)
        assert len(out) == n
        # Spot-check chunk boundaries (5000, 10000) did not drop rows
        for idx in (0, 4999, 5000, 9999, 10000, n - 1):
            assert out["rf_cal_m2kw"].iloc[idx] == pytest.approx(idx * 1e-7, abs=1e-12)


def test_naive_timestamp_rejected_by_repositories() -> None:
    with _setup_session() as session:
        run_id = _seed_exchanger_and_run(session, status="partial")
        naive_df = pd.DataFrame(
            {
                "timestamp": [datetime(2026, 1, 1, 0, 0, 0)],
                "steady": [True],
                "row_critical": [False],
                "flags": [""],
                "diagnosis_class": ["normal_variation"],
            }
        )
        with pytest.raises(ValueError, match="timezone-aware"):
            ResultRepo(session).bulk_insert_steady(run_id, naive_df)

        with pytest.raises(ValueError, match="timezone-aware"):
            ExchangerRepo(session).upsert(
                ExchangerRecord(
                    exchanger_id="E-NAIVE",
                    tag="E-NAIVE",
                    service="s",
                    source="t",
                    created_at=datetime(2026, 1, 1),
                    geometry_json="{}",
                )
            )


def test_latest_run_returns_most_recent_across_statuses() -> None:
    with _setup_session() as session:
        t1 = datetime(2026, 1, 1, 1, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 1, 1, 2, 0, 0, tzinfo=UTC)
        t3 = datetime(2026, 1, 1, 3, 0, 0, tzinfo=UTC)
        r_complete = _seed_exchanger_and_run(session, created_at=t1, status="complete")
        r_partial = _seed_exchanger_and_run(session, created_at=t3, status="partial")
        _seed_exchanger_and_run(session, created_at=t2, status="failed")
        session.commit()

        run_repo = RunRepo(session)
        latest = run_repo.latest_run("E-101A")
        assert latest is not None
        assert latest.run_id == r_partial
        assert latest.status == "partial"

        latest_ok = run_repo.latest_complete_run("E-101A")
        assert latest_ok is not None
        assert latest_ok.run_id == r_complete


def test_forecast_and_decision_repos_round_trip() -> None:
    with _setup_session() as session:
        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        run_id = _seed_exchanger_and_run(session, status="complete")
        f_repo = ForecastRepo(session)
        f_repo.insert(
            run_id=run_id,
            state="benchmark_only",
            physics_model="kern_seaton",
            reasons=("no significant growth trend",),
            b_fit=1e-4,
            a_fit=1e-8,
            created_at=t0,
        )
        d_repo = DecisionRepo(session)
        d_repo.insert(
            run_id=run_id,
            p_clean_better=0.1,
            delta_j_p10=100.0,
            delta_j_p50=200.0,
            delta_j_p90=300.0,
            b_star=1e-3,
            recommendation_state="cleaning_not_supported",
            recommendation_text="Cleaning not supported under current assumptions.",
            top_driver="downtime_h",
        )
        session.commit()

        f_rec = f_repo.latest_for_run(run_id)
        d_rec = d_repo.latest_for_run(run_id)
        assert f_rec is not None and f_rec.state == "benchmark_only"
        assert d_rec is not None and d_rec.top_driver == "downtime_h"
