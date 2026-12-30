"""Repository layer: typed CRUD wrappers over the ORM models.

Rules
-----
- No business logic here. Repositories convert between plain frozen record
  dataclasses and ORM objects.
- Every timestamp written must be timezone-aware; naive datetimes raise
  ``ValueError``. Aware timestamps are normalized to UTC and stored as naive
  UTC datetimes (SQLite); reads return UTC-aware datetimes.
- ``bulk_insert_steady`` writes in chunks of 5000 rows.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from refineguard.db.models import (
    AnalysisRun,
    DecisionResult,
    Exchanger,
    ForecastResult,
    SteadyResult,
)
from refineguard.db.models import ReferenceWindow as ReferenceWindowORM

_CHUNK_SIZE = 5000
_VALID_RUN_STATUSES = ("partial", "complete", "failed")


def _to_naive_utc(name: str, dt: datetime) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware, got {dt!r}")
    return dt.astimezone(UTC).replace(tzinfo=None)


def _to_aware_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class ExchangerRecord:
    """Public exchanger record type used by ``ExchangerRepo``."""

    exchanger_id: str
    tag: str
    service: str
    source: str
    created_at: datetime
    geometry_json: str


@dataclass(frozen=True)
class RunRecord:
    """Public analysis-run record type used by ``RunRepo``."""

    run_id: int
    exchanger_id: str
    created_at: datetime
    code_version: str
    thresholds_json: str
    assumptions_hash: str
    input_hash: str
    data_window_start: datetime
    data_window_end: datetime
    mode: str
    kappa: float | None
    status: str


@dataclass(frozen=True)
class WindowRecord:
    """Public reference-window record type used by ``ResultRepo``."""

    start: datetime
    end: datetime
    ratio: float
    mk_p_value: float
    accepted: bool
    reason: str


@dataclass(frozen=True)
class ForecastRecord:
    """Public forecast record type used by ``ForecastRepo``."""

    forecast_id: int
    run_id: int
    state: str
    physics_model: str
    reasons: tuple[str, ...]
    b_fit: float | None
    a_fit: float | None
    created_at: datetime


@dataclass(frozen=True)
class DecisionRecord:
    """Public decision record type used by ``DecisionRepo``."""

    decision_id: int
    run_id: int
    p_clean_better: float | None
    delta_j_p10: float | None
    delta_j_p50: float | None
    delta_j_p90: float | None
    b_star: float | None
    recommendation_state: str
    recommendation_text: str
    top_driver: str | None
    details_json: str | None = None


class ExchangerRepo:
    """CRUD access to the ``exchanger`` table."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert(self, record: ExchangerRecord) -> None:
        created_naive = _to_naive_utc("created_at", record.created_at)
        orm = self._session.get(Exchanger, record.exchanger_id)
        if orm is None:
            orm = Exchanger(exchanger_id=record.exchanger_id)
            self._session.add(orm)
        orm.tag = record.tag
        orm.service = record.service
        orm.source = record.source
        orm.created_at = created_naive
        orm.geometry_json = record.geometry_json
        self._session.flush()

    def get(self, exchanger_id: str) -> ExchangerRecord | None:
        orm = self._session.get(Exchanger, exchanger_id)
        if orm is None:
            return None
        return ExchangerRecord(
            exchanger_id=orm.exchanger_id,
            tag=orm.tag,
            service=orm.service,
            source=orm.source,
            created_at=_to_aware_utc(orm.created_at),
            geometry_json=orm.geometry_json,
        )

    def list_all(self) -> list[ExchangerRecord]:
        rows = list(
            self._session.execute(select(Exchanger).order_by(Exchanger.exchanger_id)).scalars()
        )
        return [
            ExchangerRecord(
                exchanger_id=orm.exchanger_id,
                tag=orm.tag,
                service=orm.service,
                source=orm.source,
                created_at=_to_aware_utc(orm.created_at),
                geometry_json=orm.geometry_json,
            )
            for orm in rows
        ]


def _run_record(orm: AnalysisRun) -> RunRecord:
    return RunRecord(
        run_id=int(orm.run_id),
        exchanger_id=orm.exchanger_id,
        created_at=_to_aware_utc(orm.created_at),
        code_version=orm.code_version,
        thresholds_json=orm.thresholds_json,
        assumptions_hash=orm.assumptions_hash,
        input_hash=orm.input_hash,
        data_window_start=_to_aware_utc(orm.data_window_start),
        data_window_end=_to_aware_utc(orm.data_window_end),
        mode=orm.mode,
        kappa=float(orm.kappa) if orm.kappa is not None else None,
        status=orm.status,
    )


class RunRepo:
    """CRUD access to the ``analysis_run`` table."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_run(
        self,
        *,
        exchanger_id: str,
        code_version: str,
        thresholds_json: str,
        assumptions_hash: str,
        input_hash: str,
        data_window_start: datetime,
        data_window_end: datetime,
        mode: str,
        kappa: float | None,
        status: str = "partial",
        created_at: datetime | None = None,
    ) -> int:
        if status not in _VALID_RUN_STATUSES:
            raise ValueError(f"status must be one of {_VALID_RUN_STATUSES}, got {status!r}")
        now = created_at if created_at is not None else datetime.now(UTC)
        orm = AnalysisRun(
            exchanger_id=exchanger_id,
            created_at=_to_naive_utc("created_at", now),
            code_version=code_version,
            thresholds_json=thresholds_json,
            assumptions_hash=assumptions_hash,
            input_hash=input_hash,
            data_window_start=_to_naive_utc("data_window_start", data_window_start),
            data_window_end=_to_naive_utc("data_window_end", data_window_end),
            mode=mode,
            kappa=kappa,
            status=status,
        )
        self._session.add(orm)
        self._session.flush()
        return int(orm.run_id)

    def update_run(
        self, run_id: int, *, mode: str | None = None, kappa: float | None = None
    ) -> None:
        """Update transient placeholder fields (``mode``/``kappa``) within a run."""
        orm = self._session.get(AnalysisRun, run_id)
        if orm is None:
            raise ValueError(f"run {run_id!r} not found")
        if mode is not None:
            orm.mode = mode
        if kappa is not None:
            orm.kappa = kappa

    def mark_status(self, run_id: int, status: str) -> None:
        if status not in _VALID_RUN_STATUSES:
            raise ValueError(f"status must be one of {_VALID_RUN_STATUSES}, got {status!r}")
        orm = self._session.get(AnalysisRun, run_id)
        if orm is None:
            raise ValueError(f"run {run_id!r} not found")
        orm.status = status

    def get_run(self, run_id: int) -> RunRecord | None:
        orm = self._session.get(AnalysisRun, run_id)
        return _run_record(orm) if orm is not None else None

    def latest_run(self, exchanger_id: str) -> RunRecord | None:
        orm = (
            self._session.execute(
                select(AnalysisRun)
                .where(AnalysisRun.exchanger_id == exchanger_id)
                .order_by(AnalysisRun.created_at.desc(), AnalysisRun.run_id.desc())
                .limit(1)
            )
            .scalar_one_or_none()
        )
        return _run_record(orm) if orm is not None else None

    def latest_complete_run(self, exchanger_id: str) -> RunRecord | None:
        orm = (
            self._session.execute(
                select(AnalysisRun)
                .where(AnalysisRun.exchanger_id == exchanger_id)
                .where(AnalysisRun.status == "complete")
                .order_by(AnalysisRun.created_at.desc(), AnalysisRun.run_id.desc())
                .limit(1)
            )
            .scalar_one_or_none()
        )
        return _run_record(orm) if orm is not None else None


def _opt_float(df: pd.DataFrame, i: int, column: str) -> float | None:
    if column not in df.columns:
        return None
    value = df[column].iloc[i]
    if value is None or pd.isna(value):
        return None
    return float(value)


class ResultRepo:
    """CRUD access to the ``steady_result`` and ``reference_window`` tables."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def bulk_insert_steady(self, run_id: int, df: pd.DataFrame) -> None:
        required = ("timestamp", "steady", "row_critical", "flags", "diagnosis_class")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"bulk_insert_steady: missing required columns {missing}")

        n = int(len(df))
        naive_utc: list[datetime] = []
        for value in df["timestamp"].tolist():
            ts = pd.Timestamp(value)
            if pd.isna(ts) or ts.tzinfo is None:
                raise ValueError(f"steady timestamp must be timezone-aware, got {value!r}")
            naive_utc.append(ts.to_pydatetime().astimezone(UTC).replace(tzinfo=None))

        for chunk_start in range(0, n, _CHUNK_SIZE):
            chunk_end = min(chunk_start + _CHUNK_SIZE, n)
            rows: list[SteadyResult] = []
            for i in range(chunk_start, chunk_end):
                rows.append(
                    SteadyResult(
                        run_id=run_id,
                        timestamp=naive_utc[i],
                        steady=bool(df["steady"].iloc[i]),
                        row_critical=bool(df["row_critical"].iloc[i]),
                        flags=str(df["flags"].iloc[i]),
                        u_act_w_m2k=_opt_float(df, i, "u_act_w_m2k"),
                        u_clean_cal_w_m2k=_opt_float(df, i, "u_clean_cal_w_m2k"),
                        rf_cal_m2kw=_opt_float(df, i, "rf_cal_m2kw"),
                        rf_p5=_opt_float(df, i, "rf_p5"),
                        rf_p95=_opt_float(df, i, "rf_p95"),
                        balance_error_pct=_opt_float(df, i, "balance_error_pct"),
                        diagnosis_class=str(df["diagnosis_class"].iloc[i]),
                    )
                )
            self._session.add_all(rows)
            self._session.flush()

    def read_steady(self, run_id: int) -> pd.DataFrame:
        rows = list(
            self._session.execute(
                select(SteadyResult)
                .where(SteadyResult.run_id == run_id)
                .order_by(SteadyResult.timestamp, SteadyResult.result_id)
            ).scalars()
        )
        return pd.DataFrame(
            {
                "result_id": [int(r.result_id) for r in rows],
                "run_id": [int(r.run_id) for r in rows],
                "timestamp": pd.DatetimeIndex([_to_aware_utc(r.timestamp) for r in rows]),
                "steady": [bool(r.steady) for r in rows],
                "row_critical": [bool(r.row_critical) for r in rows],
                "flags": [r.flags for r in rows],
                "u_act_w_m2k": [r.u_act_w_m2k for r in rows],
                "u_clean_cal_w_m2k": [r.u_clean_cal_w_m2k for r in rows],
                "rf_cal_m2kw": [r.rf_cal_m2kw for r in rows],
                "rf_p5": [r.rf_p5 for r in rows],
                "rf_p95": [r.rf_p95 for r in rows],
                "balance_error_pct": [r.balance_error_pct for r in rows],
                "diagnosis_class": [r.diagnosis_class for r in rows],
            }
        )

    def insert_reference_windows(self, run_id: int, records: Sequence[WindowRecord]) -> None:
        for rec in records:
            self._session.add(
                ReferenceWindowORM(
                    run_id=run_id,
                    start=_to_naive_utc("start", rec.start),
                    end=_to_naive_utc("end", rec.end),
                    ratio=rec.ratio,
                    mk_p_value=rec.mk_p_value,
                    accepted=rec.accepted,
                    reason=rec.reason,
                )
            )
        self._session.flush()

    def read_reference_windows(self, run_id: int) -> list[WindowRecord]:
        rows = list(
            self._session.execute(
                select(ReferenceWindowORM)
                .where(ReferenceWindowORM.run_id == run_id)
                .order_by(ReferenceWindowORM.window_id)
            ).scalars()
        )
        return [
            WindowRecord(
                start=_to_aware_utc(r.start),
                end=_to_aware_utc(r.end),
                ratio=float(r.ratio),
                mk_p_value=float(r.mk_p_value),
                accepted=bool(r.accepted),
                reason=r.reason,
            )
            for r in rows
        ]

    def count_steady(self, run_id: int) -> int:
        return int(
            self._session.execute(
                select(func.count()).select_from(SteadyResult).where(SteadyResult.run_id == run_id)
            ).scalar_one()
        )


class ForecastRepo:
    """CRUD access to the ``forecast_result`` table."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def insert(
        self,
        *,
        run_id: int,
        state: str,
        physics_model: str,
        reasons: tuple[str, ...],
        b_fit: float | None,
        a_fit: float | None,
        created_at: datetime,
    ) -> int:
        orm = ForecastResult(
            run_id=run_id,
            state=state,
            physics_model=physics_model,
            reasons=json.dumps(list(reasons)),
            b_fit=b_fit,
            a_fit=a_fit,
            created_at=_to_naive_utc("created_at", created_at),
        )
        self._session.add(orm)
        self._session.flush()
        return int(orm.forecast_id)

    def latest_for_run(self, run_id: int) -> ForecastRecord | None:
        orm = (
            self._session.execute(
                select(ForecastResult)
                .where(ForecastResult.run_id == run_id)
                .order_by(ForecastResult.created_at.desc(), ForecastResult.forecast_id.desc())
                .limit(1)
            )
            .scalar_one_or_none()
        )
        if orm is None:
            return None
        return ForecastRecord(
            forecast_id=int(orm.forecast_id),
            run_id=int(orm.run_id),
            state=orm.state,
            physics_model=orm.physics_model,
            reasons=tuple(json.loads(orm.reasons)),
            b_fit=float(orm.b_fit) if orm.b_fit is not None else None,
            a_fit=float(orm.a_fit) if orm.a_fit is not None else None,
            created_at=_to_aware_utc(orm.created_at),
        )


class DecisionRepo:
    """CRUD access to the ``decision_result`` table."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def insert(
        self,
        *,
        run_id: int,
        p_clean_better: float | None,
        delta_j_p10: float | None,
        delta_j_p50: float | None,
        delta_j_p90: float | None,
        b_star: float | None,
        recommendation_state: str,
        recommendation_text: str,
        top_driver: str | None,
        details_json: str | None = None,
    ) -> int:
        orm = DecisionResult(
            run_id=run_id,
            p_clean_better=p_clean_better,
            delta_j_p10=delta_j_p10,
            delta_j_p50=delta_j_p50,
            delta_j_p90=delta_j_p90,
            b_star=b_star,
            recommendation_state=recommendation_state,
            recommendation_text=recommendation_text,
            top_driver=top_driver,
            details_json=details_json,
        )
        self._session.add(orm)
        self._session.flush()
        return int(orm.decision_id)

    def latest_for_run(self, run_id: int) -> DecisionRecord | None:
        orm = (
            self._session.execute(
                select(DecisionResult)
                .where(DecisionResult.run_id == run_id)
                .order_by(DecisionResult.decision_id.desc())
                .limit(1)
            )
            .scalar_one_or_none()
        )
        if orm is None:
            return None
        return DecisionRecord(
            decision_id=int(orm.decision_id),
            run_id=int(orm.run_id),
            p_clean_better=float(orm.p_clean_better) if orm.p_clean_better is not None else None,
            delta_j_p10=float(orm.delta_j_p10) if orm.delta_j_p10 is not None else None,
            delta_j_p50=float(orm.delta_j_p50) if orm.delta_j_p50 is not None else None,
            delta_j_p90=float(orm.delta_j_p90) if orm.delta_j_p90 is not None else None,
            b_star=float(orm.b_star) if orm.b_star is not None else None,
            recommendation_state=orm.recommendation_state,
            recommendation_text=orm.recommendation_text,
            top_driver=orm.top_driver,
            details_json=orm.details_json,
        )
