"""SQLAlchemy 2.0 declarative models for the RefineGuard SQLite persistence layer.

Conventions
----------
- SQLite is the only supported backend for the MVP.
- The ORM layer stays thin: no business logic here.
- Timestamps are stored as naive UTC datetimes. Rejecting timezone-naive
  inputs and converting to UTC is the responsibility of the service layer,
  not the ORM.
- Every results table carries ``run_id`` referencing ``analysis_run``.
- No table stores synthetic truth data.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Index, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all RefineGuard tables."""


class Exchanger(Base):
    """Exchanger definition; geometry is stored as a JSON string."""

    __tablename__ = "exchanger"

    exchanger_id: Mapped[str] = mapped_column(String, primary_key=True)
    tag: Mapped[str] = mapped_column(String)
    service: Mapped[str] = mapped_column(String)
    source: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    geometry_json: Mapped[str] = mapped_column(String)


class AnalysisRun(Base):
    """One analysis run over a data window for one exchanger."""

    __tablename__ = "analysis_run"

    run_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    exchanger_id: Mapped[str] = mapped_column(ForeignKey("exchanger.exchanger_id"))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    code_version: Mapped[str] = mapped_column(String)
    thresholds_json: Mapped[str] = mapped_column(String)
    assumptions_hash: Mapped[str] = mapped_column(String)
    input_hash: Mapped[str] = mapped_column(String)
    data_window_start: Mapped[datetime] = mapped_column(DateTime)
    data_window_end: Mapped[datetime] = mapped_column(DateTime)
    # "absolute" or "relative"
    mode: Mapped[str] = mapped_column(String)
    kappa: Mapped[float | None] = mapped_column(Float)
    # "complete", "failed", or "partial"
    status: Mapped[str] = mapped_column(String)


class SteadyResult(Base):
    """Per-timestamp steady/flag/thermal result row for one run."""

    __tablename__ = "steady_result"
    __table_args__ = (Index("ix_steady_result_run_id_timestamp", "run_id", "timestamp"),)

    result_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_run.run_id"))
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    steady: Mapped[bool] = mapped_column()
    row_critical: Mapped[bool] = mapped_column()
    flags: Mapped[str] = mapped_column(String)
    u_act_w_m2k: Mapped[float | None] = mapped_column(Float)
    u_clean_cal_w_m2k: Mapped[float | None] = mapped_column(Float)
    rf_cal_m2kw: Mapped[float | None] = mapped_column(Float)
    rf_p5: Mapped[float | None] = mapped_column(Float)
    rf_p95: Mapped[float | None] = mapped_column(Float)
    balance_error_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    diagnosis_class: Mapped[str] = mapped_column(String)


class ReferenceWindow(Base):
    """Post-cleaning reference window candidate/qualification record for one run."""

    __tablename__ = "reference_window"

    window_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_run.run_id"))
    start: Mapped[datetime] = mapped_column(DateTime)
    end: Mapped[datetime] = mapped_column(DateTime)
    ratio: Mapped[float] = mapped_column(Float)
    mk_p_value: Mapped[float] = mapped_column(Float)
    accepted: Mapped[bool] = mapped_column()
    reason: Mapped[str] = mapped_column(String)


class ForecastResult(Base):
    """Forecast gate outcome and adopted/benchmark model parameters for one run."""

    __tablename__ = "forecast_result"

    forecast_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_run.run_id"))
    state: Mapped[str] = mapped_column(String)
    physics_model: Mapped[str] = mapped_column(String)
    reasons: Mapped[str] = mapped_column(String)
    b_fit: Mapped[float | None] = mapped_column(Float)
    a_fit: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime)


class DecisionResult(Base):
    """Economic decision summary (Monte Carlo and recommendation) for one run."""

    __tablename__ = "decision_result"

    decision_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("analysis_run.run_id"))
    p_clean_better: Mapped[float | None] = mapped_column(Float)
    delta_j_p10: Mapped[float | None] = mapped_column(Float)
    delta_j_p50: Mapped[float | None] = mapped_column(Float)
    delta_j_p90: Mapped[float | None] = mapped_column(Float)
    b_star: Mapped[float | None] = mapped_column(Float)
    recommendation_state: Mapped[str] = mapped_column(String)
    recommendation_text: Mapped[str] = mapped_column(String)
    top_driver: Mapped[str | None] = mapped_column(String)
    details_json: Mapped[str | None] = mapped_column(String, nullable=True)


__all__ = (
    "AnalysisRun",
    "Base",
    "DecisionResult",
    "Exchanger",
    "ForecastResult",
    "ReferenceWindow",
    "SteadyResult",
)
