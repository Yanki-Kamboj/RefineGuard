"""Pydantic request and response schemas for the RefineGuard API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Classification = Literal["measured", "calculated", "estimated", "predicted", "diagnosed"]


class ErrorBody(BaseModel):
    """Structured error payload inside the API error envelope."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    """Standard error envelope returned by all error handlers."""

    error: ErrorBody


class ValueWithMeta(BaseModel):
    """Display-contract wrapper pairing numeric outputs with units and provenance."""

    value: float | None
    unit: str
    classification: Classification
    assumption_ids: list[str] = Field(default_factory=list)
    interval_p5: float | None = None
    interval_p95: float | None = None
    data_window: str | None = None
    mode: str | None = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]
    version: str


class ExchangerSummary(BaseModel):
    """Summary metadata for a monitored heat exchanger."""

    exchanger_id: str
    tag: str
    n_tubes_per_pass: int
    n_passes: int
    source: str


class ExchangerListResponse(BaseModel):
    """List wrapper for exchanger summaries."""

    items: list[ExchangerSummary]


class UploadResponse(BaseModel):
    """Response metadata returned after validating and saving an uploaded CSV."""

    exchanger_id: str
    sha256: str
    rows: int
    median_step_s: float | None
    columns: list[str]
    saved_as: str


class AnalysisRequest(BaseModel):
    """Request payload to trigger a synchronous analysis run."""

    sha256: str = Field(..., pattern=r"^[0-9a-fA-F]{64}$")
    cleaning_times: list[datetime] = Field(default_factory=list)
    horizon_days: int = Field(default=90, ge=1, le=365)
    mc_samples: int = Field(default=2000, ge=500, le=5000)
    seed: int = 0


class AnalysisRunResponse(BaseModel):
    """Response returned when an analysis run completes or is accepted."""

    run_id: int
    status: str


class SeriesWithMeta(BaseModel):
    """Display-contract wrapper for numeric time-series arrays."""

    values: list[float | None]
    unit: str
    classification: Classification
    assumption_ids: list[str] = Field(default_factory=list)
    data_window: str | None = None
    mode: str | None = None


class DashboardRfSeriesSummary(BaseModel):
    """R_f series arrays and latest steady/band metrics with display metadata."""

    timestamps: list[str]
    rf_cal_m2kw: SeriesWithMeta
    u_act_w_m2k: SeriesWithMeta
    u_clean_cal_w_m2k: SeriesWithMeta
    rf_p5: SeriesWithMeta
    rf_p95: SeriesWithMeta
    steady: list[bool]
    diagnosis_class: list[str]
    latest_rf: ValueWithMeta
    latest_u_act: ValueWithMeta
    latest_u_clean_cal: ValueWithMeta


class DashboardForecast(BaseModel):
    """Forecast status and parameters with ValueWithMeta wrappers."""

    state: str
    physics_model: str
    reasons: list[str]
    b_fit: ValueWithMeta
    a_fit: ValueWithMeta


class DashboardDecision(BaseModel):
    """Economic decision summary with ValueWithMeta wrappers."""

    p_clean_better: ValueWithMeta
    delta_j_p10: ValueWithMeta
    delta_j_p50: ValueWithMeta
    delta_j_p90: ValueWithMeta
    b_star: ValueWithMeta
    interval_label: str
    recommendation_state: str
    recommendation_text: str
    top_driver: str | None


class DashboardDataWindow(BaseModel):
    """Run data window timestamps and row counts."""

    start: str
    end: str
    n_rows: ValueWithMeta
    n_steady_rows: ValueWithMeta


class DashboardFlagsSummary(BaseModel):
    """Critical row count and per-class diagnosis counts."""

    n_critical_rows: ValueWithMeta
    diagnosis_counts: dict[str, ValueWithMeta]


class DashboardKappa(BaseModel):
    """Calibration factor wrapper including window count."""

    kappa: ValueWithMeta
    n_windows: ValueWithMeta


class DashboardPayload(BaseModel):
    """Complete dashboard payload conforming to the numeric display contract."""

    status: str
    run_id: int
    mode: str
    kappa: DashboardKappa
    rf_series: DashboardRfSeriesSummary
    forecast: DashboardForecast
    decision: DashboardDecision
    data_window: DashboardDataWindow
    flags_summary: DashboardFlagsSummary


class SteadyResultItem(BaseModel):
    """One paginated steady-result row (JSON-safe, NaNs converted to null)."""

    timestamp: str
    steady: bool
    rf_cal_m2kw: float | None
    u_act_w_m2k: float | None
    balance_error_pct: float | None = None
    diagnosis_class: str
    flags: str


class SteadyResultPage(BaseModel):
    """Paginated response of steady results."""

    items: list[SteadyResultItem]
    total: int
    offset: int
    limit: int


class ReferenceWindowItem(BaseModel):
    """One candidate or qualified reference window row."""

    start: str
    end: str
    n_steady: int
    ratio: ValueWithMeta
    mk_p_value: float
    accepted: bool
    reason: str


class ReferenceWindowsResponse(BaseModel):
    """Reference windows table response for an exchanger's latest complete run."""

    status: str
    run_id: int
    mode: str
    min_windows: int
    data_window: str
    items: list[ReferenceWindowItem]


class ForecastResponse(BaseModel):
    """Forecast gate status and parameters for an exchanger's latest complete run."""

    status: str
    run_id: int
    data_window: str
    state: str
    physics_model: str
    reasons: list[str]
    a_fit: ValueWithMeta
    b_fit: ValueWithMeta


class DecisionOptionSchema(BaseModel):
    """Serialized option summary inside DecisionResponse."""

    name: str
    expected_cost: float | None
    p10: float | None = None
    p90: float | None = None
    explanation: str = ""


class DecisionResponse(BaseModel):
    """Economic cleaning decision support payload."""

    status: str
    run_id: int
    data_window: str
    interval_label: str
    recommendation_state: str
    recommendation_text: str
    reasons: list[str]
    p_clean_better: ValueWithMeta
    delta_j_p10: ValueWithMeta
    delta_j_p50: ValueWithMeta
    delta_j_p90: ValueWithMeta
    b_star: ValueWithMeta
    b_fitted: ValueWithMeta
    options: dict[str, DecisionOptionSchema]
    spearman_ranking: list[tuple[str, float]]
    top_driver: str | None = None
    assumption_ids: list[str]
    economic_inputs: dict[str, ValueWithMeta]
