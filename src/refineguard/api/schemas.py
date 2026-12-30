"""Pydantic request and response schemas for the RefineGuard API."""

from __future__ import annotations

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
