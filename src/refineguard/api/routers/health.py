"""Health check router."""

from __future__ import annotations

from fastapi import APIRouter

from refineguard import __version__
from refineguard.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service liveness and package version."""
    return HealthResponse(status="ok", version=__version__)
