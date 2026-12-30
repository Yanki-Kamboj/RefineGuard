"""FastAPI application factory for RefineGuard (no global app created at import)."""

from __future__ import annotations

from fastapi import FastAPI

from refineguard import __version__
from refineguard.api.errors import install_error_handlers
from refineguard.api.routers import analysis, exchangers, health, measurements, results


def create_app() -> FastAPI:
    """Construct and configure the RefineGuard FastAPI application."""
    app = FastAPI(
        title="RefineGuard API",
        version=__version__,
        openapi_url="/api/v1/openapi.json",
    )
    install_error_handlers(app)
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(exchangers.router, prefix="/api/v1")
    app.include_router(measurements.router, prefix="/api/v1")
    app.include_router(analysis.router, prefix="/api/v1")
    app.include_router(results.router, prefix="/api/v1")
    return app
