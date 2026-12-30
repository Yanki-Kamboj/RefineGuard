"""Domain HTTP exceptions and centralized FastAPI error envelope handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from refineguard.api.schemas import ErrorBody, ErrorEnvelope

logger = logging.getLogger(__name__)


class RefineGuardAPIError(Exception):
    """Base error mapped cleanly to an HTTP status and ``ErrorEnvelope``."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(RefineGuardAPIError):
    """Resource not found (HTTP 404)."""

    status_code = 404
    code = "not_found"


class ValidationFailure(RefineGuardAPIError):  # noqa: N818
    """Domain validation or input contract failure (HTTP 422)."""

    status_code = 422
    code = "validation_failure"


class NoCompleteRunError(RefineGuardAPIError):
    """Requested complete analysis run does not exist yet (HTTP 409)."""

    status_code = 409
    code = "no_complete_run"


class PayloadTooLargeError(RefineGuardAPIError):
    """Uploaded payload exceeds size limit (HTTP 413)."""

    status_code = 413
    code = "payload_too_large"


class DisplayContractError(RefineGuardAPIError):
    """Service output violated the display contract (HTTP 500)."""

    status_code = 500
    code = "display_contract_violation"


def _envelope_response(
    status_code: int, code: str, message: str, details: dict[str, Any] | None = None
) -> JSONResponse:
    envelope = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details or {}))
    return JSONResponse(status_code=status_code, content=envelope.model_dump())


def install_error_handlers(app: FastAPI) -> None:
    """Install structured error-envelope handlers that never leak tracebacks."""

    @app.exception_handler(RefineGuardAPIError)
    async def _handle_domain_error(
        _request: Request, exc: RefineGuardAPIError
    ) -> JSONResponse:
        return _envelope_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _envelope_response(
            422,
            "validation_failure",
            "Request validation failed.",
            {"errors": exc.errors()},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return _envelope_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled exception on %s %s",
            request.method,
            request.url.path,
            exc_info=exc,
        )
        return _envelope_response(
            500,
            "internal_error",
            "An internal server error occurred.",
        )
