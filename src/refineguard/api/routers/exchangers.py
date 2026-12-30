"""Exchanger metadata router."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from refineguard.api.deps import get_session
from refineguard.api.errors import NotFoundError
from refineguard.api.schemas import ExchangerListResponse, ExchangerSummary
from refineguard.db.repositories import ExchangerRecord, ExchangerRepo

router = APIRouter(prefix="/exchangers", tags=["exchangers"])


def _to_summary(rec: ExchangerRecord) -> ExchangerSummary:
    geom: dict[str, Any] = json.loads(rec.geometry_json) if rec.geometry_json else {}
    return ExchangerSummary(
        exchanger_id=rec.exchanger_id,
        tag=rec.tag,
        n_tubes_per_pass=int(geom.get("n_tubes_per_pass", 0)),
        n_passes=int(geom.get("n_passes", 0)),
        source=rec.source,
    )


@router.get("", response_model=ExchangerListResponse)
def list_exchangers(
    session: Annotated[Session, Depends(get_session)],
) -> ExchangerListResponse:
    """List all registered heat exchangers."""
    records = ExchangerRepo(session).list_all()
    return ExchangerListResponse(items=[_to_summary(r) for r in records])


@router.get("/{exchanger_id}", response_model=ExchangerSummary)
def get_exchanger(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
) -> ExchangerSummary:
    """Get summary metadata for one exchanger, or 404 if missing."""
    rec = ExchangerRepo(session).get(exchanger_id)
    if rec is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")
    return _to_summary(rec)
