"""Synchronous analysis trigger endpoint (MVP scope)."""

from __future__ import annotations

from datetime import UTC
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from refineguard.api.deps import get_data_dir, get_session
from refineguard.api.errors import NotFoundError, ValidationFailure
from refineguard.api.schemas import AnalysisRequest, AnalysisRunResponse
from refineguard.data.loader import load_historian_csv
from refineguard.db.repositories import ExchangerRepo
from refineguard.services.analysis_service import run_analysis_for_exchanger

router = APIRouter(prefix="/exchangers", tags=["analysis"])


@router.post(
    "/{exchanger_id}/analysis",
    response_model=AnalysisRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_analysis(
    exchanger_id: str,
    req: AnalysisRequest,
    session: Annotated[Session, Depends(get_session)],
) -> AnalysisRunResponse:
    """Run the full analysis pipeline synchronously for an uploaded measurement SHA-256.

    Note: Analysis executes synchronously in the MVP; asynchronous background job
    queues are out of scope.
    """
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")

    sha_norm = req.sha256.lower()
    raw_path = get_data_dir() / exchanger_id / f"{sha_norm}.csv"
    if not raw_path.is_file():
        raise NotFoundError(
            f"Measurement file for sha256={sha_norm!r} not found for exchanger {exchanger_id!r}."
        )

    df = load_historian_csv(raw_path)
    ts_min = pd.Timestamp(df["timestamp"].min()).tz_convert("UTC")
    ts_max = pd.Timestamp(df["timestamp"].max()).tz_convert("UTC")

    clean_timestamps: list[pd.Timestamp] = []
    for ct in req.cleaning_times:
        if ct.tzinfo is None or ct.utcoffset() is None:
            raise ValidationFailure(
                "Cleaning times must be timezone-aware UTC datetimes.",
                details={"cleaning_time": ct.isoformat()},
            )
        ts = pd.Timestamp(ct.astimezone(UTC))
        if ts < ts_min or ts > ts_max:
            raise ValidationFailure(
                "Cleaning time lies outside the uploaded data window.",
                details={
                    "cleaning_time": ts.isoformat(),
                    "window_start": ts_min.isoformat(),
                    "window_end": ts_max.isoformat(),
                },
            )
        clean_timestamps.append(ts)

    run_id = run_analysis_for_exchanger(
        session=session,
        exchanger_id=exchanger_id,
        observed_df=df,
        cleaning_times=clean_timestamps,
        horizon_days=req.horizon_days,
        mc_samples=req.mc_samples,
        seed=req.seed,
    )
    return AnalysisRunResponse(run_id=run_id, status="complete")
