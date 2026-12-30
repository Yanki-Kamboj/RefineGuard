"""Historian CSV measurement upload endpoint."""

from __future__ import annotations

import hashlib
import math
import tempfile
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from refineguard.api.deps import get_data_dir, get_session
from refineguard.api.errors import NotFoundError, PayloadTooLargeError, ValidationFailure
from refineguard.api.schemas import UploadResponse
from refineguard.data.loader import load_historian_csv
from refineguard.db.repositories import ExchangerRepo

router = APIRouter(prefix="/exchangers", tags=["measurements"])

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.post("/{exchanger_id}/measurements", response_model=UploadResponse)
async def upload_measurements(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
    file: Annotated[UploadFile, File(...)],
) -> UploadResponse:
    """Validate an uploaded historian CSV in a temp copy and persist by SHA-256."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")

    raw_bytes = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise PayloadTooLargeError("Uploaded CSV exceeds the 50 MB maximum size.")

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Always validate in a temp copy first; never trust the destination path.
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        df = load_historian_csv(tmp_path)
    except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValidationFailure(
            "Invalid historian CSV upload.",
            details={"loader_error": str(exc)},
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    data_dir = get_data_dir()
    exch_dir = data_dir / exchanger_id
    exch_dir.mkdir(parents=True, exist_ok=True)
    dest_path = exch_dir / f"{sha256}.csv"
    if not dest_path.exists():
        dest_path.write_bytes(raw_bytes)

    raw_step = df.attrs.get("median_step_s", float("nan"))
    median_step_s = (
        float(raw_step)
        if isinstance(raw_step, (int, float)) and math.isfinite(raw_step)
        else None
    )

    return UploadResponse(
        exchanger_id=exchanger_id,
        sha256=sha256,
        rows=int(len(df)),
        median_step_s=median_step_s,
        columns=[str(c) for c in df.columns],
        saved_as=f"{exchanger_id}/{sha256}.csv",
    )
