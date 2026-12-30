"""DataSource abstraction over FastAPI (httpx) and direct service layer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from refineguard.data.loader import load_historian_csv
from refineguard.db.repositories import ExchangerRepo
from refineguard.db.session import init_db, make_engine, make_session_factory
from refineguard.services.analysis_service import (
    get_dashboard_payload,
    get_decision_payload,
    get_forecast_payload,
    get_reference_windows_payload,
    get_steady_results_page,
    run_analysis_for_exchanger,
)

_DEFAULT_DB_URL = "sqlite:///data/refineguard.db"
_DEFAULT_DATA_DIR = "data/raw"


class DataSource(ABC):
    """Abstract interface used by all Streamlit pages (API or direct service)."""

    @abstractmethod
    def dashboard(self, exchanger_id: str) -> dict[str, Any]:
        """Fetch dashboard payload or ``{'status': 'no_complete_run'}``."""

    @abstractmethod
    def steady_results(
        self, exchanger_id: str, offset: int = 0, limit: int = 500
    ) -> dict[str, Any]:
        """Fetch paginated steady results for the latest complete run."""

    @abstractmethod
    def list_exchangers(self) -> list[dict[str, Any]]:
        """List registered exchangers."""

    @abstractmethod
    def upload_csv(self, exchanger_id: str, content: bytes, filename: str) -> dict[str, Any]:
        """Validate and store a historian CSV for an exchanger."""

    @abstractmethod
    def run_analysis(
        self,
        exchanger_id: str,
        sha256: str,
        cleaning_times: list[str] | None = None,
        horizon_days: int = 90,
        mc_samples: int = 2000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Trigger synchronous analysis over an uploaded measurement SHA-256."""

    @abstractmethod
    def reference_windows(self, exchanger_id: str) -> dict[str, Any]:
        """Fetch reference-window qualification records for the latest complete run."""

    @abstractmethod
    def forecast(self, exchanger_id: str) -> dict[str, Any]:
        """Fetch forecast gate state and fitted parameters for the latest complete run."""

    @abstractmethod
    def decision(self, exchanger_id: str) -> dict[str, Any]:
        """Fetch economic cleaning decision payload for the latest complete run."""


class ApiSource(DataSource):
    """HTTP client talking to the RefineGuard FastAPI server via httpx."""

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def dashboard(self, exchanger_id: str) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get(f"/api/v1/exchangers/{exchanger_id}/dashboard")
            if resp.status_code == 409:
                return {"status": "no_complete_run"}
            resp.raise_for_status()
            return dict(resp.json())

    def steady_results(
        self, exchanger_id: str, offset: int = 0, limit: int = 500
    ) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get(
                f"/api/v1/exchangers/{exchanger_id}/steady-results",
                params={"offset": offset, "limit": limit},
            )
            resp.raise_for_status()
            return dict(resp.json())

    def list_exchangers(self) -> list[dict[str, Any]]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get("/api/v1/exchangers")
            resp.raise_for_status()
            items = resp.json().get("items", [])
            return [dict(item) for item in items]

    def upload_csv(self, exchanger_id: str, content: bytes, filename: str) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.post(
                f"/api/v1/exchangers/{exchanger_id}/measurements",
                files={"file": (filename, content, "text/csv")},
            )
            resp.raise_for_status()
            return dict(resp.json())

    def run_analysis(
        self,
        exchanger_id: str,
        sha256: str,
        cleaning_times: list[str] | None = None,
        horizon_days: int = 90,
        mc_samples: int = 2000,
        seed: int = 0,
    ) -> dict[str, Any]:
        payload = {
            "sha256": sha256,
            "cleaning_times": cleaning_times or [],
            "horizon_days": horizon_days,
            "mc_samples": mc_samples,
            "seed": seed,
        }
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.post(f"/api/v1/exchangers/{exchanger_id}/analysis", json=payload)
            resp.raise_for_status()
            return dict(resp.json())

    def reference_windows(self, exchanger_id: str) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get(f"/api/v1/exchangers/{exchanger_id}/reference-windows")
            if resp.status_code == 409:
                return {"status": "no_complete_run", "items": []}
            resp.raise_for_status()
            return dict(resp.json())

    def forecast(self, exchanger_id: str) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get(f"/api/v1/exchangers/{exchanger_id}/forecast")
            if resp.status_code == 409:
                return {"status": "no_complete_run"}
            resp.raise_for_status()
            return dict(resp.json())

    def decision(self, exchanger_id: str) -> dict[str, Any]:
        with httpx.Client(base_url=self._base_url, timeout=self._timeout) as client:
            resp = client.get(f"/api/v1/exchangers/{exchanger_id}/decision")
            if resp.status_code == 409:
                return {"status": "no_complete_run"}
            resp.raise_for_status()
            return dict(resp.json())


def _normalize_service_dashboard(raw: dict[str, Any]) -> dict[str, Any]:
    """Align direct service payload with API DashboardPayload shape and data_window metadata."""
    if raw.get("status") == "no_complete_run":
        return {"status": "no_complete_run"}

    dw = dict(raw["data_window"])
    window_str = f"{dw['start']}..{dw['end']}"
    mode = str(raw["mode"])

    def _with_window(entry: dict[str, Any], *, add_mode: bool = False) -> dict[str, Any]:
        out = dict(entry)
        out.setdefault("data_window", window_str)
        if add_mode:
            out["mode"] = mode
        return out

    kappa_raw = dict(raw["kappa"])
    n_win_meta = _with_window(dict(kappa_raw["n_windows"]))
    kappa_meta = _with_window(
        {
            "value": kappa_raw.get("value"),
            "unit": kappa_raw.get("unit", "-"),
            "classification": kappa_raw.get("classification", "diagnosed"),
            "assumption_ids": list(kappa_raw.get("assumption_ids", ["REF-01"])),
        }
    )

    rf_raw = dict(raw["rf_series"])
    rf_vals = rf_raw["rf_cal_m2kw"]["values"]
    p5_vals = rf_raw["rf_p5"]["values"]
    p95_vals = rf_raw["rf_p95"]["values"]
    u_act_vals = rf_raw["u_act_w_m2k"]["values"]
    u_cal_vals = rf_raw["u_clean_cal_w_m2k"]["values"]

    def _last_valid(seq: list[Any]) -> float | None:
        for val in reversed(seq):
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return float(val)
        return None

    fc_raw = dict(raw["forecast"])
    dec_raw = dict(raw["decision"])
    flags_raw = dict(raw["flags_summary"])
    diag_counts = {
        str(k): _with_window(dict(v))
        for k, v in dict(flags_raw.get("diagnosis_counts", {})).items()
    }

    return {
        "status": str(raw.get("status", "complete")),
        "run_id": int(raw["run_id"]),
        "mode": mode,
        "kappa": {"kappa": kappa_meta, "n_windows": n_win_meta},
        "rf_series": {
            "timestamps": list(rf_raw["timestamps"]),
            "rf_cal_m2kw": _with_window(dict(rf_raw["rf_cal_m2kw"]), add_mode=True),
            "u_act_w_m2k": _with_window(dict(rf_raw["u_act_w_m2k"])),
            "u_clean_cal_w_m2k": _with_window(dict(rf_raw["u_clean_cal_w_m2k"]), add_mode=True),
            "rf_p5": _with_window(dict(rf_raw["rf_p5"]), add_mode=True),
            "rf_p95": _with_window(dict(rf_raw["rf_p95"]), add_mode=True),
            "steady": list(rf_raw["steady"]),
            "diagnosis_class": list(rf_raw["diagnosis_class"]["values"]),
            "latest_rf": {
                "value": _last_valid(rf_vals),
                "unit": rf_raw["rf_cal_m2kw"]["unit"],
                "classification": rf_raw["rf_cal_m2kw"]["classification"],
                "interval_p5": _last_valid(p5_vals),
                "interval_p95": _last_valid(p95_vals),
                "data_window": window_str,
                "mode": mode,
            },
            "latest_u_act": {
                "value": _last_valid(u_act_vals),
                "unit": rf_raw["u_act_w_m2k"]["unit"],
                "classification": rf_raw["u_act_w_m2k"]["classification"],
                "data_window": window_str,
            },
            "latest_u_clean_cal": {
                "value": _last_valid(u_cal_vals),
                "unit": rf_raw["u_clean_cal_w_m2k"]["unit"],
                "classification": rf_raw["u_clean_cal_w_m2k"]["classification"],
                "data_window": window_str,
                "mode": mode,
            },
        },
        "forecast": {
            "state": fc_raw["state"],
            "physics_model": fc_raw["physics_model"],
            "reasons": list(fc_raw.get("reasons", [])),
            "b_fit": _with_window(dict(fc_raw["b_fit"])),
            "a_fit": _with_window(dict(fc_raw["a_fit"])),
        },
        "decision": {
            "p_clean_better": _with_window(dict(dec_raw["p_clean_better"])),
            "delta_j_p10": _with_window(dict(dec_raw["delta_j_p10"])),
            "delta_j_p50": _with_window(dict(dec_raw["delta_j_p50"])),
            "delta_j_p90": _with_window(dict(dec_raw["delta_j_p90"])),
            "b_star": _with_window(dict(dec_raw["b_star"])),
            "interval_label": dec_raw.get("interval_label", "P10-P90"),
            "recommendation_state": dec_raw.get("recommendation_state", "suppressed"),
            "recommendation_text": dec_raw.get("recommendation_text", ""),
            "top_driver": dec_raw.get("top_driver"),
        },
        "data_window": {
            "start": dw["start"],
            "end": dw["end"],
            "n_rows": _with_window(dict(dw["n_rows"])),
            "n_steady_rows": _with_window(dict(dw["n_steady_rows"])),
        },
        "flags_summary": {
            "n_critical_rows": _with_window(dict(flags_raw["n_critical_rows"])),
            "diagnosis_counts": diag_counts,
        },
    }


class ServiceSource(DataSource):
    """Direct in-process source using ``services.analysis_service`` and SQLite."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        data_dir: Path | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._data_dir = data_dir or Path(os.environ.get("REFINEGUARD_DATA_DIR", _DEFAULT_DATA_DIR))

    def dashboard(self, exchanger_id: str) -> dict[str, Any]:
        with self._session_factory() as session:
            raw = get_dashboard_payload(session, exchanger_id)
        return _normalize_service_dashboard(raw)

    def steady_results(
        self, exchanger_id: str, offset: int = 0, limit: int = 500
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            res = get_steady_results_page(session, exchanger_id, offset=offset, limit=limit)
        if res is None:
            return {"items": [], "total": 0, "offset": offset, "limit": limit}
        items, total = res
        return {"items": items, "total": total, "offset": offset, "limit": limit}

    def list_exchangers(self) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            records = ExchangerRepo(session).list_all()
        out: list[dict[str, Any]] = []
        for rec in records:
            geom: dict[str, Any] = json.loads(rec.geometry_json) if rec.geometry_json else {}
            out.append(
                {
                    "exchanger_id": rec.exchanger_id,
                    "tag": rec.tag,
                    "n_tubes_per_pass": int(geom.get("n_tubes_per_pass", 0)),
                    "n_passes": int(geom.get("n_passes", 0)),
                    "source": rec.source,
                }
            )
        return out

    def upload_csv(self, exchanger_id: str, content: bytes, filename: str) -> dict[str, Any]:
        del filename
        sha256 = hashlib.sha256(content).hexdigest()
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            df = load_historian_csv(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        dest_dir = self._data_dir / exchanger_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{sha256}.csv"
        if not dest_path.exists():
            dest_path.write_bytes(content)

        raw_step = df.attrs.get("median_step_s", float("nan"))
        median_step = (
            float(raw_step)
            if isinstance(raw_step, (int, float)) and math.isfinite(raw_step)
            else None
        )
        return {
            "exchanger_id": exchanger_id,
            "sha256": sha256,
            "rows": int(len(df)),
            "median_step_s": median_step,
            "columns": [str(c) for c in df.columns],
            "saved_as": f"{exchanger_id}/{sha256}.csv",
        }

    def run_analysis(
        self,
        exchanger_id: str,
        sha256: str,
        cleaning_times: list[str] | None = None,
        horizon_days: int = 90,
        mc_samples: int = 2000,
        seed: int = 0,
    ) -> dict[str, Any]:
        raw_path = self._data_dir / exchanger_id / f"{sha256.lower()}.csv"
        df = load_historian_csv(raw_path)
        parsed_cleans = [pd.Timestamp(ct).tz_convert("UTC") for ct in (cleaning_times or [])]
        with self._session_factory() as session:
            run_id = run_analysis_for_exchanger(
                session=session,
                exchanger_id=exchanger_id,
                observed_df=df,
                cleaning_times=parsed_cleans,
                horizon_days=horizon_days,
                mc_samples=mc_samples,
                seed=seed,
            )
        return {"run_id": run_id, "status": "complete"}

    def reference_windows(self, exchanger_id: str) -> dict[str, Any]:
        with self._session_factory() as session:
            return get_reference_windows_payload(session, exchanger_id)

    def forecast(self, exchanger_id: str) -> dict[str, Any]:
        with self._session_factory() as session:
            return get_forecast_payload(session, exchanger_id)

    def decision(self, exchanger_id: str) -> dict[str, Any]:
        with self._session_factory() as session:
            return get_decision_payload(session, exchanger_id)


def get_data_source() -> DataSource:
    """Select ``ApiSource`` if ``REFINEGUARD_API_URL`` is set, else ``ServiceSource``."""
    api_url = os.environ.get("REFINEGUARD_API_URL", "").strip()
    if api_url:
        return ApiSource(api_url)
    db_url = os.environ.get("REFINEGUARD_DB_URL", _DEFAULT_DB_URL)
    engine = make_engine(db_url)
    init_db(engine)
    return ServiceSource(make_session_factory(engine))
