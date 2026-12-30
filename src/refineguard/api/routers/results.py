"""Dashboard payload and paginated steady-result endpoints."""

from __future__ import annotations

import math
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from refineguard.api.deps import get_session
from refineguard.api.errors import DisplayContractError, NoCompleteRunError, NotFoundError
from refineguard.api.schemas import (
    DashboardDataWindow,
    DashboardDecision,
    DashboardFlagsSummary,
    DashboardForecast,
    DashboardKappa,
    DashboardPayload,
    DashboardRfSeriesSummary,
    DecisionOptionSchema,
    DecisionResponse,
    ForecastResponse,
    ReferenceWindowItem,
    ReferenceWindowsResponse,
    SeriesWithMeta,
    SteadyResultItem,
    SteadyResultPage,
    ValueWithMeta,
)
from refineguard.db.repositories import ExchangerRepo
from refineguard.services.analysis_service import (
    get_dashboard_payload,
    get_decision_payload,
    get_forecast_payload,
    get_reference_windows_payload,
    get_steady_results_page,
)

router = APIRouter(prefix="/exchangers", tags=["results"])


def _clean_float(val: object) -> float | None:
    """Convert non-finite floats (NaN/Inf) into ``None`` for strict JSON ``null``."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _clean_series(values: object) -> list[float | None]:
    if not isinstance(values, list):
        raise DisplayContractError("Expected list of numeric series values.")
    return [_clean_float(v) for v in values]


def _require_meta(
    raw: object,
    *,
    field_name: str,
    data_window: str,
    mode: str | None = None,
    interval_p5: float | None = None,
    interval_p95: float | None = None,
) -> ValueWithMeta:
    if not isinstance(raw, dict):
        raise DisplayContractError(f"Field {field_name!r} missing metadata object.")
    unit = raw.get("unit")
    classification = raw.get("classification")
    if not isinstance(unit, str) or not unit or not isinstance(classification, str):
        raise DisplayContractError(
            f"Display contract violated on {field_name!r}: unit or classification missing."
        )
    assump = raw.get("assumption_ids", [])
    assumption_ids = [str(a) for a in assump] if isinstance(assump, list) else []
    return ValueWithMeta(
        value=_clean_float(raw.get("value")),
        unit=unit,
        classification=classification,  # type: ignore[arg-type]
        assumption_ids=assumption_ids,
        interval_p5=_clean_float(interval_p5),
        interval_p95=_clean_float(interval_p95),
        data_window=data_window,
        mode=mode,
    )


def _require_series_meta(
    raw: object,
    *,
    field_name: str,
    data_window: str,
    mode: str | None = None,
) -> SeriesWithMeta:
    if not isinstance(raw, dict):
        raise DisplayContractError(f"Series field {field_name!r} missing metadata object.")
    unit = raw.get("unit")
    classification = raw.get("classification")
    if not isinstance(unit, str) or not unit or not isinstance(classification, str):
        raise DisplayContractError(
            f"Display contract violated on {field_name!r}: unit or classification missing."
        )
    return SeriesWithMeta(
        values=_clean_series(raw.get("values")),
        unit=unit,
        classification=classification,  # type: ignore[arg-type]
        data_window=data_window,
        mode=mode,
    )


def _last_valid(values: list[float | None]) -> float | None:
    for v in reversed(values):
        if v is not None:
            return v
    return None


@router.get("/{exchanger_id}/dashboard", response_model=DashboardPayload)
def get_exchanger_dashboard(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
) -> DashboardPayload:
    """Return the validated display-contract dashboard payload for the latest complete run."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")

    raw: dict[str, Any] = get_dashboard_payload(session, exchanger_id)
    if raw.get("status") == "no_complete_run":
        raise NoCompleteRunError(f"No complete analysis run found for {exchanger_id!r}.")

    dw = raw.get("data_window", {})
    win_start = str(dw.get("start", ""))
    win_end = str(dw.get("end", ""))
    data_window_str = f"{win_start}..{win_end}"
    mode = str(raw.get("mode", "relative"))

    kappa_raw = raw.get("kappa", {})
    rf_raw = raw.get("rf_series", {})
    fc_raw = raw.get("forecast", {})
    dec_raw = raw.get("decision", {})
    flags_raw = raw.get("flags_summary", {})

    rf_series_meta = _require_series_meta(
        rf_raw.get("rf_cal_m2kw"),
        field_name="rf_series.rf_cal_m2kw",
        data_window=data_window_str,
        mode=mode,
    )
    u_act_meta = _require_series_meta(
        rf_raw.get("u_act_w_m2k"),
        field_name="rf_series.u_act_w_m2k",
        data_window=data_window_str,
    )
    u_clean_meta = _require_series_meta(
        rf_raw.get("u_clean_cal_w_m2k"),
        field_name="rf_series.u_clean_cal_w_m2k",
        data_window=data_window_str,
        mode=mode,
    )
    rf_p5_meta = _require_series_meta(
        rf_raw.get("rf_p5"),
        field_name="rf_series.rf_p5",
        data_window=data_window_str,
        mode=mode,
    )
    rf_p95_meta = _require_series_meta(
        rf_raw.get("rf_p95"),
        field_name="rf_series.rf_p95",
        data_window=data_window_str,
        mode=mode,
    )

    diag_counts: dict[str, ValueWithMeta] = {}
    raw_diag_counts = flags_raw.get("diagnosis_counts", {})
    if isinstance(raw_diag_counts, dict):
        for cls_name, entry in raw_diag_counts.items():
            diag_counts[str(cls_name)] = _require_meta(
                entry,
                field_name=f"flags_summary.diagnosis_counts.{cls_name}",
                data_window=data_window_str,
            )

    return DashboardPayload(
        status=str(raw.get("status", "complete")),
        run_id=int(raw["run_id"]),
        mode=mode,
        kappa=DashboardKappa(
            kappa=_require_meta(kappa_raw, field_name="kappa", data_window=data_window_str),
            n_windows=_require_meta(
                kappa_raw.get("n_windows"),
                field_name="kappa.n_windows",
                data_window=data_window_str,
            ),
        ),
        rf_series=DashboardRfSeriesSummary(
            timestamps=[str(t) for t in rf_raw.get("timestamps", [])],
            rf_cal_m2kw=rf_series_meta,
            u_act_w_m2k=u_act_meta,
            u_clean_cal_w_m2k=u_clean_meta,
            rf_p5=rf_p5_meta,
            rf_p95=rf_p95_meta,
            steady=[bool(s) for s in rf_raw.get("steady", [])],
            diagnosis_class=[
                str(d) for d in rf_raw.get("diagnosis_class", {}).get("values", [])
            ],
            latest_rf=ValueWithMeta(
                value=_last_valid(rf_series_meta.values),
                unit=rf_series_meta.unit,
                classification=rf_series_meta.classification,
                interval_p5=_last_valid(rf_p5_meta.values),
                interval_p95=_last_valid(rf_p95_meta.values),
                data_window=data_window_str,
                mode=mode,
            ),
            latest_u_act=ValueWithMeta(
                value=_last_valid(u_act_meta.values),
                unit=u_act_meta.unit,
                classification=u_act_meta.classification,
                data_window=data_window_str,
            ),
            latest_u_clean_cal=ValueWithMeta(
                value=_last_valid(u_clean_meta.values),
                unit=u_clean_meta.unit,
                classification=u_clean_meta.classification,
                data_window=data_window_str,
                mode=mode,
            ),
        ),
        forecast=DashboardForecast(
            state=str(fc_raw.get("state", "suppressed")),
            physics_model=str(fc_raw.get("physics_model", "none")),
            reasons=[str(r) for r in fc_raw.get("reasons", [])],
            b_fit=_require_meta(
                fc_raw.get("b_fit"),
                field_name="forecast.b_fit",
                data_window=data_window_str,
            ),
            a_fit=_require_meta(
                fc_raw.get("a_fit"),
                field_name="forecast.a_fit",
                data_window=data_window_str,
            ),
        ),
        decision=DashboardDecision(
            p_clean_better=_require_meta(
                dec_raw.get("p_clean_better"),
                field_name="decision.p_clean_better",
                data_window=data_window_str,
            ),
            delta_j_p10=_require_meta(
                dec_raw.get("delta_j_p10"),
                field_name="decision.delta_j_p10",
                data_window=data_window_str,
            ),
            delta_j_p50=_require_meta(
                dec_raw.get("delta_j_p50"),
                field_name="decision.delta_j_p50",
                data_window=data_window_str,
            ),
            delta_j_p90=_require_meta(
                dec_raw.get("delta_j_p90"),
                field_name="decision.delta_j_p90",
                data_window=data_window_str,
            ),
            b_star=_require_meta(
                dec_raw.get("b_star"),
                field_name="decision.b_star",
                data_window=data_window_str,
            ),
            interval_label=str(dec_raw.get("interval_label", "P10-P90")),
            recommendation_state=str(dec_raw.get("recommendation_state", "suppressed")),
            recommendation_text=str(dec_raw.get("recommendation_text", "")),
            top_driver=(
                str(dec_raw["top_driver"]) if dec_raw.get("top_driver") is not None else None
            ),
        ),
        data_window=DashboardDataWindow(
            start=win_start,
            end=win_end,
            n_rows=_require_meta(
                dw.get("n_rows"),
                field_name="data_window.n_rows",
                data_window=data_window_str,
            ),
            n_steady_rows=_require_meta(
                dw.get("n_steady_rows"),
                field_name="data_window.n_steady_rows",
                data_window=data_window_str,
            ),
        ),
        flags_summary=DashboardFlagsSummary(
            n_critical_rows=_require_meta(
                flags_raw.get("n_critical_rows"),
                field_name="flags_summary.n_critical_rows",
                data_window=data_window_str,
            ),
            diagnosis_counts=diag_counts,
        ),
    )


@router.get("/{exchanger_id}/steady-results", response_model=SteadyResultPage)
def get_steady_results(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=2000)] = 500,
) -> SteadyResultPage:
    """Return paginated steady-state results for the latest complete run."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")

    page_res = get_steady_results_page(session, exchanger_id, offset=offset, limit=limit)
    if page_res is None:
        raise NoCompleteRunError(f"No complete analysis run found for {exchanger_id!r}.")
    items_raw, total = page_res

    items = [
        SteadyResultItem(
            timestamp=str(row["timestamp"]),
            steady=bool(row["steady"]),
            rf_cal_m2kw=_clean_float(row["rf_cal_m2kw"]),
            u_act_w_m2k=_clean_float(row["u_act_w_m2k"]),
            balance_error_pct=_clean_float(row.get("balance_error_pct")),
            diagnosis_class=str(row["diagnosis_class"]),
            flags=str(row["flags"]),
        )
        for row in items_raw
    ]
    return SteadyResultPage(items=items, total=total, offset=offset, limit=limit)


@router.get("/{exchanger_id}/reference-windows", response_model=ReferenceWindowsResponse)
def get_reference_windows(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
) -> ReferenceWindowsResponse:
    """Return candidate and accepted post-cleaning reference windows."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")
    raw: dict[str, Any] = get_reference_windows_payload(session, exchanger_id)
    if raw.get("status") == "no_complete_run":
        raise NoCompleteRunError(f"No complete analysis run found for {exchanger_id!r}.")
    data_window = str(raw["data_window"])
    items = [
        ReferenceWindowItem(
            start=str(w["start"]),
            end=str(w["end"]),
            n_steady=int(w["n_steady"]),
            ratio=_require_meta(
                w["ratio"], field_name="reference_window.ratio", data_window=data_window
            ),
            mk_p_value=float(w["mk_p_value"]),
            accepted=bool(w["accepted"]),
            reason=str(w["reason"]),
        )
        for w in raw.get("items", [])
    ]
    return ReferenceWindowsResponse(
        status="complete",
        run_id=int(raw["run_id"]),
        mode=str(raw["mode"]),
        min_windows=int(raw["min_windows"]),
        data_window=data_window,
        items=items,
    )


@router.get("/{exchanger_id}/forecast", response_model=ForecastResponse)
def get_forecast(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
) -> ForecastResponse:
    """Return forecast gate status, reasons, and fitted Kern-Seaton parameters."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")
    raw: dict[str, Any] = get_forecast_payload(session, exchanger_id)
    if raw.get("status") == "no_complete_run":
        raise NoCompleteRunError(f"No complete analysis run found for {exchanger_id!r}.")
    data_window = str(raw["data_window"])
    return ForecastResponse(
        status="complete",
        run_id=int(raw["run_id"]),
        data_window=data_window,
        state=str(raw["state"]),
        physics_model=str(raw["physics_model"]),
        reasons=[str(r) for r in raw.get("reasons", [])],
        a_fit=_require_meta(raw["a_fit"], field_name="forecast.a_fit", data_window=data_window),
        b_fit=_require_meta(raw["b_fit"], field_name="forecast.b_fit", data_window=data_window),
    )


@router.get("/{exchanger_id}/decision", response_model=DecisionResponse)
def get_decision(
    exchanger_id: str,
    session: Annotated[Session, Depends(get_session)],
) -> DecisionResponse:
    """Return economic cleaning decision, options, sensitivity, and assumptions."""
    if ExchangerRepo(session).get(exchanger_id) is None:
        raise NotFoundError(f"Exchanger {exchanger_id!r} not found.")
    raw: dict[str, Any] = get_decision_payload(session, exchanger_id)
    if raw.get("status") == "no_complete_run":
        raise NoCompleteRunError(f"No complete analysis run found for {exchanger_id!r}.")
    data_window = str(raw["data_window"])

    raw_opts = raw.get("options", {})
    options: dict[str, DecisionOptionSchema] = {}
    if isinstance(raw_opts, dict):
        for k, opt in raw_opts.items():
            options[str(k)] = DecisionOptionSchema(
                name=str(opt.get("name", k)),
                expected_cost=_clean_float(opt.get("expected_cost")),
                p10=_clean_float(opt.get("p10")),
                p90=_clean_float(opt.get("p90")),
                explanation=str(opt.get("explanation", "")),
            )

    raw_econ = raw.get("economic_inputs", {})
    econ_inputs: dict[str, ValueWithMeta] = {}
    if isinstance(raw_econ, dict):
        for k, entry in raw_econ.items():
            econ_inputs[str(k)] = _require_meta(
                entry, field_name=f"decision.economic_inputs.{k}", data_window=data_window
            )

    raw_ranking = raw.get("spearman_ranking", [])
    ranking = [(str(pair[0]), float(pair[1])) for pair in raw_ranking]

    return DecisionResponse(
        status="complete",
        run_id=int(raw["run_id"]),
        data_window=data_window,
        interval_label=str(raw.get("interval_label", "P10-P90")),
        recommendation_state=str(raw["recommendation_state"]),
        recommendation_text=str(raw["recommendation_text"]),
        reasons=[str(r) for r in raw.get("reasons", [])],
        p_clean_better=_require_meta(
            raw["p_clean_better"],
            field_name="decision.p_clean_better",
            data_window=data_window,
        ),
        delta_j_p10=_require_meta(
            raw["delta_j_p10"], field_name="decision.delta_j_p10", data_window=data_window
        ),
        delta_j_p50=_require_meta(
            raw["delta_j_p50"], field_name="decision.delta_j_p50", data_window=data_window
        ),
        delta_j_p90=_require_meta(
            raw["delta_j_p90"], field_name="decision.delta_j_p90", data_window=data_window
        ),
        b_star=_require_meta(
            raw["b_star"], field_name="decision.b_star", data_window=data_window
        ),
        b_fitted=_require_meta(
            raw["b_fitted"], field_name="decision.b_fitted", data_window=data_window
        ),
        options=options,
        spearman_ranking=ranking,
        top_driver=str(raw["top_driver"]) if raw.get("top_driver") is not None else None,
        assumption_ids=[str(a) for a in raw.get("assumption_ids", [])],
        economic_inputs=econ_inputs,
    )
