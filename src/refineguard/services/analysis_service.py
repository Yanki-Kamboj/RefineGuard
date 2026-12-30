"""Application service: single orchestration boundary between analysis and db."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from refineguard import __version__
from refineguard.analysis.forecast_run import run_forecast_with_diagnostics
from refineguard.analysis.montecarlo import mc_steady_point
from refineguard.analysis.reference import (
    calibrated_rf,
    calibration_factor,
    candidate_windows,
    qualify_window,
    qualify_window_reason,
    reference_residual_drift,
)
from refineguard.analysis.series import ViscosityPoints, compute_series
from refineguard.config import Thresholds
from refineguard.data.validation import run_validation
from refineguard.db.repositories import (
    DecisionRepo,
    ExchangerRecord,
    ExchangerRepo,
    ForecastRepo,
    ResultRepo,
    RunRepo,
    WindowRecord,
)
from refineguard.diagnosis.rules import classify_series
from refineguard.economics.decision import (
    DecisionInputs,
    breakeven_growth_rate,
    delta_j,
    evaluate_options,
    recommend,
)
from refineguard.economics.montecarlo_econ import default_econ_distributions, mc_decision
from refineguard.economics.penalty import penalty_rate_kw
from refineguard.economics.sensitivity import spearman_ranking, top_driver
from refineguard.engineering.performance import ExchangerGeometry, OperatingPoint
from refineguard.engineering.properties import (
    DEFAULT_CP_COEFFICIENTS,
    CpCoefficients,
    density_from_api,
    specific_heat_cp,
    thermal_conductivity_default,
    viscosity_walther,
)
from refineguard.engineering.uncertainty import InputDistribution

logger = logging.getLogger(__name__)

_DEFAULT_FUEL_PRICE_PER_GJ = 8.0
_DEFAULT_C_CLEAN = 50_000.0
_DEFAULT_DOWNTIME_H = 48.0
_DEFAULT_MARGIN_PER_H = 1_200.0
_DEFAULT_ETA_CLEAN_MEAN = 0.80
_DEFAULT_ETA_CLEAN_SD = 0.05
_DEFAULT_FURNACE_EFF = 0.85


def compute_input_hash(observed_df: pd.DataFrame, thresholds: Thresholds) -> str:
    """Compute a deterministic SHA-256 hash from observed CSV bytes + thresholds."""
    csv_bytes = observed_df.to_csv(index=False).encode("utf-8")
    thresh_bytes = json.dumps(asdict(thresholds), sort_keys=True).encode("utf-8")
    hasher = hashlib.sha256()
    hasher.update(csv_bytes)
    hasher.update(b"|")
    hasher.update(thresh_bytes)
    return hasher.hexdigest()


def _assumptions_hash() -> str:
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "configs" / "assumptions.yaml"
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(b"assumptions_unavailable").hexdigest()


def _to_utc_datetime(value: object) -> datetime:
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise ValueError(f"Timestamps in observed_df must be timezone-aware, got {value!r}")
    py_dt: datetime = ts.to_pydatetime()
    return py_dt.astimezone(UTC)


def _format_flags_series(df: pd.DataFrame) -> pd.Series:
    flag_cols = [c for c in df.columns if c.startswith("flag_")]
    if not flag_cols:
        return pd.Series("", index=df.index, dtype="object")
    rows: list[str] = []
    for idx in df.index:
        active = [c.removeprefix("flag_") for c in flag_cols if bool(df.at[idx, c])]
        rows.append(",".join(active))
    return pd.Series(rows, index=df.index, dtype="object")


def _estimate_rf_band(
    geom: ExchangerGeometry,
    validated: pd.DataFrame,
    results: pd.DataFrame,
    cp_coeffs: CpCoefficients,
    viscosity_points: ViscosityPoints,
    max_rows: int = 20,
    mc_n: int = 200,
    seed: int = 42,
) -> float:
    """Estimate calibration uncertainty band half-width on a small steady sample."""
    steady_idx = results.index[
        results["steady"].astype(bool) & results["u_act_w_m2k"].notna()
    ].to_numpy()
    if steady_idx.size == 0:
        return 5e-5

    rng = np.random.default_rng(seed)
    if steady_idx.size > max_rows:
        chosen = np.sort(rng.choice(steady_idx, size=max_rows, replace=False))
    else:
        chosen = steady_idx

    widths: list[float] = []
    for idx in chosen:
        row = validated.iloc[int(idx)]
        th_in = float(row["t_hot_in_c"])
        th_out = float(row["t_hot_out_c"])
        tc_in = float(row["t_cold_in_c"])
        tc_out = float(row["t_cold_out_c"])
        m_c = float(row["m_cold_kg_s"])
        m_h = float(row["m_hot_kg_s"])

        tc_bulk = 0.5 * (tc_in + tc_out)
        th_bulk = 0.5 * (th_in + th_out)
        try:
            rho_c = density_from_api(30.0, tc_bulk).value
            mu_c = viscosity_walther(viscosity_points, tc_bulk, rho_c).value
            cp_c = specific_heat_cp(cp_coeffs, tc_bulk).value
            cp_h = specific_heat_cp(cp_coeffs, th_bulk).value
            k_c = thermal_conductivity_default(tc_bulk).value
            op = OperatingPoint(
                m_cold=m_c,
                m_hot=m_h,
                t_hot_in=th_in,
                t_hot_out=th_out,
                t_cold_in=tc_in,
                t_cold_out=tc_out,
                cp_cold=cp_c,
                cp_hot=cp_h,
                rho_cold=rho_c,
                mu_cold_bulk=mu_c,
                mu_cold_wall=0.9 * mu_c,
                k_cold=k_c,
                mu_hot_bulk=0.002,
                mu_hot_wall=0.0018,
                k_hot=0.12,
                rho_hot=780.0,
            )
            dists = {
                "m_cold": InputDistribution("m_cold", "normal_rel", m_c, 0.01, "UNC-01"),
                "m_hot": InputDistribution("m_hot", "normal_rel", m_h, 0.01, "UNC-01"),
                "t_hot_in": InputDistribution(
                    "t_hot_in", "normal_abs", th_in, 0.5, "UNC-02", strictly_positive=False
                ),
                "t_hot_out": InputDistribution(
                    "t_hot_out", "normal_abs", th_out, 0.5, "UNC-02", strictly_positive=False
                ),
                "t_cold_in": InputDistribution(
                    "t_cold_in", "normal_abs", tc_in, 0.5, "UNC-02", strictly_positive=False
                ),
                "t_cold_out": InputDistribution(
                    "t_cold_out", "normal_abs", tc_out, 0.5, "UNC-02", strictly_positive=False
                ),
            }
            mc_res = mc_steady_point(geom, op, dists, n=mc_n, seed=seed + int(idx))
            widths.append(float(mc_res["rf_phys"]["interval_width"]))
        except (ValueError, RuntimeError):
            continue

    return 0.5 * float(np.median(widths)) if widths else 5e-5


def _build_dq_table(
    u_clean: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in: float,
    tc_in: float,
) -> tuple[np.ndarray, np.ndarray]:
    rf_grid = np.linspace(0.0, 0.01, 501, dtype=np.float64)
    dq_grid = np.empty_like(rf_grid)
    inv_u = 1.0 / u_clean
    for i, rf_val in enumerate(rf_grid):
        u_act = 1.0 / (inv_u + float(rf_val))
        dq = float(penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in).value)
        dq_grid[i] = max(0.0, dq)
    return rf_grid, dq_grid


def _rate_fn_from_table(
    a_val: float,
    b_val: float,
    r0_val: float,
    eff: float,
    price: float,
    rf_grid: np.ndarray,
    dq_grid: np.ndarray,
) -> Any:
    rf_max = float(rf_grid[-1])
    n_seg = len(rf_grid) - 1
    inv_step = n_seg / rf_max
    dq_list = dq_grid.tolist()
    factor = (3.6 / 1000.0) * (price / eff)

    def _rate(t_h: float) -> float:
        if b_val < 1e-12:
            rf = max(0.0, r0_val + a_val * t_h)
        else:
            r_inf = a_val / b_val
            rf = max(0.0, r_inf + (r0_val - r_inf) * math.exp(-b_val * t_h))
        if rf >= rf_max:
            return float(dq_list[-1] * factor)
        pos = rf * inv_step
        idx = min(n_seg - 1, int(pos))
        frac = pos - idx
        return float((dq_list[idx] + frac * (dq_list[idx + 1] - dq_list[idx])) * factor)

    return _rate


def run_analysis(
    session: Session,
    exchanger_id: str,
    observed_df: pd.DataFrame,
    geom: ExchangerGeometry,
    thresholds: Thresholds,
    cp_coeffs: CpCoefficients = DEFAULT_CP_COEFFICIENTS,
    viscosity_points: ViscosityPoints = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0)),
    cleaning_times: Sequence[pd.Timestamp] = (),
    horizon_days: int = 90,
    seed: int = 0,
) -> int:
    """Run validation, physics, reference calibration, diagnosis, forecast, and economics.

    Executes within a single database transaction and commits only upon success.
    If an exception occurs after run creation, the run status is updated to
    ``"failed"`` (inside the outer transaction) and the exception is re-raised.
    """
    if observed_df.empty:
        raise ValueError("observed_df must not be empty.")
    if "timestamp" not in observed_df.columns:
        raise ValueError("observed_df must contain a 'timestamp' column.")

    logger.info("step=validate_and_hash exchanger_id=%s", exchanger_id)
    window_start = _to_utc_datetime(observed_df["timestamp"].min())
    window_end = _to_utc_datetime(observed_df["timestamp"].max())
    thresholds_json = json.dumps(asdict(thresholds), sort_keys=True)
    input_hash = compute_input_hash(observed_df, thresholds)
    assump_hash = _assumptions_hash()

    exchanger_repo = ExchangerRepo(session)
    if exchanger_repo.get(exchanger_id) is None:
        exchanger_repo.upsert(
            ExchangerRecord(
                exchanger_id=exchanger_id,
                tag=exchanger_id,
                service="unknown",
                source="analysis_service",
                created_at=datetime.now(UTC),
                geometry_json=json.dumps(asdict(geom), sort_keys=True),
            )
        )

    run_repo = RunRepo(session)
    run_id = run_repo.create_run(
        exchanger_id=exchanger_id,
        code_version=__version__,
        thresholds_json=thresholds_json,
        assumptions_hash=assump_hash,
        input_hash=input_hash,
        data_window_start=window_start,
        data_window_end=window_end,
        mode="relative",
        kappa=None,
        status="partial",
    )

    try:
        with session.begin_nested():
            logger.info("step=validation run_id=%s", run_id)
            validated, _ = run_validation(observed_df, thresholds)

            logger.info("step=compute_series run_id=%s", run_id)
            results = compute_series(
                df=validated,
                geom=geom,
                cp_coeffs=cp_coeffs,
                viscosity_points=viscosity_points,
                rho_cold_fn=lambda t: density_from_api(30.0, t),
                thresholds=thresholds,
            )
            for col in validated.columns:
                if (
                    col.startswith("flag_")
                    or col in {"op_mode", "m_cold_kg_s", "m_hot_kg_s", "t_hot_in_c", "t_cold_in_c"}
                ):
                    results[col] = validated[col].to_numpy()

            logger.info("step=reference_calibration run_id=%s", run_id)
            candidates = candidate_windows(results, list(cleaning_times), thresholds)
            qualified = []
            window_records: list[WindowRecord] = []
            for start_ts, end_ts in candidates:
                accepted, reason = qualify_window_reason(results, start_ts, end_ts, thresholds)
                win = qualify_window(results, start_ts, end_ts, thresholds) if accepted else None
                if win is not None:
                    qualified.append(win)
                    ratio = win.ratio
                    mk_p = win.mk_p_value
                else:
                    ratio = math.nan
                    mk_p = math.nan
                window_records.append(
                    WindowRecord(
                        start=start_ts.to_pydatetime().astimezone(UTC),
                        end=end_ts.to_pydatetime().astimezone(UTC),
                        ratio=float(ratio) if math.isfinite(ratio) else 0.0,
                        mk_p_value=float(mk_p) if math.isfinite(mk_p) else 1.0,
                        accepted=accepted,
                        reason=reason,
                    )
                )

            kappa_res = calibration_factor(qualified, min_windows=thresholds.reference_min_windows)
            cal_df = calibrated_rf(results, kappa_res)
            mode = str(cal_df["rf_mode"].iloc[0])
            kappa_val = float(kappa_res.value) if kappa_res is not None else None
            reference_ok = (
                len(reference_residual_drift(qualified, kappa_res)) == 0
                if kappa_res is not None
                else True
            )

            logger.info("step=diagnosis run_id=%s", run_id)
            rf_band = _estimate_rf_band(
                geom=geom,
                validated=validated,
                results=results,
                cp_coeffs=cp_coeffs,
                viscosity_points=viscosity_points,
                seed=seed + 42,
            )
            classified = classify_series(
                cal_df,
                rf_band=rf_band,
                reference_ok=reference_ok,
                thresholds=thresholds,
            )
            classified["flags"] = _format_flags_series(classified)
            classified["rf_p5"] = classified["rf_cal_m2kw"] - rf_band
            classified["rf_p95"] = classified["rf_cal_m2kw"] + rf_band

            logger.info("step=forecast run_id=%s", run_id)
            steady_ts = classified.loc[classified["steady"].astype(bool), "timestamp"]
            if cleaning_times and not steady_ts.empty:
                after_clean = steady_ts[steady_ts >= max(cleaning_times)]
                since_ts = (
                    pd.Timestamp(after_clean.iloc[0])
                    if not after_clean.empty
                    else pd.Timestamp(steady_ts.iloc[0])
                )
            elif not steady_ts.empty:
                since_ts = pd.Timestamp(steady_ts.iloc[0])
            else:
                since_ts = pd.Timestamp(classified["timestamp"].iloc[0])

            status, _, fit, _, _ = run_forecast_with_diagnostics(
                results_with_rf=classified,
                since=since_ts,
                horizon_days=horizon_days,
                thresholds=thresholds,
                step_hours=1.0,
            )

            logger.info("step=economics run_id=%s", run_id)
            p_clean_better: float | None = None
            dj_p10: float | None = None
            dj_p50: float | None = None
            dj_p90: float | None = None
            b_star: float | None = None
            driver_name: str | None = None
            med_options: dict[str, Any] = {}
            med_dj = 0.0
            ranking_pairs: list[tuple[str, float]] = []
            option_pcts: dict[str, Any] = {}
            data_ok = reference_ok and not bool(classified["row_critical"].all())

            steady_rows = classified[classified["steady"].astype(bool)]
            if fit is not None and not steady_rows.empty:
                u_clean = float(np.nanmedian(steady_rows["u_act_w_m2k"].iloc[:50]))
                c_cold = float(np.nanmedian(steady_rows["m_cold_kg_s"])) * 2300.0
                c_hot = float(np.nanmedian(steady_rows["m_hot_kg_s"])) * 2500.0
                th_in = float(np.nanmedian(steady_rows["t_hot_in_c"]))
                tc_in = float(np.nanmedian(steady_rows["t_cold_in_c"]))
                area = float(geom.area_outside_datasheet)

                if (
                    math.isfinite(u_clean)
                    and u_clean > 0.0
                    and math.isfinite(c_cold)
                    and c_cold > 0.0
                    and math.isfinite(c_hot)
                    and c_hot > 0.0
                    and math.isfinite(th_in)
                    and math.isfinite(tc_in)
                    and th_in > tc_in
                ):
                    rf_grid, dq_grid = _build_dq_table(u_clean, area, c_cold, c_hot, th_in, tc_in)
                    t_now_h = float(
                        (
                            pd.Timestamp(steady_rows["timestamp"].iloc[-1]) - since_ts
                        ).total_seconds()
                        / 3600.0
                    )
                    r0_fit = max(0.0, float(fit.r0))
                    horizon_h = float(horizon_days) * 24.0

                    def _make_inp(draw: dict[str, float]) -> DecisionInputs:
                        b_val = draw["b_growth"]
                        eff = draw["furnace_efficiency"]
                        price = draw["fuel_price_per_gj"]
                        eta = draw["eta_clean"]
                        r_now = (
                            (fit.a / b_val) + (r0_fit - fit.a / b_val) * math.exp(-b_val * t_now_h)
                            if b_val >= 1e-12
                            else r0_fit + fit.a * t_now_h
                        )
                        r_post = max(0.0, (1.0 - eta) * max(0.0, r_now))
                        return DecisionInputs(
                            cost_rate_fn=_rate_fn_from_table(
                                fit.a, b_val, r0_fit, eff, price, rf_grid, dq_grid
                            ),
                            cost_rate_post_fn=_rate_fn_from_table(
                                fit.a, b_val, r_post, eff, price, rf_grid, dq_grid
                            ),
                            c_clean=draw["c_clean"],
                            downtime_h=draw["downtime_h"],
                            margin_per_h=draw["margin_per_h"],
                            horizon_h=horizon_h,
                            t_since_clean_now_h=max(0.0, t_now_h),
                            assumption_ids=("ECON-01", "ECON-02", "ECON-03", "ECON-07"),
                        )

                    dists = default_econ_distributions(
                        fuel_price_per_gj=_DEFAULT_FUEL_PRICE_PER_GJ,
                        c_clean=_DEFAULT_C_CLEAN,
                        downtime_h=_DEFAULT_DOWNTIME_H,
                        margin_per_h=_DEFAULT_MARGIN_PER_H,
                        eta_clean_mean=_DEFAULT_ETA_CLEAN_MEAN,
                        eta_clean_sd=_DEFAULT_ETA_CLEAN_SD,
                        b_growth_fit=fit,
                        furnace_efficiency=_DEFAULT_FURNACE_EFF,
                    )
                    try:
                        mc_draws_n = min(200, int(thresholds.mc_samples))
                        mc_out = mc_decision(_make_inp, dists, n=mc_draws_n, seed=seed)
                        p_clean_better = float(mc_out["p_clean_better"])  # type: ignore[arg-type]
                        dj_p10 = float(mc_out["delta_j_p10"])  # type: ignore[arg-type]
                        dj_p50 = float(mc_out["delta_j_p50"])  # type: ignore[arg-type]
                        dj_p90 = float(mc_out["delta_j_p90"])  # type: ignore[arg-type]

                        draws_dict: dict[str, np.ndarray] = mc_out["draws"]  # type: ignore[assignment]
                        dj_draws: np.ndarray = mc_out["delta_j_draws"]  # type: ignore[assignment]
                        ranking_pairs = spearman_ranking(draws_dict, dj_draws)
                        driver_name = top_driver(ranking_pairs)
                        raw_pcts = mc_out.get("option_percentiles")
                        if isinstance(raw_pcts, dict):
                            option_pcts = raw_pcts
                        med_draw = {k: float(np.median(v)) for k, v in draws_dict.items()}
                        med_options = evaluate_options(_make_inp(med_draw))
                        med_dj = delta_j(med_options)
                        b_star = breakeven_growth_rate(
                            lambda b_cand: _make_inp({**med_draw, "b_growth": b_cand}),
                            b_low=1e-7,
                            b_high=0.05,
                            tol=1e-6,
                            max_iter=60,
                        )
                    except RuntimeError as mc_exc:
                        logger.warning(
                            "step=economics_mc_skipped run_id=%s reason=%s",
                            run_id,
                            mc_exc,
                        )

            rec = recommend(
                options=med_options,
                delta_j_value=med_dj,
                p_clean_better=p_clean_better,
                b_star=b_star,
                b_fitted=fit.b if fit is not None else 0.0,
                forecast_state=status.state,
                data_ok=data_ok,
            )

            logger.info("step=persist run_id=%s", run_id)
            run_repo.update_run(run_id, mode=mode, kappa=kappa_val)
            result_repo = ResultRepo(session)
            result_repo.bulk_insert_steady(run_id, classified)
            result_repo.insert_reference_windows(run_id, window_records)

            ForecastRepo(session).insert(
                run_id=run_id,
                state=status.state,
                physics_model=status.physics_model,
                reasons=status.reasons,
                b_fit=fit.b if fit is not None else None,
                a_fit=fit.a if fit is not None else None,
                created_at=datetime.now(UTC),
            )
            options_summary: dict[str, dict[str, Any]] = {}
            for opt_key in ("continue", "clean_now", "clean_later"):
                opt_obj = med_options.get(opt_key)
                pcts = option_pcts.get(opt_key) if isinstance(option_pcts, dict) else None
                exp_val = (
                    float(opt_obj.expected_cost)
                    if opt_obj is not None and math.isfinite(float(opt_obj.expected_cost))
                    else None
                )
                options_summary[opt_key] = {
                    "name": opt_obj.name if opt_obj is not None else opt_key,
                    "expected_cost": exp_val,
                    "p10": float(pcts["p10"]) if isinstance(pcts, dict) else None,
                    "p90": float(pcts["p90"]) if isinstance(pcts, dict) else None,
                    "explanation": (
                        "unavailable" if exp_val is None else "evaluated over forecast horizon"
                    ),
                }

            decision_details = {
                "reasons": list(rec.reasons),
                "options": options_summary,
                "spearman_ranking": [[k, float(v)] for k, v in ranking_pairs],
                "assumption_ids": [
                    "ECON-01",
                    "ECON-02",
                    "ECON-03",
                    "ECON-04",
                    "ECON-05",
                    "ECON-06",
                    "ECON-07",
                    "ECON-08",
                ],
                "economic_inputs": {
                    "fuel_price_per_gj": _DEFAULT_FUEL_PRICE_PER_GJ,
                    "c_clean": _DEFAULT_C_CLEAN,
                    "downtime_h": _DEFAULT_DOWNTIME_H,
                    "margin_per_h": _DEFAULT_MARGIN_PER_H,
                    "furnace_efficiency": _DEFAULT_FURNACE_EFF,
                    "eta_clean_mean": _DEFAULT_ETA_CLEAN_MEAN,
                    "horizon_days": horizon_days,
                },
            }

            DecisionRepo(session).insert(
                run_id=run_id,
                p_clean_better=p_clean_better,
                delta_j_p10=dj_p10,
                delta_j_p50=dj_p50,
                delta_j_p90=dj_p90,
                b_star=b_star,
                recommendation_state=rec.state,
                recommendation_text=rec.text,
                top_driver=driver_name,
                details_json=json.dumps(decision_details),
            )
            run_repo.mark_status(run_id, "complete")

        session.commit()
        logger.info("step=complete run_id=%s", run_id)
        return run_id
    except Exception as exc:
        logger.error(
            "step=failed run_id=%s error_type=%s",
            run_id,
            type(exc).__name__,
            extra={"error_type": type(exc).__name__, "run_id": run_id},
        )
        run_repo.mark_status(run_id, "failed")
        raise


def run_analysis_for_exchanger(
    session: Session,
    exchanger_id: str,
    observed_df: pd.DataFrame,
    *,
    cleaning_times: Sequence[pd.Timestamp] = (),
    horizon_days: int = 90,
    mc_samples: int = 2000,
    seed: int = 0,
) -> int:
    """Resolve exchanger geometry from DB and execute ``run_analysis``."""
    rec = ExchangerRepo(session).get(exchanger_id)
    if rec is None:
        raise ValueError(f"Exchanger {exchanger_id!r} not found.")
    geom_dict = json.loads(rec.geometry_json)
    geom = ExchangerGeometry(**geom_dict)
    thresholds = Thresholds(mc_samples=mc_samples)
    return run_analysis(
        session=session,
        exchanger_id=exchanger_id,
        observed_df=observed_df,
        geom=geom,
        thresholds=thresholds,
        cleaning_times=cleaning_times,
        horizon_days=horizon_days,
        seed=seed,
    )


def get_steady_results_page(
    session: Session,
    exchanger_id: str,
    *,
    offset: int = 0,
    limit: int = 500,
) -> tuple[list[dict[str, object]], int] | None:
    """Return ``(items, total)`` for the latest complete run, or ``None`` if absent."""
    run = RunRepo(session).latest_complete_run(exchanger_id)
    if run is None:
        return None
    df = ResultRepo(session).read_steady(run.run_id)
    total = int(len(df))
    page = df.iloc[offset : offset + limit]
    items: list[dict[str, object]] = []
    for _, row in page.iterrows():
        rf_val = row["rf_cal_m2kw"]
        u_val = row["u_act_w_m2k"]
        bal_val = row.get("balance_error_pct")
        items.append(
            {
                "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
                "steady": bool(row["steady"]),
                "rf_cal_m2kw": float(rf_val) if pd.notna(rf_val) else None,
                "u_act_w_m2k": float(u_val) if pd.notna(u_val) else None,
                "balance_error_pct": float(bal_val) if pd.notna(bal_val) else None,
                "diagnosis_class": str(row["diagnosis_class"]),
                "flags": str(row["flags"]),
            }
        )
    return items, total


def get_reference_windows_payload(session: Session, exchanger_id: str) -> dict[str, object]:
    """Return reference-window qualification table for the latest complete run."""
    run = RunRepo(session).latest_complete_run(exchanger_id)
    if run is None:
        return {"status": "no_complete_run"}
    steady_df = ResultRepo(session).read_steady(run.run_id)
    windows = ResultRepo(session).read_reference_windows(run.run_id)
    data_window = f"{run.data_window_start.isoformat()}..{run.data_window_end.isoformat()}"
    items: list[dict[str, object]] = []
    for win in windows:
        if not steady_df.empty:
            ts = steady_df["timestamp"]
            in_win = (ts >= pd.Timestamp(win.start)) & (ts <= pd.Timestamp(win.end))
            n_steady = int((in_win & steady_df["steady"].astype(bool)).sum())
        else:
            n_steady = 0
        items.append(
            {
                "start": win.start.isoformat(),
                "end": win.end.isoformat(),
                "n_steady": n_steady,
                "ratio": {
                    "value": win.ratio,
                    "unit": "-",
                    "classification": "estimated",
                    "assumption_ids": ["REF-01"],
                    "data_window": data_window,
                },
                "mk_p_value": win.mk_p_value,
                "accepted": win.accepted,
                "reason": win.reason,
            }
        )
    return {
        "status": "complete",
        "run_id": run.run_id,
        "mode": run.mode,
        "min_windows": Thresholds().reference_min_windows,
        "data_window": data_window,
        "items": items,
    }


def get_forecast_payload(session: Session, exchanger_id: str) -> dict[str, object]:
    """Return forecast gate status and fitted parameters for the latest complete run."""
    run = RunRepo(session).latest_complete_run(exchanger_id)
    if run is None:
        return {"status": "no_complete_run"}
    fc = ForecastRepo(session).latest_for_run(run.run_id)
    data_window = f"{run.data_window_start.isoformat()}..{run.data_window_end.isoformat()}"
    return {
        "status": "complete",
        "run_id": run.run_id,
        "data_window": data_window,
        "state": fc.state if fc is not None else "suppressed",
        "physics_model": fc.physics_model if fc is not None else "none",
        "reasons": list(fc.reasons) if fc is not None else [],
        "a_fit": {
            "value": fc.a_fit if fc is not None else None,
            "unit": "m²·K/(W·h)",
            "classification": "estimated",
            "assumption_ids": ["HT-01", "REF-01"],
            "data_window": data_window,
        },
        "b_fit": {
            "value": fc.b_fit if fc is not None else None,
            "unit": "1/h",
            "classification": "estimated",
            "assumption_ids": ["HT-01", "REF-01"],
            "data_window": data_window,
        },
    }


def get_decision_payload(session: Session, exchanger_id: str) -> dict[str, object]:
    """Return full economic decision, options, sensitivity, and assumptions payload."""
    run = RunRepo(session).latest_complete_run(exchanger_id)
    if run is None:
        return {"status": "no_complete_run"}
    dec = DecisionRepo(session).latest_for_run(run.run_id)
    fc = ForecastRepo(session).latest_for_run(run.run_id)
    data_window = f"{run.data_window_start.isoformat()}..{run.data_window_end.isoformat()}"
    details: dict[str, Any] = (
        json.loads(dec.details_json)
        if dec is not None and dec.details_json
        else {}
    )
    assump_ids = list(
        details.get(
            "assumption_ids",
            [
                "ECON-01",
                "ECON-02",
                "ECON-03",
                "ECON-04",
                "ECON-05",
                "ECON-06",
                "ECON-07",
                "ECON-08",
            ],
        )
    )
    raw_inputs = dict(details.get("economic_inputs", {}))
    econ_inputs = {
        "fuel_price_per_gj": {
            "value": raw_inputs.get("fuel_price_per_gj", _DEFAULT_FUEL_PRICE_PER_GJ),
            "unit": "currency/GJ",
            "classification": "measured",
            "assumption_ids": ["ECON-03"],
            "data_window": data_window,
        },
        "c_clean": {
            "value": raw_inputs.get("c_clean", _DEFAULT_C_CLEAN),
            "unit": "currency",
            "classification": "estimated",
            "assumption_ids": ["ECON-04"],
            "data_window": data_window,
        },
        "downtime_h": {
            "value": raw_inputs.get("downtime_h", _DEFAULT_DOWNTIME_H),
            "unit": "h",
            "classification": "estimated",
            "assumption_ids": ["ECON-05"],
            "data_window": data_window,
        },
    }
    return {
        "status": "complete",
        "run_id": run.run_id,
        "data_window": data_window,
        "interval_label": "P10-P90",
        "recommendation_state": (
            dec.recommendation_state if dec is not None else "suppressed"
        ),
        "recommendation_text": dec.recommendation_text if dec is not None else "",
        "reasons": list(details.get("reasons", fc.reasons if fc is not None else [])),
        "p_clean_better": {
            "value": dec.p_clean_better if dec is not None else None,
            "unit": "-",
            "classification": "estimated",
            "assumption_ids": ["ECON-03", "ECON-07"],
            "data_window": data_window,
        },
        "delta_j_p10": {
            "value": dec.delta_j_p10 if dec is not None else None,
            "unit": "currency",
            "classification": "estimated",
            "assumption_ids": assump_ids,
            "data_window": data_window,
        },
        "delta_j_p50": {
            "value": dec.delta_j_p50 if dec is not None else None,
            "unit": "currency",
            "classification": "estimated",
            "assumption_ids": assump_ids,
            "data_window": data_window,
        },
        "delta_j_p90": {
            "value": dec.delta_j_p90 if dec is not None else None,
            "unit": "currency",
            "classification": "estimated",
            "assumption_ids": assump_ids,
            "data_window": data_window,
        },
        "b_star": {
            "value": dec.b_star if dec is not None else None,
            "unit": "1/h",
            "classification": "calculated",
            "assumption_ids": ["ECON-01", "ECON-02"],
            "data_window": data_window,
        },
        "b_fitted": {
            "value": fc.b_fit if fc is not None else None,
            "unit": "1/h",
            "classification": "estimated",
            "assumption_ids": ["HT-01", "REF-01"],
            "data_window": data_window,
        },
        "options": dict(details.get("options", {})),
        "spearman_ranking": list(details.get("spearman_ranking", [])),
        "top_driver": dec.top_driver if dec is not None else None,
        "assumption_ids": assump_ids,
        "economic_inputs": econ_inputs,
    }


def get_dashboard_payload(session: Session, exchanger_id: str) -> dict[str, object]:
    """Return UI payload for the latest complete run with explicit units & labels."""
    run_repo = RunRepo(session)
    run = run_repo.latest_complete_run(exchanger_id)
    if run is None:
        return {"status": "no_complete_run"}

    result_repo = ResultRepo(session)
    steady_df = result_repo.read_steady(run.run_id)
    windows = result_repo.read_reference_windows(run.run_id)
    forecast = ForecastRepo(session).latest_for_run(run.run_id)
    decision = DecisionRepo(session).latest_for_run(run.run_id)

    n_accepted_windows = sum(1 for w in windows if w.accepted)
    n_rows = int(len(steady_df))
    n_steady_rows = int(steady_df["steady"].sum()) if not steady_df.empty else 0
    n_critical_rows = int(steady_df["row_critical"].sum()) if not steady_df.empty else 0

    diag_counts: dict[str, dict[str, object]] = {}
    if not steady_df.empty:
        for cls_name, cnt in steady_df["diagnosis_class"].value_counts().items():
            diag_counts[str(cls_name)] = {
                "value": int(cnt),
                "unit": "rows",
                "classification": "diagnosed",
            }

    return {
        "status": "complete",
        "run_id": run.run_id,
        "mode": run.mode,
        "kappa": {
            "value": run.kappa,
            "unit": "-",
            "classification": "estimated" if run.kappa is not None else "diagnosed",
            "assumption_ids": ["REF-01"],
            "n_windows": {
                "value": n_accepted_windows,
                "unit": "windows",
                "classification": "diagnosed",
            },
        },
        "rf_series": {
            "timestamps": [ts.isoformat() for ts in steady_df["timestamp"]]
            if not steady_df.empty
            else [],
            "rf_cal_m2kw": {
                "values": steady_df["rf_cal_m2kw"].tolist() if not steady_df.empty else [],
                "unit": "m2*K/W",
                "classification": "calculated",
            },
            "u_act_w_m2k": {
                "values": steady_df["u_act_w_m2k"].tolist() if not steady_df.empty else [],
                "unit": "W/(m2*K)",
                "classification": "calculated",
            },
            "u_clean_cal_w_m2k": {
                "values": steady_df["u_clean_cal_w_m2k"].tolist()
                if not steady_df.empty
                else [],
                "unit": "W/(m2*K)",
                "classification": "calculated",
            },
            "rf_p5": {
                "values": steady_df["rf_p5"].tolist() if not steady_df.empty else [],
                "unit": "m2*K/W",
                "classification": "estimated",
            },
            "rf_p95": {
                "values": steady_df["rf_p95"].tolist() if not steady_df.empty else [],
                "unit": "m2*K/W",
                "classification": "estimated",
            },
            "steady": steady_df["steady"].tolist() if not steady_df.empty else [],
            "diagnosis_class": {
                "values": steady_df["diagnosis_class"].tolist() if not steady_df.empty else [],
                "classification": "diagnosed",
            },
        },
        "forecast": {
            "state": forecast.state if forecast is not None else "suppressed",
            "physics_model": forecast.physics_model if forecast is not None else "none",
            "reasons": list(forecast.reasons) if forecast is not None else [],
            "b_fit": {
                "value": forecast.b_fit if forecast is not None else None,
                "unit": "1/h",
                "classification": "predicted",
            },
            "a_fit": {
                "value": forecast.a_fit if forecast is not None else None,
                "unit": "m2*K/(W*h)",
                "classification": "predicted",
            },
        },
        "decision": {
            "p_clean_better": {
                "value": decision.p_clean_better if decision is not None else None,
                "unit": "-",
                "classification": "estimated",
            },
            "delta_j_p10": {
                "value": decision.delta_j_p10 if decision is not None else None,
                "unit": "currency",
                "classification": "estimated",
            },
            "delta_j_p50": {
                "value": decision.delta_j_p50 if decision is not None else None,
                "unit": "currency",
                "classification": "estimated",
            },
            "delta_j_p90": {
                "value": decision.delta_j_p90 if decision is not None else None,
                "unit": "currency",
                "classification": "estimated",
            },
            "b_star": {
                "value": decision.b_star if decision is not None else None,
                "unit": "1/h",
                "classification": "estimated",
            },
            "interval_label": "P10-P90",
            "recommendation_state": (
                decision.recommendation_state if decision is not None else "suppressed"
            ),
            "recommendation_text": (
                decision.recommendation_text if decision is not None else ""
            ),
            "top_driver": decision.top_driver if decision is not None else None,
        },
        "data_window": {
            "start": run.data_window_start.isoformat(),
            "end": run.data_window_end.isoformat(),
            "n_rows": {"value": n_rows, "unit": "rows", "classification": "measured"},
            "n_steady_rows": {
                "value": n_steady_rows,
                "unit": "rows",
                "classification": "diagnosed",
            },
        },
        "flags_summary": {
            "n_critical_rows": {
                "value": n_critical_rows,
                "unit": "rows",
                "classification": "diagnosed",
            },
            "diagnosis_counts": diag_counts,
        },
    }
