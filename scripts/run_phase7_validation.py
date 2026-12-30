"""End-to-end Phase 7 economics validation runner.

Writes Stage A analysis outputs (JSON) to
``data/sample/validation_outputs/phase7_<scenario>.json`` and prints their
SHA-256 hashes BEFORE reading any ground-truth Parquet file inside
``evaluate_against_truth``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from refineguard.analysis.forecast_run import run_forecast_with_diagnostics
from refineguard.analysis.reference import (
    calibrated_rf,
    calibration_factor,
    candidate_windows,
    mann_kendall_test,
    qualify_window,
)
from refineguard.analysis.series import compute_series
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.economics.decision import (
    DecisionInputs,
    breakeven_growth_rate,
    delta_j,
    evaluate_options,
    recommend,
)
from refineguard.economics.montecarlo_econ import default_econ_distributions, mc_decision
from refineguard.economics.penalty import furnace_fuel_penalty, penalty_rate_kw
from refineguard.economics.sensitivity import spearman_ranking, top_driver
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.forecasting.kern_seaton import KernSeatonFit
from refineguard.synthetic.scenarios import (
    apply_sensor_overrides,
    build_inputs,
    load_scenario,
)
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))
_SCENARIO_NAMES: tuple[str, ...] = (
    "normal_operation",
    "gradual_fouling",
    "cleaning_partial",
    "sensor_drift_no_fouling",
)
_FORBIDDEN_WORDS: tuple[str, ...] = ("shutdown", "must clean", "schedule")
_N_DRAWS: int = 2000
_MC_SEED: int = 0
_HORIZON_H: float = 720.0
_FUEL_PRICE_PER_GJ: float = 8.0
_C_CLEAN: float = 50000.0
_DOWNTIME_H: float = 48.0
_MARGIN_PER_H: float = 1200.0
_FURNACE_EFF: float = 0.85


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_worked_example() -> dict[str, Any]:
    """Reproduce the docs/economics_worked_example.md calculation independently."""
    area = 80.0
    c_cold = 40_000.0
    c_hot = 50_000.0
    th_in, tc_in = 300.0, 150.0
    u_clean, u_act = 500.0, 400.0
    eff, price = 0.85, 10.0

    c_min = min(c_cold, c_hot)
    cr = c_min / max(c_cold, c_hot)
    s = math.sqrt(1.0 + cr * cr)

    def _eps(u_val: float) -> float:
        ntu_v = u_val * area / c_min
        e_term = math.exp(-ntu_v * s)
        return 2.0 / (1.0 + cr + s * (1.0 + e_term) / (1.0 - e_term))

    tc_clean_ref = tc_in + _eps(u_clean) * c_min * (th_in - tc_in) / c_cold
    tc_act_ref = tc_in + _eps(u_act) * c_min * (th_in - tc_in) / c_cold
    dq_kw_ref = c_cold * (tc_clean_ref - tc_act_ref) / 1000.0
    cost_ref = (dq_kw_ref / eff) * 3.6 / 1000.0 * price

    dq_res = penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in)
    cost_res = furnace_fuel_penalty(dq_res.value, eff, price)

    rel_err_dq = abs(dq_res.value - dq_kw_ref) / abs(dq_kw_ref)
    rel_err_cost = abs(cost_res.value - cost_ref) / abs(cost_ref)
    max_rel_err = max(rel_err_dq, rel_err_cost)
    return {
        "dq_kw_code": float(dq_res.value),
        "dq_kw_ref": float(dq_kw_ref),
        "cost_per_h_code": float(cost_res.value),
        "cost_per_h_ref": float(cost_ref),
        "max_rel_error": float(max_rel_err),
        "passed": max_rel_err <= 0.01,
    }


def _build_dq_lookup(
    u_clean: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in: float,
    tc_in: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute a 1-D penalty_rate_kw(R_f) table on [0, 0.01] m2*K/W."""
    rf_grid = np.linspace(0.0, 0.01, 2001, dtype=np.float64)
    dq_grid = np.empty_like(rf_grid)
    inv_u = 1.0 / u_clean
    for i, rf_val in enumerate(rf_grid):
        u_act = 1.0 / (inv_u + float(rf_val))
        dq_val = float(penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in).value)
        dq_grid[i] = max(0.0, dq_val)
    return rf_grid, dq_grid


def _make_cost_rate_fn(
    a_val: float,
    b_val: float,
    r0_val: float,
    eff: float,
    price: float,
    rf_grid: np.ndarray,
    dq_grid: np.ndarray,
    u_clean: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in: float,
    tc_in: float,
) -> Any:
    """Create a fast t -> currency/h callable matching penalty_rate_kw + furnace_fuel_penalty."""
    rf_max = float(rf_grid[-1])
    n_seg = len(rf_grid) - 1
    inv_step = n_seg / rf_max
    dq_list = dq_grid.tolist()
    factor = (3.6 / 1000.0) * (price / eff)

    if b_val < 1e-12:

        def _rate_linear(t_h: float) -> float:
            rf = max(0.0, r0_val + a_val * t_h)
            if rf >= rf_max:
                u_act = 1.0 / (1.0 / u_clean + rf)
                dq = max(
                    0.0,
                    float(penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in).value),
                )
                return dq * factor
            pos = rf * inv_step
            idx = int(pos)
            frac = pos - idx
            dq = dq_list[idx] + frac * (dq_list[idx + 1] - dq_list[idx])
            return dq * factor

        return _rate_linear

    r_inf = a_val / b_val
    diff = r0_val - r_inf

    def _rate_exp(t_h: float) -> float:
        rf = max(0.0, r_inf + diff * math.exp(-b_val * t_h))
        if rf >= rf_max:
            u_act = 1.0 / (1.0 / u_clean + rf)
            dq = max(
                0.0,
                float(penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in).value),
            )
            return dq * factor
        pos = rf * inv_step
        idx = int(pos)
        frac = pos - idx
        dq = dq_list[idx] + frac * (dq_list[idx + 1] - dq_list[idx])
        return dq * factor

    return _rate_exp


def _estimate_eta_from_rf(cal_df: pd.DataFrame) -> float:
    """Estimate cleaning fraction from steady R_f step without reading truth."""
    valid = cal_df[["timestamp", "rf_cal_m2kw"]].dropna().sort_values("timestamp")
    win = 168
    if len(valid) < 2 * win:
        return 0.80
    rf = valid["rf_cal_m2kw"].to_numpy(dtype=float)
    best_drop = 0.0
    best_pre = math.nan
    best_post = math.nan
    for idx in range(win, len(rf) - win, 6):
        pre = float(np.median(rf[idx - win : idx]))
        post = float(np.median(rf[idx : idx + win]))
        if pre - post > best_drop:
            best_drop = pre - post
            best_pre = pre
            best_post = post
    if best_drop <= 0.0 or abs(best_pre) <= 1e-12:
        return 0.80
    eta = (best_pre - best_post) / abs(best_pre)
    if 0.05 < eta < 0.95:
        return float(eta)
    return 0.80


def _make_builder(
    fit_a: float,
    fit_r0: float,
    t_now_h: float,
    rf_grid: np.ndarray,
    dq_grid: np.ndarray,
    u_clean: float,
    area: float,
    c_cold: float,
    c_hot: float,
    th_in: float,
    tc_in: float,
) -> Any:
    def _builder(draw: dict[str, float]) -> DecisionInputs:
        b_val = draw["b_growth"]
        eff = draw["furnace_efficiency"]
        price = draw["fuel_price_per_gj"]
        eta = draw["eta_clean"]
        r_now = (
            (fit_a / b_val) + (fit_r0 - fit_a / b_val) * math.exp(-b_val * t_now_h)
            if b_val >= 1e-12
            else fit_r0 + fit_a * t_now_h
        )
        r_post = max(0.0, (1.0 - eta) * max(0.0, r_now))
        return DecisionInputs(
            cost_rate_fn=_make_cost_rate_fn(
                fit_a,
                b_val,
                fit_r0,
                eff,
                price,
                rf_grid,
                dq_grid,
                u_clean,
                area,
                c_cold,
                c_hot,
                th_in,
                tc_in,
            ),
            cost_rate_post_fn=_make_cost_rate_fn(
                fit_a,
                b_val,
                r_post,
                eff,
                price,
                rf_grid,
                dq_grid,
                u_clean,
                area,
                c_cold,
                c_hot,
                th_in,
                tc_in,
            ),
            c_clean=draw["c_clean"],
            downtime_h=draw["downtime_h"],
            margin_per_h=draw["margin_per_h"],
            horizon_h=_HORIZON_H,
            t_since_clean_now_h=t_now_h,
            assumption_ids=("ECON-01", "ECON-02", "ECON-03", "ECON-07"),
        )

    return _builder


def _decision_sign_from_state(rec_state: str) -> str:
    if rec_state == "candidate_for_review":
        return "favor_clean"
    if rec_state == "cleaning_not_supported":
        return "favor_continue"
    return "no_decision_sign"


def evaluate_against_truth(
    scenario_name: str,
    analysis_payload: dict[str, Any],
    operating_ctx: dict[str, float] | None,
    truth_path: Path,
) -> dict[str, Any]:
    """Read ground-truth Parquet strictly AFTER Stage A analysis outputs are written & hashed."""
    if not analysis_payload.get("applicable", False) or operating_ctx is None:
        return {
            "truth_comparison": "not applicable: no fouling growth to decide on",
            "agreement": "not applicable",
        }

    table = pq.read_table(truth_path)
    meta = table.schema.metadata or {}
    truth_params_raw = meta.get(b"truth_params_json")
    truth_params: dict[str, float] = (
        json.loads(truth_params_raw.decode("utf-8")) if truth_params_raw else {}
    )
    a_true = float(truth_params["a_true"])
    b_true = float(truth_params["b_true"])
    eta_true = float(truth_params["eta_clean_mean"])

    u_clean = operating_ctx["u_clean"]
    area = operating_ctx["area"]
    c_cold = operating_ctx["c_cold"]
    c_hot = operating_ctx["c_hot"]
    th_in = operating_ctx["th_in"]
    tc_in = operating_ctx["tc_in"]
    t_now_h = operating_ctx["t_now_h"]

    rf_grid, dq_grid = _build_dq_lookup(u_clean, area, c_cold, c_hot, th_in, tc_in)
    r_now_true = (a_true / b_true) * (1.0 - math.exp(-b_true * t_now_h)) if b_true > 0 else 0.0
    r_post_true = (1.0 - eta_true) * r_now_true

    inp_truth = DecisionInputs(
        cost_rate_fn=_make_cost_rate_fn(
            a_true,
            b_true,
            0.0,
            _FURNACE_EFF,
            _FUEL_PRICE_PER_GJ,
            rf_grid,
            dq_grid,
            u_clean,
            area,
            c_cold,
            c_hot,
            th_in,
            tc_in,
        ),
        cost_rate_post_fn=_make_cost_rate_fn(
            a_true,
            b_true,
            r_post_true,
            _FURNACE_EFF,
            _FUEL_PRICE_PER_GJ,
            rf_grid,
            dq_grid,
            u_clean,
            area,
            c_cold,
            c_hot,
            th_in,
            tc_in,
        ),
        c_clean=_C_CLEAN,
        downtime_h=_DOWNTIME_H,
        margin_per_h=_MARGIN_PER_H,
        horizon_h=_HORIZON_H,
        t_since_clean_now_h=t_now_h,
        assumption_ids=("ECON-01", "ECON-02"),
    )
    dj_truth = delta_j(evaluate_options(inp_truth))
    truth_sign = "favor_clean" if dj_truth < 0.0 else "favor_continue"

    code_state = str(analysis_payload["recommendation"]["state"])
    code_sign = _decision_sign_from_state(code_state)
    ungated_state = str(analysis_payload["ungated_recommendation"]["state"])
    ungated_sign = _decision_sign_from_state(ungated_state)

    agreement = "agreement" if code_sign == truth_sign else "disagreement"
    ungated_agreement = "agreement" if ungated_sign == truth_sign else "disagreement"

    return {
        "a_true": a_true,
        "b_true": b_true,
        "eta_true": eta_true,
        "delta_j_truth": float(dj_truth),
        "truth_sign": truth_sign,
        "code_recommendation_state": code_state,
        "code_sign": code_sign,
        "agreement": agreement,
        "ungated_recommendation_state": ungated_state,
        "ungated_agreement": ungated_agreement,
    }


def _has_forbidden_words(text: str) -> bool:
    lowered = text.lower()
    return any(w in lowered for w in _FORBIDDEN_WORDS)


def main() -> int:
    """Run Phase 7 economics validation across all four synthetic scenarios."""
    repo_root = Path(__file__).resolve().parents[1]
    geom = load_exchanger(repo_root / "configs" / "exchangers" / "E-101A.yaml")
    thresholds = Thresholds()

    out_dir = repo_root / "data" / "sample" / "validation_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_val_dir = repo_root / "docs" / "validation"
    docs_val_dir.mkdir(parents=True, exist_ok=True)

    worked_example_check = _check_worked_example()
    print(
        f"[worked_example] max_rel_error={worked_example_check['max_rel_error']:.3e} "
        f"passed={worked_example_check['passed']}"
    )

    stage_a_payloads: dict[str, dict[str, Any]] = {}
    operating_contexts: dict[str, dict[str, float] | None] = {}

    for name in _SCENARIO_NAMES:
        scen_path = repo_root / "configs" / "scenarios" / f"{name}.yaml"
        scenario = load_scenario(scen_path)
        inputs = build_inputs(scenario)
        truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
        specs = apply_sensor_overrides(default_sensor_specs(), scenario.sensors)
        observed = apply_sensors(truth, inputs, specs, seed=scenario.seed)

        validated, _ = run_validation(observed, thresholds)
        results = compute_series(
            df=validated,
            geom=geom,
            cp_coeffs=DEFAULT_CP_COEFFICIENTS,
            viscosity_points=_VISC_POINTS,
            rho_cold_fn=lambda t: density_from_api(30.0, t),
            thresholds=thresholds,
        )
        for col in ("m_cold_kg_s", "m_hot_kg_s", "t_hot_in_c", "t_cold_in_c"):
            results[col] = validated[col].to_numpy()

        t0 = pd.Timestamp("2026-01-01T00:00:00Z")
        cleaning_times = [t0 + pd.Timedelta(days=d) for d in scenario.cleaning_days]
        candidates = candidate_windows(results, cleaning_times, thresholds)
        qualified = [
            w
            for start, end in candidates
            if (w := qualify_window(results, start, end, thresholds)) is not None
        ]
        kappa_res = calibration_factor(qualified, min_windows=thresholds.reference_min_windows)
        cal_df = calibrated_rf(results, kappa_res)

        steady_df = cal_df[cal_df["steady"].astype(bool)]
        rf_steady = steady_df["rf_cal_m2kw"].dropna()
        s_stat, _, mk_p = mann_kendall_test(rf_steady.to_numpy(dtype=float))

        if name in {"normal_operation", "sensor_drift_no_fouling"} and (
            mk_p >= 0.05 or s_stat <= 0.0
        ):
            payload: dict[str, Any] = {
                "scenario": name,
                "applicable": False,
                "status_note": "not applicable: no fouling growth to decide on",
                "mk_s_stat": float(s_stat),
                "mk_p_value": float(mk_p),
                "forbidden_words_found": False,
            }
            out_path = out_dir / f"phase7_{name}.json"
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            sha = _sha256_file(out_path)
            payload["analysis_sha256"] = sha
            print(f"[{name}] wrote {out_path} sha256={sha}")
            stage_a_payloads[name] = payload
            operating_contexts[name] = None
            continue

        since_ts = pd.Timestamp(steady_df["timestamp"].iloc[0])
        last_ts = pd.Timestamp(steady_df["timestamp"].iloc[-1])
        t_now_h = float((last_ts - since_ts).total_seconds() / 3600.0)

        status, _, fit, _, _ = run_forecast_with_diagnostics(
            results_with_rf=cal_df,
            since=since_ts,
            horizon_days=30,
            thresholds=thresholds,
            step_hours=1.0,
        )
        assert fit is not None

        u_clean = float(np.nanmedian(steady_df["u_act_w_m2k"].iloc[:50]))
        c_cold = float(np.nanmedian(steady_df["m_cold_kg_s"])) * 2300.0
        c_hot = float(np.nanmedian(steady_df["m_hot_kg_s"])) * 2500.0
        th_in = float(np.nanmedian(steady_df["t_hot_in_c"]))
        tc_in = float(np.nanmedian(steady_df["t_cold_in_c"]))
        area = float(geom.area_outside_datasheet)
        eta_est = _estimate_eta_from_rf(cal_df) if name == "cleaning_partial" else 0.80

        rf_grid, dq_grid = _build_dq_lookup(u_clean, area, c_cold, c_hot, th_in, tc_in)
        r0_fit = max(0.0, float(fit.r0))

        builder = _make_builder(
            fit.a,
            r0_fit,
            t_now_h,
            rf_grid,
            dq_grid,
            u_clean,
            area,
            c_cold,
            c_hot,
            th_in,
            tc_in,
        )
        dists_raw = default_econ_distributions(
            fuel_price_per_gj=_FUEL_PRICE_PER_GJ,
            c_clean=_C_CLEAN,
            downtime_h=_DOWNTIME_H,
            margin_per_h=_MARGIN_PER_H,
            eta_clean_mean=eta_est,
            eta_clean_sd=0.05,
            b_growth_fit=fit,
            furnace_efficiency=_FURNACE_EFF,
        )

        raw_mc_failed = False
        raw_mc_error = ""
        raw_invalid_fraction: float | None = None
        try:
            mc_out = mc_decision(builder, dists_raw, n=_N_DRAWS, seed=_MC_SEED)
            raw_invalid_fraction = 0.0
        except RuntimeError as exc:
            raw_mc_failed = True
            raw_mc_error = str(exc)
            m = re.search(r"fraction ([0-9.]+)%", raw_mc_error)
            raw_invalid_fraction = float(m.group(1)) / 100.0 if m else None
            diag_cov = np.array(
                [[(0.05 * max(fit.a, 1e-12)) ** 2, 0.0], [0.0, (0.05 * max(fit.b, 1e-12)) ** 2]],
                dtype=np.float64,
            )
            diag_fit = KernSeatonFit(
                a=fit.a,
                b=fit.b,
                r0=r0_fit,
                rss=fit.rss,
                n=fit.n,
                cov=diag_cov,
                converged=fit.converged,
                message=fit.message,
            )
            dists_diag = default_econ_distributions(
                fuel_price_per_gj=_FUEL_PRICE_PER_GJ,
                c_clean=_C_CLEAN,
                downtime_h=_DOWNTIME_H,
                margin_per_h=_MARGIN_PER_H,
                eta_clean_mean=eta_est,
                eta_clean_sd=0.05,
                b_growth_fit=diag_fit,
                furnace_efficiency=_FURNACE_EFF,
            )
            mc_out = mc_decision(builder, dists_diag, n=_N_DRAWS, seed=_MC_SEED)

        draws_dict: dict[str, np.ndarray] = mc_out["draws"]  # type: ignore[assignment]
        dj_draws: np.ndarray = mc_out["delta_j_draws"]  # type: ignore[assignment]
        ranking = spearman_ranking(draws_dict, dj_draws)
        driver = top_driver(ranking)

        # Breakeven growth rate evaluated at median draw only
        med_draw = {k: float(np.median(v)) for k, v in draws_dict.items()}
        b_star = breakeven_growth_rate(
            lambda b_cand, _b=builder, _m=med_draw: _b({**_m, "b_growth": b_cand}),
            b_low=1e-7,
            b_high=0.05,
            tol=1e-6,
            max_iter=60,
        )
        med_options = evaluate_options(builder(med_draw))
        med_dj = delta_j(med_options)
        p_clean = float(mc_out["p_clean_better"])  # type: ignore[arg-type]

        data_ok = True
        rec = recommend(
            options=med_options,
            delta_j_value=med_dj,
            p_clean_better=p_clean,
            b_star=b_star,
            b_fitted=fit.b,
            forecast_state=status.state,
            data_ok=data_ok,
        )
        rec_ungated = recommend(
            options=med_options,
            delta_j_value=med_dj,
            p_clean_better=p_clean,
            b_star=b_star,
            b_fitted=fit.b,
            forecast_state="supported",
            data_ok=True,
        )
        forbidden = _has_forbidden_words(rec.state) or _has_forbidden_words(rec.text) or (
            _has_forbidden_words(rec_ungated.state) or _has_forbidden_words(rec_ungated.text)
        )

        payload = {
            "scenario": name,
            "applicable": True,
            "seed": scenario.seed,
            "n_draws": _N_DRAWS,
            "mc_seed": _MC_SEED,
            "interval_label": mc_out["interval_label"],
            "forecast_gate_state": status.state,
            "forecast_gate_reasons": list(status.reasons),
            "a_fit": fit.a,
            "b_fit": fit.b,
            "eta_est_used": eta_est,
            "raw_mc_failed": raw_mc_failed,
            "raw_mc_error": raw_mc_error,
            "raw_invalid_growth_fraction": raw_invalid_fraction,
            "p_clean_better": p_clean,
            "delta_j_p10": mc_out["delta_j_p10"],
            "delta_j_p50": mc_out["delta_j_p50"],
            "delta_j_p90": mc_out["delta_j_p90"],
            "b_star": b_star,
            "top_driver": driver,
            "spearman_ranking": [[k, float(v)] for k, v in ranking],
            "recommendation": {
                "state": rec.state,
                "text": rec.text,
                "reasons": list(rec.reasons),
            },
            "ungated_recommendation": {
                "state": rec_ungated.state,
                "text": rec_ungated.text,
                "reasons": list(rec_ungated.reasons),
            },
            "forbidden_words_found": forbidden,
        }

        out_path = out_dir / f"phase7_{name}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sha = _sha256_file(out_path)
        payload["analysis_sha256"] = sha
        print(f"[{name}] wrote {out_path} sha256={sha}")

        stage_a_payloads[name] = payload
        operating_contexts[name] = {
            "u_clean": u_clean,
            "area": area,
            "c_cold": c_cold,
            "c_hot": c_hot,
            "th_in": th_in,
            "tc_in": tc_in,
            "t_now_h": t_now_h,
        }

    # Stage B: Read data/ground_truth/ strictly AFTER Stage A files are written & hashed
    scenarios_results: dict[str, Any] = {}
    for name in _SCENARIO_NAMES:
        truth_path = repo_root / "data" / "ground_truth" / f"{name}_truth.parquet"
        eval_res = evaluate_against_truth(
            name,
            stage_a_payloads[name],
            operating_contexts[name],
            truth_path,
        )
        scenarios_results[name] = {**stage_a_payloads[name], "truth_eval": eval_res}

    # Pre-registered criteria evaluation
    any_forbidden = any(
        bool(scenarios_results[n].get("forbidden_words_found", False)) for n in _SCENARIO_NAMES
    )
    grad_eval = scenarios_results["gradual_fouling"]["truth_eval"]
    clean_eval = scenarios_results["cleaning_partial"]["truth_eval"]
    any_agreement = grad_eval.get("agreement") == "agreement" or (
        clean_eval.get("agreement") == "agreement"
    )
    max_invalid = max(
        [
            float(scenarios_results[n]["raw_invalid_growth_fraction"])
            for n in ("gradual_fouling", "cleaning_partial")
            if scenarios_results[n].get("raw_invalid_growth_fraction") is not None
        ]
        or [1.0]
    )
    any_raw_mc_failed = any(
        bool(scenarios_results[n].get("raw_mc_failed", False))
        for n in ("gradual_fouling", "cleaning_partial")
    )

    criteria_results = [
        {
            "criterion": "Worked example reproduction within 1 %",
            "actual": f"max_rel_error={worked_example_check['max_rel_error']:.3e}",
            "threshold": "<= 0.01",
            "status": "pass" if worked_example_check["passed"] else "fail",
        },
        {
            "criterion": "Recommendation state never contains forbidden words",
            "actual": f"forbidden_words_found={any_forbidden}",
            "threshold": "False across all scenarios",
            "status": "pass" if not any_forbidden else "fail",
        },
        {
            "criterion": "Truth decision sign agrees with recommendation state for >= 1 scenario",
            "actual": (
                f"gradual_fouling={grad_eval.get('agreement')} "
                f"(code={grad_eval.get('code_recommendation_state')}, "
                f"truth={grad_eval.get('truth_sign')}); "
                f"cleaning_partial={clean_eval.get('agreement')} "
                f"(code={clean_eval.get('code_recommendation_state')}, "
                f"truth={clean_eval.get('truth_sign')})"
            ),
            "threshold": ">= 1 agreement",
            "status": "pass" if any_agreement else "fail",
        },
        {
            "criterion": "Monte Carlo invalid fraction for b sampling <= 5 %",
            "actual": (
                f"max_invalid_fraction={max_invalid:.3%}, raw_mc_failed={any_raw_mc_failed}"
            ),
            "threshold": "<= 5.0%",
            "status": "pass" if (not any_raw_mc_failed and max_invalid <= 0.05) else "fail",
        },
    ]

    summary = {
        "worked_example": worked_example_check,
        "criteria": criteria_results,
        "scenarios": scenarios_results,
    }
    results_path = docs_val_dir / "phase7_results.json"
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
