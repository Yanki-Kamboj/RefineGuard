"""End-to-end Phase 6 forecasting validation runner.

Writes analysis outputs (JSON) and prints their SHA-256 hashes BEFORE reading
any ground-truth Parquet file inside ``evaluate_against_truth``.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    qualify_window,
)
from refineguard.analysis.series import compute_series
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.forecasting.kern_seaton import kern_seaton_forecast_interval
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
_WINDOW_HOURS: int = 168  # 7 days for rolling-median cleaning-step detector


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_cleaning_from_rf_step(cal_df: pd.DataFrame) -> dict[str, Any]:
    """Detect the largest negative R_f step in the analysis output (no truth used).

    Uses a 7-day rolling median before vs after each timestamp and reports the
    maximum fractional drop ``(rf_pre - rf_post) / rf_pre``.
    """
    valid = cal_df[["timestamp", "rf_cal_m2kw"]].dropna().sort_values("timestamp")
    if len(valid) < 2 * _WINDOW_HOURS:
        return {"detected": False, "detected_day": None, "eta_est": None, "reason": "too short"}

    rf = valid["rf_cal_m2kw"].to_numpy(dtype=float)
    ts = pd.to_datetime(valid["timestamp"], utc=True)
    t0 = ts.iloc[0]

    best_drop = 0.0
    best_idx: int | None = None
    best_pre = math.nan
    best_post = math.nan

    for idx in range(_WINDOW_HOURS, len(rf) - _WINDOW_HOURS, 6):
        pre = float(np.median(rf[idx - _WINDOW_HOURS : idx]))
        post = float(np.median(rf[idx : idx + _WINDOW_HOURS]))
        drop = pre - post
        if drop > best_drop:
            best_drop = drop
            best_idx = idx
            best_pre = pre
            best_post = post

    if best_idx is None or best_drop <= 0.0:
        return {"detected": False, "detected_day": None, "eta_est": None, "reason": "no drop"}

    detected_day = float((ts.iloc[best_idx] - t0).total_seconds() / 86400.0)
    # Use shift relative to pre-clean level; eta_est is unclipped if pre-clean <= 0
    eta_est = (best_pre - best_post) / abs(best_pre) if abs(best_pre) > 1e-12 else math.nan
    return {
        "detected": True,
        "detected_day": detected_day,
        "rf_pre": best_pre,
        "rf_post": best_post,
        "drop_m2kw": best_drop,
        "eta_est": eta_est if math.isfinite(eta_est) else None,
    }


def evaluate_against_truth(
    scenario_name: str,
    analysis_payload: dict[str, Any],
    cal_df: pd.DataFrame,
    fit_obj: Any,
    truth_path: Path,
) -> dict[str, Any]:
    """Read ground-truth Parquet ONLY after analysis outputs are written & hashed."""
    table = pq.read_table(truth_path)
    meta = table.schema.metadata or {}
    truth_params_raw = meta.get(b"truth_params_json")
    truth_params: dict[str, float] = (
        json.loads(truth_params_raw.decode("utf-8")) if truth_params_raw else {}
    )
    truth_df = table.to_pandas()

    criteria: list[dict[str, object]] = []
    eval_metrics: dict[str, Any] = {"truth_params_loaded": bool(truth_params)}

    if scenario_name == "gradual_fouling":
        b_true = float(truth_params["b_true"])
        b_fit = analysis_payload["b_fit"]
        rel_err_b = (
            abs(b_fit - b_true) / abs(b_true)
            if (b_fit is not None and b_true != 0.0)
            else math.nan
        )
        eval_metrics["b_true"] = b_true
        eval_metrics["rel_error_b"] = rel_err_b if math.isfinite(rel_err_b) else None
        criteria.append(
            {
                "criterion": "recovered b within 30% of b_true",
                "actual": f"b_fit={b_fit:.3e}, b_true={b_true:.3e}, rel_err={rel_err_b:.3f}"
                if b_fit is not None
                else "no fit",
                "threshold": "<= 0.30 relative error",
                "status": "pass" if (math.isfinite(rel_err_b) and rel_err_b <= 0.30) else "fail",
            }
        )

        # Steady-point interval coverage against truth rf_true
        steady_mask = cal_df["steady"].astype(bool).to_numpy()
        if fit_obj is not None and bool(steady_mask.any()):
            t0_ts = pd.to_datetime(cal_df.loc[steady_mask, "timestamp"].iloc[0], utc=True)
            t_steady = (
                pd.to_datetime(cal_df.loc[steady_mask, "timestamp"], utc=True) - t0_ts
            ).dt.total_seconds().to_numpy(dtype=float) / 3600.0
            _, lo, hi = kern_seaton_forecast_interval(fit_obj, t_steady)
            rf_true_steady = truth_df.loc[steady_mask, "rf_true"].to_numpy(dtype=float)
            cov = float(np.mean((rf_true_steady >= lo) & (rf_true_steady <= hi)))
        else:
            cov = math.nan
        eval_metrics["interval_coverage_vs_truth"] = cov if math.isfinite(cov) else None
        criteria.append(
            {
                "criterion": "P5-P95 of R_f trend contains truth at >= 80% of steady points",
                "actual": f"{cov:.3f}" if math.isfinite(cov) else "nan",
                "threshold": ">= 0.80",
                "status": "pass" if (math.isfinite(cov) and cov >= 0.80) else "fail",
            }
        )

    elif scenario_name == "cleaning_partial":
        eta_true = float(truth_params["eta_clean_mean"])
        rf_true = truth_df["rf_true"].to_numpy(dtype=float)
        diffs = np.diff(rf_true)
        clean_idx = int(np.argmin(diffs)) + 1
        true_clean_day = float(clean_idx) / 24.0

        det = analysis_payload["cleaning_detection"]
        det_day = det.get("detected_day")
        eta_est = det.get("eta_est")

        day_err = abs(float(det_day) - true_clean_day) if det_day is not None else math.nan
        eta_err = abs(float(eta_est) - eta_true) if eta_est is not None else math.nan

        eval_metrics["true_clean_day"] = true_clean_day
        eval_metrics["detected_day"] = det_day
        eval_metrics["detection_day_error"] = day_err if math.isfinite(day_err) else None
        eval_metrics["eta_true"] = eta_true
        eval_metrics["eta_est"] = eta_est
        eval_metrics["eta_abs_error"] = eta_err if math.isfinite(eta_err) else None

        criteria.append(
            {
                "criterion": "cleaning event detected within 2 days",
                "actual": (
                    f"detected_day={det_day}, true_day={true_clean_day:.1f}, "
                    f"err={day_err:.2f}d"
                )
                if math.isfinite(day_err)
                else "not detected",
                "threshold": "<= 2.0 days",
                "status": "pass" if (math.isfinite(day_err) and day_err <= 2.0) else "fail",
            }
        )
        criteria.append(
            {
                "criterion": "recovered eta_clean within +/-0.10 of truth",
                "actual": f"eta_est={eta_est:.3f}, eta_true={eta_true:.3f}, err={eta_err:.3f}"
                if (eta_est is not None and math.isfinite(eta_err))
                else "unavailable",
                "threshold": "<= 0.10",
                "status": "pass" if (math.isfinite(eta_err) and eta_err <= 0.10) else "fail",
            }
        )

    else:
        criteria.append(
            {
                "criterion": "Phase 6 forecasting criteria",
                "actual": "Phase 5 criteria unaffected by forecasting module",
                "threshold": "n/a",
                "status": "not applicable",
            }
        )

    eval_metrics["criteria"] = criteria
    return eval_metrics


def main() -> int:
    """Run Phase 6 forecasting validation across all four synthetic scenarios."""
    repo_root = Path(__file__).resolve().parents[1]
    geom = load_exchanger(repo_root / "configs" / "exchangers" / "E-101A.yaml")
    thresholds = Thresholds()

    out_dir = repo_root / "data" / "sample" / "validation_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_val_dir = repo_root / "docs" / "validation"
    docs_val_dir.mkdir(parents=True, exist_ok=True)

    # Phase A: Run analysis without reading any truth file, persist JSON + SHA-256.
    stage_a: dict[str, tuple[dict[str, Any], pd.DataFrame, Any]] = {}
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

        steady_ts = cal_df.loc[cal_df["steady"].astype(bool), "timestamp"]
        since_ts = pd.Timestamp(steady_ts.iloc[0]) if not steady_ts.empty else t0
        status, _, fit, scores, (adopt_ok, adopt_reason) = run_forecast_with_diagnostics(
            results_with_rf=cal_df,
            since=since_ts,
            horizon_days=30,
            thresholds=thresholds,
            step_hours=1.0,
        )

        payload: dict[str, Any] = {
            "scenario": name,
            "seed": scenario.seed,
            "rf_mode": str(cal_df["rf_mode"].iloc[0]),
            "gate_state": status.state,
            "gate_reasons": list(status.reasons),
            "n_points": status.n_points,
            "a_fit": fit.a if fit is not None else None,
            "b_fit": fit.b if fit is not None else None,
            "fit_converged": fit.converged if fit is not None else False,
            "n_rolling_origins": len(scores),
            "mean_mae_kern": float(np.mean([s.mae_kern for s in scores])) if scores else None,
            "mean_mae_bench": float(np.mean([s.mae_bench for s in scores])) if scores else None,
            "adoption_ok": adopt_ok,
            "adoption_reason": adopt_reason,
            "cleaning_detection": _detect_cleaning_from_rf_step(cal_df)
            if name == "cleaning_partial"
            else None,
        }

        out_path = out_dir / f"phase6_{name}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sha = _sha256_file(out_path)
        payload["analysis_sha256"] = sha
        print(f"[{name}] wrote {out_path} sha256={sha}")
        stage_a[name] = (payload, cal_df, fit)

    # Phase B: Read ground truth strictly AFTER analysis outputs are written & hashed.
    final_results: dict[str, Any] = {}
    for name in _SCENARIO_NAMES:
        payload, cal_df, fit = stage_a[name]
        truth_path = repo_root / "data" / "ground_truth" / f"{name}_truth.parquet"
        eval_res = evaluate_against_truth(name, payload, cal_df, fit, truth_path)
        final_results[name] = {**payload, **eval_res}

    results_path = docs_val_dir / "phase6_results.json"
    results_path.write_text(json.dumps(final_results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
