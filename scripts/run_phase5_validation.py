"""End-to-end Phase 5 synthetic validation runner.

Generates observed data in memory (never reading ``data/ground_truth/`` during
analysis), writes analysis outputs and prints their SHA-256 hashes, and only
then invokes ``evaluate_against_truth`` to compare against ground truth.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from refineguard.analysis.montecarlo import mc_steady_point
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
from refineguard.diagnosis.classes import DiagnosisClass
from refineguard.diagnosis.rules import classify_series, diagnose_trend
from refineguard.engineering.performance import ExchangerGeometry, OperatingPoint
from refineguard.engineering.properties import (
    DEFAULT_CP_COEFFICIENTS,
    density_from_api,
    specific_heat_cp,
    thermal_conductivity_default,
    viscosity_walther,
)
from refineguard.engineering.uncertainty import InputDistribution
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mc_width_on_steady_sample(
    geom: ExchangerGeometry,
    validated: pd.DataFrame,
    results: pd.DataFrame,
    max_rows: int = 200,
    mc_n: int = 500,
    seed: int = 42,
) -> float:
    """Compute median MC P5-P95 Rf width over up to ``max_rows`` steady rows."""
    steady_idx = results.index[
        results["steady"].astype(bool) & results["u_act_w_m2k"].notna()
    ].to_numpy()
    if steady_idx.size == 0:
        return math.nan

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
        rho_c = density_from_api(30.0, tc_bulk).value
        mu_c = viscosity_walther(_VISC_POINTS, tc_bulk, rho_c).value
        cp_c = specific_heat_cp(DEFAULT_CP_COEFFICIENTS, tc_bulk).value
        cp_h = specific_heat_cp(DEFAULT_CP_COEFFICIENTS, th_bulk).value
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
        try:
            mc_res = mc_steady_point(geom, op, dists, n=mc_n, seed=seed + int(idx))
            widths.append(float(mc_res["rf_phys"]["interval_width"]))
        except RuntimeError:
            continue

    return float(np.median(widths)) if widths else math.nan


def evaluate_against_truth(
    scenario_name: str,
    analysis_df: pd.DataFrame,
    truth_path: Path,
) -> dict[str, object]:
    """Read ground-truth Parquet ONLY after analysis outputs are written and hashed."""
    if not truth_path.exists():
        return {"truth_available": False}
    truth_df = pd.read_parquet(truth_path)
    steady_mask = analysis_df["steady"].astype(bool).to_numpy()
    rf_est = analysis_df.loc[steady_mask, "rf_cal_m2kw"].to_numpy(dtype=float)
    rf_true = truth_df.loc[steady_mask, "rf_true"].to_numpy(dtype=float)
    valid = np.isfinite(rf_est) & np.isfinite(rf_true)
    mae = float(np.mean(np.abs(rf_est[valid] - rf_true[valid]))) if valid.any() else math.nan
    return {
        "truth_available": True,
        "scenario": scenario_name,
        "n_steady_compared": int(valid.sum()),
        "rf_mae_m2kw": mae,
    }


def main() -> int:
    """Run Phase 5 validation across all four synthetic scenarios."""
    repo_root = Path(__file__).resolve().parents[1]
    geom = load_exchanger(repo_root / "configs" / "exchangers" / "E-101A.yaml")
    thresholds = Thresholds()

    out_dir = repo_root / "data" / "sample" / "validation_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_val_dir = repo_root / "docs" / "validation"
    docs_val_dir.mkdir(parents=True, exist_ok=True)

    analysis_records: dict[str, tuple[Path, pd.DataFrame, dict[str, Any]]] = {}

    # Phase A: Run analysis purely on in-memory observed data (NO ground_truth reads).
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
        for col in validated.columns:
            if col.startswith("flag_") or col == "op_mode":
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

        mc_width = _mc_width_on_steady_sample(geom, validated, results)
        rf_band = 0.5 * mc_width if math.isfinite(mc_width) else 5e-5
        classified = classify_series(
            cal_df, rf_band=rf_band, reference_ok=True, thresholds=thresholds
        )

        steady_df = classified[classified["steady"].astype(bool)]
        has_inst = bool(
            (steady_df["diagnosis_class"] == DiagnosisClass.INSTRUMENT_SUSPECT.value).any()
        )
        trend = diagnose_trend(
            steady_df["rf_cal_m2kw"],
            steady_df["timestamp"],
            thresholds,
            has_instrument_suspect=has_inst,
        )

        analysis_path = out_dir / f"{name}_analysis.parquet"
        classified.to_parquet(analysis_path, index=False)
        file_hash = _sha256_file(analysis_path)
        print(f"[{name}] wrote {analysis_path} sha256={file_hash}")

        class_counts = {
            str(k): int(v) for k, v in steady_df["diagnosis_class"].value_counts().items()
        }
        all_inst_rows = int(
            (classified["diagnosis_class"] == DiagnosisClass.INSTRUMENT_SUSPECT.value).sum()
        )
        rf_steady = steady_df["rf_cal_m2kw"].dropna()
        rf_median = float(np.median(rf_steady)) if not rf_steady.empty else math.nan
        mode = str(cal_df["rf_mode"].iloc[0])

        criteria: list[dict[str, object]] = []
        if name == "normal_operation":
            confirmed_trend = trend.cls is DiagnosisClass.CONFIRMED_DETERIORATION_TREND
            criteria.append(
                {
                    "criterion": "zero confirmed_deterioration_trend on steady records",
                    "actual": trend.cls.value,
                    "threshold": "not confirmed_deterioration_trend",
                    "status": "fail" if confirmed_trend else "pass",
                }
            )
        elif name == "gradual_fouling":
            criteria.append(
                {
                    "criterion": "recovered b within 30% of b_true",
                    "actual": f"trend={trend.cls.value} ({trend.evidence[0]})",
                    "threshold": "within 30% of b_true",
                    "status": "deferred",
                }
            )
        elif name == "cleaning_partial":
            criteria.append(
                {
                    "criterion": "qualified post-clean reference windows >= 1",
                    "actual": len(qualified),
                    "threshold": ">= 1",
                    "status": "pass" if len(qualified) >= 1 else "fail",
                }
            )
            criteria.append(
                {
                    "criterion": "recovered eta_clean within +/-0.10 of truth",
                    "actual": f"mode={mode}, n_qualified={len(qualified)}",
                    "threshold": "+/-0.10 (deferred to Phase 7 economics/forecast)",
                    "status": "deferred",
                }
            )
        elif name == "sensor_drift_no_fouling":
            is_poss = trend.cls is DiagnosisClass.POSSIBLE_FOULING
            criteria.append(
                {
                    "criterion": "zero possible_fouling trend classes",
                    "actual": trend.cls.value,
                    "threshold": "not possible_fouling",
                    "status": "fail" if is_poss else "pass",
                }
            )
            criteria.append(
                {
                    "criterion": "instrument_suspect flagged on t_cold_out evidence",
                    "actual": all_inst_rows,
                    "threshold": ">= 1",
                    "status": "pass" if all_inst_rows >= 1 else "fail",
                }
            )

        summary: dict[str, Any] = {
            "seed": scenario.seed,
            "analysis_sha256": file_hash,
            "kappa": kappa_res.value if kappa_res is not None else None,
            "n_qualifying_windows": len(qualified),
            "n_candidate_windows": len(candidates),
            "mode": mode,
            "n_steady_rows": int(len(steady_df)),
            "class_counts_steady": class_counts,
            "trend_diagnosis": trend.cls.value,
            "trend_evidence": list(trend.evidence),
            "rf_median_steady_m2kw": rf_median,
            "mc_p5_p95_width_median_m2kw": mc_width,
            "criteria": criteria,
        }
        analysis_records[name] = (analysis_path, classified, summary)

    # Phase B: Only AFTER all analysis outputs are written & hashed, compare to ground_truth.
    final_results: dict[str, Any] = {}
    for name in _SCENARIO_NAMES:
        _, classified, summary = analysis_records[name]
        truth_path = repo_root / "data" / "ground_truth" / f"{name}_truth.parquet"
        summary["truth_comparison"] = evaluate_against_truth(name, classified, truth_path)
        final_results[name] = summary

    results_json_path = docs_val_dir / "phase5_results.json"
    results_json_path.write_text(json.dumps(final_results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {results_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
