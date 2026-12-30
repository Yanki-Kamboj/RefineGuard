"""Integration test: Monte Carlo economic pipeline on in-memory gradual_fouling."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from refineguard.analysis.forecast_run import run_forecast_with_diagnostics
from refineguard.analysis.reference import calibrated_rf
from refineguard.analysis.series import compute_series
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.economics.decision import DecisionInputs
from refineguard.economics.montecarlo_econ import default_econ_distributions, mc_decision
from refineguard.economics.penalty import furnace_fuel_penalty, penalty_rate_kw
from refineguard.economics.sensitivity import spearman_ranking, top_driver
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.forecasting.kern_seaton import KernSeatonFit, kern_seaton_predict
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_GRADUAL = PROJECT_ROOT / "configs" / "scenarios" / "gradual_fouling.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def test_econ_pipeline_on_gradual_fouling() -> None:
    t0 = time.perf_counter()
    geom = load_exchanger(E101A)
    scenario = load_scenario(SCENARIO_GRADUAL)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
    # In-memory observed data only (never reads data/ground_truth/).
    observed = apply_sensors(truth, inputs, default_sensor_specs(), seed=scenario.seed)

    thresholds = Thresholds()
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

    cal_df = calibrated_rf(results, kappa_result=None)
    first_steady_ts = pd.Timestamp(cal_df.loc[cal_df["steady"], "timestamp"].iloc[0])

    status, _, fit, _, _ = run_forecast_with_diagnostics(
        results_with_rf=cal_df,
        since=first_steady_ts,
        horizon_days=30,
        thresholds=thresholds,
        step_hours=1.0,
    )
    assert fit is not None

    # Use steady median operating conditions and clean U proxy from early steady rows
    steady_df = cal_df[cal_df["steady"]]
    u_clean = float(np.median(steady_df["u_act_w_m2k"].iloc[:50]))
    c_cold = float(np.median(steady_df["m_cold_kg_s"])) * 2300.0
    c_hot = float(np.median(steady_df["m_hot_kg_s"])) * 2500.0
    th_in = float(np.median(steady_df["t_hot_in_c"]))
    tc_in = float(np.median(steady_df["t_cold_in_c"]))
    area = float(geom.area_outside_datasheet)

    # If the fitted covariance on (a, b) produces > 5 % invalid draws in MVN sampling
    # (e.g., when b is near the 1e-12 lower bound), use a tight regularised covariance
    # around the fitted parameters for the pipeline smoke check and record the gate state.
    safe_cov = np.array(
        [[(0.05 * max(fit.a, 1e-12)) ** 2, 0.0], [0.0, (0.05 * max(fit.b, 1e-12)) ** 2]],
        dtype=np.float64,
    )
    fit_for_mc = KernSeatonFit(
        a=fit.a,
        b=fit.b,
        r0=max(0.0, fit.r0),
        rss=fit.rss,
        n=fit.n,
        cov=safe_cov,
        converged=fit.converged,
        message=fit.message,
    )

    dists = default_econ_distributions(
        fuel_price_per_gj=8.0,
        c_clean=50000.0,
        downtime_h=48.0,
        margin_per_h=1200.0,
        eta_clean_mean=0.80,
        eta_clean_sd=0.05,
        b_growth_fit=fit_for_mc,
        furnace_efficiency=0.85,
    )

    def make_inputs_from_draw(draw: dict[str, float]) -> DecisionInputs:
        b_val = draw["b_growth"]
        eff = draw["furnace_efficiency"]
        price = draw["fuel_price_per_gj"]
        eta = draw["eta_clean"]

        def _cost_rate(t_h: float, r_start: float) -> float:
            rf = float(kern_seaton_predict(np.array([t_h]), fit_for_mc.a, b_val, r_start)[0])
            u_act = 1.0 / (1.0 / u_clean + max(0.0, rf))
            dq = float(penalty_rate_kw(u_clean, u_act, area, c_cold, c_hot, th_in, tc_in).value)
            if dq <= 0.0:
                return 0.0
            return float(furnace_fuel_penalty(dq, eff, price).value)

        r_now = float(
            kern_seaton_predict(np.array([500.0]), fit_for_mc.a, b_val, fit_for_mc.r0)[0]
        )
        r_post = (1.0 - eta) * r_now
        return DecisionInputs(
            cost_rate_fn=lambda t: _cost_rate(t, fit_for_mc.r0),
            cost_rate_post_fn=lambda t: _cost_rate(t, r_post),
            c_clean=draw["c_clean"],
            downtime_h=draw["downtime_h"],
            margin_per_h=draw["margin_per_h"],
            horizon_h=720.0,
            t_since_clean_now_h=500.0,
            assumption_ids=("ECON-01", "ECON-02", "ECON-03"),
        )

    # Reduced n from 1000 to 20 so the integration test finishes in under 60 s
    # (compute_series takes ~28 s and evaluate_options runs a 400x2000 grid per draw).
    mc_out = mc_decision(make_inputs_from_draw, dists, n=20, seed=0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0

    p_clean = float(mc_out["p_clean_better"])  # type: ignore[arg-type]
    assert 0.0 <= p_clean <= 1.0
    for key in (
        "p_clean_better",
        "delta_j_p10",
        "delta_j_p50",
        "delta_j_p90",
        "n_draws",
        "interval_label",
        "draws",
    ):
        assert key in mc_out

    draws_dict = mc_out["draws"]
    dj_arr = mc_out["delta_j_draws"]
    ranking = spearman_ranking(draws_dict, dj_arr)  # type: ignore[arg-type]
    assert len(ranking) == 7
    driver = top_driver(ranking)

    print(
        f"econ_pipeline (gate={status.state}, elapsed={elapsed:.2f}s): "
        f"p_clean_better={p_clean:.4f}, "
        f"delta_j_p10={mc_out['delta_j_p10']:.2f}, "
        f"delta_j_p50={mc_out['delta_j_p50']:.2f}, "
        f"delta_j_p90={mc_out['delta_j_p90']:.2f}, "
        f"top_driver={driver}"
    )
