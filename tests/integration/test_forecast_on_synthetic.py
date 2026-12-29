"""Integration test: gated forecast pipeline on in-memory gradual_fouling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from refineguard.analysis.forecast_run import run_forecast_with_diagnostics
from refineguard.analysis.reference import calibrated_rf
from refineguard.analysis.series import compute_series
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_GRADUAL = PROJECT_ROOT / "configs" / "scenarios" / "gradual_fouling.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def test_forecast_on_synthetic_gradual_fouling() -> None:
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

    cal_df = calibrated_rf(results, kappa_result=None)  # relative mode
    first_steady_ts = pd.Timestamp(cal_df.loc[cal_df["steady"], "timestamp"].iloc[0])

    status, _, fit, scores, (adopt_ok, adopt_reason) = run_forecast_with_diagnostics(
        results_with_rf=cal_df,
        since=first_steady_ts,
        horizon_days=30,
        thresholds=thresholds,
        step_hours=1.0,
    )

    assert status.state in {"supported", "suppressed", "benchmark_only"}
    mae_k = float(np.mean([s.mae_kern for s in scores])) if scores else float("nan")
    mae_b = float(np.mean([s.mae_bench for s in scores])) if scores else float("nan")
    print(
        f"gradual_fouling forecast: state={status.state}, mode={cal_df['rf_mode'].iloc[0]}, "
        f"a={fit.a if fit else None}, b={fit.b if fit else None}, "
        f"mae_kern={mae_k:.3e}, mae_bench={mae_b:.3e}, "
        f"adoption=({adopt_ok}, {adopt_reason!r}), reasons={status.reasons}"
    )
