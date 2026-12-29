"""Integration test: run compute_series on in-memory synthetic normal_operation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from refineguard.analysis.series import compute_series, summarize_run
from refineguard.config import Thresholds
from refineguard.data.geometry_io import load_exchanger
from refineguard.data.validation import run_validation
from refineguard.engineering.properties import DEFAULT_CP_COEFFICIENTS, density_from_api
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_NORMAL = PROJECT_ROOT / "configs" / "scenarios" / "normal_operation.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def test_compute_series_on_synthetic_normal_operation() -> None:
    geom = load_exchanger(E101A)
    scenario = load_scenario(SCENARIO_NORMAL)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
    # Use apply_sensors directly (never writes or reads data/ground_truth/).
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

    steady_rf = results.loc[results["steady"], "rf_phys_m2kw"].dropna()
    assert not steady_rf.empty
    median_rf = float(np.median(steady_rf))
    std_rf = float(np.std(steady_rf))
    assert math.isfinite(median_rf)
    assert math.isfinite(std_rf)

    summary = summarize_run(results)
    assert summary["n_rows"] == len(observed)
    assert math.isfinite(float(summary["median_rf_phys_uncalibrated_m2kw"]))  # type: ignore[arg-type]
