"""Integration test: clean-reference qualification on synthetic cleaning_partial."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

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
from refineguard.synthetic.scenarios import build_inputs, load_scenario
from refineguard.synthetic.sensor_model import apply_sensors, default_sensor_specs
from refineguard.synthetic.truth_model import simulate_truth

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"
SCENARIO_CLEANING = PROJECT_ROOT / "configs" / "scenarios" / "cleaning_partial.yaml"
_VISC_POINTS = ((100.0, 0.008, 840.0), (200.0, 0.002, 790.0))


def test_reference_pipeline_on_cleaning_partial() -> None:
    # Pre-registration criteria live in docs/synthetic_acceptance_criteria.md.
    # This test checks reference-mode consistency only (not a/b/eta recovery).
    geom = load_exchanger(E101A)
    scenario = load_scenario(SCENARIO_CLEANING)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geom, inputs, seed=scenario.seed)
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

    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    cleaning_times = [t0 + pd.Timedelta(days=d) for d in scenario.cleaning_days]
    candidates = candidate_windows(results, cleaning_times, thresholds)
    qualified = [
        w
        for start, end in candidates
        if (w := qualify_window(results, start, end, thresholds)) is not None
    ]

    kappa = calibration_factor(qualified, min_windows=thresholds.reference_min_windows)
    cal_df = calibrated_rf(results, kappa)
    mode = str(cal_df["rf_mode"].iloc[0])

    print(
        f"cleaning_partial reference check: n_candidates={len(candidates)}, "
        f"n_qualified={len(qualified)}, mode={mode}, "
        f"kappa={kappa.value if kappa is not None else None}"
    )

    assert len(qualified) >= 1
    if len(qualified) >= thresholds.reference_min_windows:
        assert kappa is not None
        assert mode == "absolute"
    else:
        assert kappa is None
        assert mode == "relative"
