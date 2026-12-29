"""Unit tests for the independent synthetic truth model."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from refineguard.engineering.performance import ExchangerGeometry
from refineguard.synthetic.truth_model import (
    TruthInputs,
    TruthParameters,
    simulate_truth,
)


def _geom() -> ExchangerGeometry:
    area = 120 * 2 * 6.0 * math.pi * 0.01905
    return ExchangerGeometry(
        n_tubes_per_pass=120,
        n_passes=2,
        tube_length_per_pass=6.0,
        d_outer=0.01905,
        d_inner=0.0157,
        k_wall=45.0,
        shell_pitch=0.0254,
        shell_diameter=0.5,
        n_baffles=20,
        area_outside_datasheet=area,
        pitch_layout="triangular",
    )


def _params(a_true: float = 2e-7, b_true: float = 1e-4) -> TruthParameters:
    return TruthParameters(
        a_true=a_true,
        b_true=b_true,
        gamma_shape=10.0,
        eta_clean_mean=0.80,
        eta_clean_sd=0.02,
        c_shell=0.25,
        viscosity_b=1500.0,
        bypass_fraction_mean=0.03,
    )


def _inputs(n: int = 100, cleaning_times_h: tuple[float, ...] = ()) -> TruthInputs:
    return TruthInputs(
        time_h=np.arange(n, dtype=float),
        m_cold=np.full(n, 60.0),
        m_hot=np.full(n, 55.0),
        t_hot_in=np.full(n, 300.0),
        t_cold_in=np.full(n, 150.0),
        cleaning_times_h=cleaning_times_h,
    )


def test_determinism_and_seed_variation() -> None:
    g = _geom()
    p = _params()
    inp = _inputs()
    out1 = simulate_truth(p, g, inp, seed=42)
    out2 = simulate_truth(p, g, inp, seed=42)
    out3 = simulate_truth(p, g, inp, seed=99)

    assert np.array_equal(out1.rf_true, out2.rf_true)
    assert np.array_equal(out1.t_hot_out_true, out2.t_hot_out_true)
    assert not np.array_equal(out1.rf_true, out3.rf_true)
    assert len(out1.rf_true) == len(inp.time_h)


def test_zero_fouling_stays_zero() -> None:
    out = simulate_truth(_params(a_true=0.0, b_true=0.0), _geom(), _inputs(50), seed=7)
    assert np.all(out.rf_true == 0.0)


def test_energy_closure_residual_under_1e_6() -> None:
    out = simulate_truth(_params(), _geom(), _inputs(40), seed=12)
    assert out.closure_residual < 1e-6


def test_cleaning_reduces_rf_and_non_negative() -> None:
    p = _params(a_true=5e-7, b_true=0.0)
    inp = _inputs(n=100, cleaning_times_h=(50.0,))
    out = simulate_truth(p, _geom(), inp, seed=5)
    assert np.all(out.rf_true >= 0.0)
    assert out.cleaning_times_occurred == (50.0,)
    rf_before = float(out.rf_true[49])
    rf_after = float(out.rf_true[50])
    # Reduction ratio should be close to eta_clean_mean = 0.80
    reduction = 1.0 - (rf_after / rf_before)
    assert reduction == pytest.approx(p.eta_clean_mean, abs=0.08)


def test_truth_model_does_not_import_engineering_physics() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "refineguard"
        / "synthetic"
        / "truth_model.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("refineguard.engineering")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.startswith("refineguard.engineering"):
                assert node.module in {
                    "refineguard.engineering.performance",
                    "refineguard.engineering.geometry",
                }
                for alias in node.names:
                    assert alias.name == "ExchangerGeometry"
