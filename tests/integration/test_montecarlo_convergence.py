"""Integration tests for Monte Carlo convergence on a steady operating point."""

from __future__ import annotations

import math

from refineguard.analysis.montecarlo import mc_steady_point
from refineguard.engineering.performance import ExchangerGeometry, OperatingPoint
from refineguard.engineering.uncertainty import InputDistribution, convergence_ratio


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


def _op() -> OperatingPoint:
    return OperatingPoint(
        m_cold=60.0,
        m_hot=55.0,
        t_hot_in=300.0,
        t_hot_out=240.0,
        t_cold_in=150.0,
        t_cold_out=210.0,
        cp_cold=2100.0,
        cp_hot=2300.0,
        rho_cold=800.0,
        mu_cold_bulk=0.004,
        mu_cold_wall=0.0035,
        k_cold=0.13,
        mu_hot_bulk=0.002,
        mu_hot_wall=0.0018,
        k_hot=0.12,
        rho_hot=780.0,
    )


def _dists() -> dict[str, InputDistribution]:
    return {
        "m_cold": InputDistribution("m_cold", "normal_rel", 60.0, 0.01, "UNC-01"),
        "m_hot": InputDistribution("m_hot", "normal_rel", 55.0, 0.01, "UNC-01"),
        "t_hot_in": InputDistribution(
            "t_hot_in", "normal_abs", 300.0, 0.5, "UNC-02", strictly_positive=False
        ),
        "t_hot_out": InputDistribution(
            "t_hot_out", "normal_abs", 240.0, 0.5, "UNC-02", strictly_positive=False
        ),
        "t_cold_in": InputDistribution(
            "t_cold_in", "normal_abs", 150.0, 0.5, "UNC-02", strictly_positive=False
        ),
        "t_cold_out": InputDistribution(
            "t_cold_out", "normal_abs", 210.0, 0.5, "UNC-02", strictly_positive=False
        ),
    }


def test_mc_steady_point_determinism_and_ordering() -> None:
    geom, op, dists = _geom(), _op(), _dists()
    r1 = mc_steady_point(geom, op, dists, n=1000, seed=5)
    r2 = mc_steady_point(geom, op, dists, n=1000, seed=5)
    assert r1 == r2
    rf = r1["rf_phys"]
    assert rf["p5"] < rf["p50"] < rf["p95"]


def test_mc_convergence_small_and_production() -> None:
    geom, op, dists = _geom(), _op(), _dists()
    # Discrepancy note: thresholds.yaml specifies mc_convergence_tol=0.02 (for n=5000);
    # the smaller n=1000 vs 2000 check uses 0.05.
    # TODO(Phase 6): Phase 6 validation must use n=5000 and tolerance 0.02.
    r_1k = mc_steady_point(geom, op, dists, n=1000, seed=5)
    r_2k = mc_steady_point(geom, op, dists, n=2000, seed=5)
    ratio_small = convergence_ratio(r_1k["rf_phys"], r_2k["rf_phys"])
    print(f"MC convergence ratio (1000 vs 2000): {ratio_small:.6f}")
    assert ratio_small <= 0.05

    # Production check: n=5000 vs n=10000 must satisfy <= 0.02.
    r_5k = mc_steady_point(geom, op, dists, n=5000, seed=5)
    r_10k = mc_steady_point(geom, op, dists, n=10000, seed=5)
    ratio_prod = convergence_ratio(r_5k["rf_phys"], r_10k["rf_phys"])
    print(f"MC convergence ratio (5000 vs 10000): {ratio_prod:.6f}")
    assert ratio_prod <= 0.02
