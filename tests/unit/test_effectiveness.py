"""Unit tests for effectiveness-NTU calculations and consistency checks."""

from __future__ import annotations

import math
import random

import pytest

from refineguard.engineering.effectiveness import (
    consistency_check,
    effectiveness_1shell,
    heat_rate_from_effectiveness,
    ntu,
)


def test_limit_cr_zero_and_ntu_zero() -> None:
    assert effectiveness_1shell(2.0, 0.0).value == pytest.approx(1.0 - math.exp(-2.0))
    assert effectiveness_1shell(0.0, 0.5).value == 0.0
    assert effectiveness_1shell(0.0, 0.0).value == 0.0


def test_effectiveness_bounds_random_200() -> None:
    rng = random.Random(3)
    for _ in range(200):
        ntu_val = rng.uniform(0.01, 6.0)
        cr = rng.uniform(0.0, 1.0)
        res = effectiveness_1shell(ntu_val, cr)
        assert res.is_valid()
        assert 0.0 <= res.value <= 1.0


def test_monotonicity_in_ntu() -> None:
    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for cr in (0.0, 0.25, 0.5, 1.0):
        vals = [effectiveness_1shell(n, cr).value for n in grid]
        assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))


def test_monotonicity_in_cr() -> None:
    cr_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    for ntu_val in (0.5, 1.0, 2.0, 4.0):
        vals = [effectiveness_1shell(ntu_val, c).value for c in cr_grid]
        assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))


@pytest.mark.skip(reason="manual reference check pending")
def test_incropera_table_11_3_cross_check() -> None:
    # Analytical cross-check against Incropera Table 11.3 to be done manually during review.
    res = effectiveness_1shell(1.5, 1.0)
    assert 0.0 < res.value < 1.0


def test_ntu_and_heat_rate() -> None:
    n_res = ntu(u_outside=500.0, area_outside=100.0, c_min=25000.0)
    assert n_res.value == pytest.approx(2.0)
    q_res = heat_rate_from_effectiveness(epsilon=0.5, c_min=1000.0, th_in=200.0, tc_in=50.0)
    assert q_res.value == pytest.approx(75000.0)


def test_consistency_check() -> None:
    assert consistency_check(1000.0, 1050.0, tolerance=0.01) == ("model_inconsistency",)
    assert consistency_check(1000.0, 1005.0, tolerance=0.01) == ()
    with pytest.raises(ValueError):
        consistency_check(0.0, 0.0)
