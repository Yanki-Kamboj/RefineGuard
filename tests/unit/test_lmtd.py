"""Unit tests for counter-current and parallel LMTD calculations."""

from __future__ import annotations

import math
import random

import pytest

from refineguard.engineering.lmtd import (
    check_terminal_approach,
    lmtd_counter,
    lmtd_parallel,
)


def test_lmtd_counter_equal_deltas() -> None:
    res = lmtd_counter(th_in=200.0, th_out=150.0, tc_in=100.0, tc_out=150.0)
    assert res.value == pytest.approx(50.0, abs=1e-9)
    assert res.unit == "K"
    assert res.flags == ()
    assert res.method == "lmtd_counter"


def test_lmtd_counter_known_case() -> None:
    res = lmtd_counter(th_in=200.0, th_out=120.0, tc_in=60.0, tc_out=150.0)
    dt1 = 200.0 - 150.0
    dt2 = 120.0 - 60.0
    expected = (dt1 - dt2) / math.log(dt1 / dt2)
    assert res.value == pytest.approx(expected, rel=1e-12)
    assert res.value == pytest.approx(54.8, abs=0.1)


def test_lmtd_counter_ge_parallel_random_50() -> None:
    rng = random.Random(7)
    for _ in range(50):
        tc_in = rng.uniform(50.0, 120.0)
        dt_cold = rng.uniform(10.0, 40.0)
        tc_out = tc_in + dt_cold
        th_out = tc_out + rng.uniform(5.0, 50.0)
        th_in = th_out + rng.uniform(10.0, 60.0)

        c_res = lmtd_counter(th_in, th_out, tc_in, tc_out)
        p_res = lmtd_parallel(th_in, th_out, tc_in, tc_out)
        assert c_res.is_valid()
        assert p_res.is_valid()
        assert c_res.value >= p_res.value - 1e-12


def test_lmtd_temperature_cross_and_zero_approach() -> None:
    cross = lmtd_counter(th_in=180.0, th_out=120.0, tc_in=100.0, tc_out=190.0)
    assert math.isnan(cross.value)
    assert "temperature_cross" in cross.flags

    zero_end = lmtd_counter(th_in=150.0, th_out=120.0, tc_in=80.0, tc_out=150.0)
    assert math.isnan(zero_end.value)
    assert "temperature_cross" in zero_end.flags


def test_lmtd_symmetry_swapped_deltas() -> None:
    r1 = lmtd_counter(th_in=200.0, th_out=120.0, tc_in=60.0, tc_out=150.0)  # dt1=50, dt2=60
    r2 = lmtd_counter(th_in=200.0, th_out=110.0, tc_in=60.0, tc_out=140.0)  # dt1=60, dt2=50
    assert r1.value == pytest.approx(r2.value, rel=1e-12)


def test_check_terminal_approach() -> None:
    assert check_terminal_approach(200.0, 140.0, 100.0, 150.0) == ()
    assert "hot_not_cooling" in check_terminal_approach(140.0, 200.0, 100.0, 120.0)
    assert "cold_not_heating" in check_terminal_approach(200.0, 140.0, 120.0, 100.0)
    assert "temperature_cross" in check_terminal_approach(180.0, 120.0, 100.0, 190.0)
