"""Physics closure test for sensible duty energy balance."""

from __future__ import annotations

import random

from refineguard.engineering.heat_duty import energy_balance_error, sensible_duty


def test_energy_balance_closure_random_500() -> None:
    rng = random.Random(42)
    for _ in range(500):
        m_dot = rng.uniform(0.1, 200.0)
        cp = rng.uniform(500.0, 5000.0)
        t_low = rng.uniform(0.0, 300.0)
        delta_t = rng.uniform(1.0, 200.0)
        t_high = t_low + delta_t

        q_cold = sensible_duty(m_dot=m_dot, cp=cp, t_in=t_low, t_out=t_high).value
        q_hot = -sensible_duty(m_dot=m_dot, cp=cp, t_in=t_high, t_out=t_low).value
        err = energy_balance_error(q_hot=q_hot, q_cold=q_cold)
        assert abs(err.value) < 1e-9
