"""Monte Carlo uncertainty propagation for steady-point exchanger performance."""

from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Any

import numpy as np

from refineguard.engineering.heat_transfer import overall_u_outside
from refineguard.engineering.performance import (
    ExchangerGeometry,
    OperatingPoint,
    evaluate_steady_point,
)
from refineguard.engineering.uncertainty import (
    InputDistribution,
    percentile_summary,
    sample_inputs,
)

_MAX_INVALID_FRACTION: float = 0.05

_SHELL_MODEL_FACTOR = InputDistribution(
    name="shell_factor",
    kind="lognormal",
    center=1.0,
    sigma=0.15,
    assumption_id="HT-06",
    strictly_positive=True,
)
_TUBE_MODEL_FACTOR = InputDistribution(
    name="tube_factor",
    kind="lognormal",
    center=1.0,
    sigma=0.05,
    assumption_id="HT-04",
    strictly_positive=True,
)


def mc_steady_point(
    geom: ExchangerGeometry,
    op_base: OperatingPoint,
    dists_map: dict[str, InputDistribution],
    n: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Propagate input and model-form uncertainties through ``evaluate_steady_point``.

    Model-form factors (lognormal ``shell_factor`` with ``sigma=0.15`` and
    ``tube_factor`` with ``sigma=0.05``) are applied multiplicatively to the
    returned ``h_shell`` and ``h_tube`` values, and ``u_clean_phys`` and
    ``rf_phys`` are recomputed via ``overall_u_outside`` rather than
    re-running ``evaluate_steady_point``.

    Neither ``geom`` nor ``op_base`` is mutated (both are frozen dataclasses).
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}")

    op_fields = {f.name for f in fields(OperatingPoint)}
    geom_fields = {f.name for f in fields(ExchangerGeometry)}
    for key in dists_map:
        if key not in op_fields and key not in geom_fields:
            raise ValueError(
                f"Distribution key {key!r} does not match OperatingPoint or ExchangerGeometry."
            )

    rng = np.random.default_rng(seed)
    all_dists = [*dists_map.values(), _SHELL_MODEL_FACTOR, _TUBE_MODEL_FACTOR]
    samples = sample_inputs(all_dists, n=n, rng=rng)

    u_act_vals: list[float] = []
    u_clean_vals: list[float] = []
    rf_vals: list[float] = []
    n_invalid = 0

    op_keys = [k for k in dists_map if k in op_fields]
    geom_keys = [k for k in dists_map if k in geom_fields]

    for i in range(n):
        op_kwargs: dict[str, float] = {k: float(samples[dists_map[k].name][i]) for k in op_keys}
        geom_kwargs: dict[str, Any] = {k: float(samples[dists_map[k].name][i]) for k in geom_keys}
        op_i = replace(op_base, **op_kwargs) if op_kwargs else op_base
        geom_i = replace(geom, **geom_kwargs) if geom_kwargs else geom

        try:
            perf = evaluate_steady_point(geom_i, op_i)
        except ValueError:
            n_invalid += 1
            continue

        u_act = perf.u_act.value
        h_s = perf.h_shell.value
        h_t = perf.h_tube.value
        if not (math.isfinite(u_act) and math.isfinite(h_s) and math.isfinite(h_t)):
            n_invalid += 1
            continue

        h_s_factored = h_s * float(samples["shell_factor"][i])
        h_t_factored = h_t * float(samples["tube_factor"][i])
        u_clean_factored = overall_u_outside(
            h_out=h_s_factored,
            h_in=h_t_factored,
            d_outer=geom_i.d_outer,
            d_inner=geom_i.d_inner,
            k_wall=geom_i.k_wall,
        ).value
        rf_val = (1.0 / u_act) - (1.0 / u_clean_factored)

        if not (math.isfinite(u_clean_factored) and math.isfinite(rf_val)):
            n_invalid += 1
            continue

        u_act_vals.append(u_act)
        u_clean_vals.append(u_clean_factored)
        rf_vals.append(rf_val)

    if n_invalid / n > _MAX_INVALID_FRACTION:
        raise RuntimeError("Monte Carlo: too many invalid samples")

    return {
        "u_act": percentile_summary(np.asarray(u_act_vals, dtype=np.float64)),
        "u_clean_phys": percentile_summary(np.asarray(u_clean_vals, dtype=np.float64)),
        "rf_phys": percentile_summary(np.asarray(rf_vals, dtype=np.float64)),
        "n_invalid": n_invalid,
    }
