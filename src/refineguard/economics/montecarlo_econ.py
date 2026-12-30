"""Monte Carlo economic decision analysis for cleaning options.

Convention
----------
Economic uncertainty outputs report **P10-P90** intervals because the decision
threshold is about the sign of ``ΔJ`` (``P(ΔJ < 0)``), whereas physics outputs
report **P5-P95** intervals. This difference must be displayed in the dashboard.
Breakeven growth rate ``b*`` is evaluated at the median draw only; a full
Monte Carlo distribution of ``b*`` is out of scope for this module.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from refineguard.economics.decision import DecisionInputs, delta_j, evaluate_options
from refineguard.engineering.uncertainty import InputDistribution, sample_inputs
from refineguard.forecasting.kern_seaton import KernSeatonFit

_MAX_INVALID_GROWTH_FRACTION: float = 0.05


@dataclass(frozen=True)
class BetaDistribution:
    """Beta distribution parameterized by mean and standard deviation."""

    name: str
    mean: float
    sd: float
    assumption_id: str


@dataclass(frozen=True)
class EconDistributions:
    """Uncertain economic and fouling-growth inputs for Monte Carlo decision analysis."""

    fuel_price_per_gj: InputDistribution
    c_clean: InputDistribution
    downtime_h: InputDistribution
    margin_per_h: InputDistribution
    eta_clean: BetaDistribution
    b_growth: KernSeatonFit
    furnace_efficiency: InputDistribution


def default_econ_distributions(
    *,
    fuel_price_per_gj: float,
    c_clean: float,
    downtime_h: float,
    margin_per_h: float,
    eta_clean_mean: float,
    eta_clean_sd: float,
    b_growth_fit: KernSeatonFit,
    furnace_efficiency: float,
) -> EconDistributions:
    """Construct standard ``EconDistributions`` with registered assumption IDs."""
    return EconDistributions(
        fuel_price_per_gj=InputDistribution(
            name="fuel_price_per_gj",
            kind="lognormal",
            center=fuel_price_per_gj,
            sigma=0.25,
            assumption_id="ECON-03",
            strictly_positive=True,
        ),
        c_clean=InputDistribution(
            name="c_clean",
            kind="normal_rel",
            center=c_clean,
            sigma=0.20,
            assumption_id="ECON-04",
            strictly_positive=True,
        ),
        downtime_h=InputDistribution(
            name="downtime_h",
            kind="normal_rel",
            center=downtime_h,
            sigma=0.20,
            assumption_id="ECON-05",
            strictly_positive=True,
        ),
        margin_per_h=InputDistribution(
            name="margin_per_h",
            kind="normal_rel",
            center=margin_per_h,
            sigma=0.15,
            assumption_id="ECON-06",
            strictly_positive=True,
        ),
        eta_clean=BetaDistribution(
            name="eta_clean",
            mean=eta_clean_mean,
            sd=eta_clean_sd,
            assumption_id="ECON-07",
        ),
        b_growth=b_growth_fit,
        furnace_efficiency=InputDistribution(
            name="furnace_efficiency",
            kind="normal_abs",
            center=furnace_efficiency,
            sigma=0.02,
            assumption_id="ECON-08",
            strictly_positive=True,
        ),
    )


def sample_beta_mean_sd(
    mean: float,
    sd: float,
    n: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Sample ``n`` draws from a Beta distribution parameterized by ``mean`` and ``sd``."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}")
    if not (math.isfinite(mean) and 0.0 < mean < 1.0):
        raise ValueError(f"mean must be in (0, 1), got {mean!r}")
    if not (math.isfinite(sd) and sd > 0.0):
        raise ValueError(f"sd must be > 0, got {sd!r}")

    var = sd * sd
    max_var = mean * (1.0 - mean)
    if var >= max_var:
        raise ValueError(
            f"Infeasible sd={sd!r} for Beta distribution with mean={mean!r} "
            f"(sd^2={var:.6g} >= mean*(1-mean)={max_var:.6g})."
        )

    common = max_var / var - 1.0
    alpha = mean * common
    beta = (1.0 - mean) * common
    return np.asarray(rng.beta(alpha, beta, size=n), dtype=np.float64)


def _sample_b_growth(
    fit: KernSeatonFit,
    n: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw ``(a, b)`` from MVN(mean, cov) and return valid ``b`` draws.

    Counts draws with ``b <= 0`` or ``a < 0`` as ``n_invalid_growth``.
    Raises ``RuntimeError`` if the invalid fraction exceeds 5 %.
    """
    mean_vec = np.array([fit.a, fit.b], dtype=np.float64)
    cov_mat = np.asarray(fit.cov, dtype=np.float64)
    if cov_mat.shape != (2, 2):
        raise ValueError(f"fit.cov must have shape (2, 2), got {cov_mat.shape}")

    ab_draws = np.asarray(
        rng.multivariate_normal(mean=mean_vec, cov=cov_mat, size=n),
        dtype=np.float64,
    )
    invalid_mask = (ab_draws[:, 1] <= 0.0) | (ab_draws[:, 0] < 0.0)
    n_invalid_growth = int(np.sum(invalid_mask))
    invalid_fraction = n_invalid_growth / float(n)
    if invalid_fraction > _MAX_INVALID_GROWTH_FRACTION:
        raise RuntimeError(
            f"Invalid (a, b) growth draws fraction {invalid_fraction:.3%} exceeds "
            f"5 % limit ({n_invalid_growth}/{n} draws had b <= 0 or a < 0)."
        )

    # Replace any <= 5 % invalid slots by resampling from the same MVN
    if n_invalid_growth > 0:
        bad_idx = np.flatnonzero(invalid_mask)
        attempts = 0
        while bad_idx.size > 0 and attempts < 50:
            attempts += 1
            repl = np.asarray(
                rng.multivariate_normal(mean=mean_vec, cov=cov_mat, size=bad_idx.size),
                dtype=np.float64,
            )
            ok = (repl[:, 1] > 0.0) & (repl[:, 0] >= 0.0)
            ab_draws[bad_idx[ok]] = repl[ok]
            bad_idx = bad_idx[~ok]
        if bad_idx.size > 0:
            raise RuntimeError("Failed to resample valid (a, b) growth draws.")

    return np.asarray(ab_draws[:, 1], dtype=np.float64)


def sample_econ_inputs(
    dists: EconDistributions,
    n: int,
    rng: np.random.Generator,
) -> dict[str, NDArray[np.float64]]:
    """Sample all uncertain economic and growth inputs."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}")

    scalar_draws = sample_inputs(
        [
            dists.fuel_price_per_gj,
            dists.c_clean,
            dists.downtime_h,
            dists.margin_per_h,
            dists.furnace_efficiency,
        ],
        n=n,
        rng=rng,
    )
    eff = scalar_draws["furnace_efficiency"]
    if bool(np.any((eff <= 0.0) | (eff > 1.0))):
        raise ValueError(
            "Sampled furnace_efficiency outside (0, 1]; adjust center/sigma rather than clipping."
        )

    eta_draws = sample_beta_mean_sd(
        dists.eta_clean.mean,
        dists.eta_clean.sd,
        n=n,
        rng=rng,
    )
    b_draws = _sample_b_growth(dists.b_growth, n=n, rng=rng)

    return {
        "fuel_price_per_gj": scalar_draws["fuel_price_per_gj"],
        "c_clean": scalar_draws["c_clean"],
        "downtime_h": scalar_draws["downtime_h"],
        "margin_per_h": scalar_draws["margin_per_h"],
        "eta_clean": eta_draws,
        "b_growth": b_draws,
        "furnace_efficiency": eff,
    }


def mc_decision(
    make_inputs_from_draw: Callable[[dict[str, float]], DecisionInputs],
    dists: EconDistributions,
    n: int,
    seed: int,
) -> dict[str, object]:
    """Run Monte Carlo economic decision analysis and return P(ΔJ < 0) and P10-P90."""
    rng = np.random.default_rng(seed)
    draws = sample_econ_inputs(dists, n=n, rng=rng)
    keys = list(draws.keys())

    delta_j_arr = np.empty(n, dtype=np.float64)
    continue_costs = np.empty(n, dtype=np.float64)
    clean_now_costs = np.empty(n, dtype=np.float64)
    clean_later_costs = np.empty(n, dtype=np.float64)

    for i in range(n):
        draw_i = {k: float(draws[k][i]) for k in keys}
        inp = make_inputs_from_draw(draw_i)
        options = evaluate_options(inp)
        delta_j_arr[i] = delta_j(options)
        continue_costs[i] = options["continue"].expected_cost
        clean_now_costs[i] = options["clean_now"].expected_cost
        clean_later_costs[i] = options["clean_later"].expected_cost

    dj_p10, dj_p50, dj_p90 = np.percentile(delta_j_arr, [10.0, 50.0, 90.0])

    option_percentiles: dict[str, dict[str, float] | None] = {}
    for opt_name, arr in (
        ("continue", continue_costs),
        ("clean_now", clean_now_costs),
        ("clean_later", clean_later_costs),
    ):
        finite_arr = arr[np.isfinite(arr)]
        if finite_arr.size > 0:
            p10, p50, p90 = np.percentile(finite_arr, [10.0, 50.0, 90.0])
            option_percentiles[opt_name] = {
                "p10": float(p10),
                "p50": float(p50),
                "p90": float(p90),
            }
        else:
            option_percentiles[opt_name] = None

    return {
        "p_clean_better": float(np.mean(delta_j_arr < 0.0)),
        "delta_j_p10": float(dj_p10),
        "delta_j_p50": float(dj_p50),
        "delta_j_p90": float(dj_p90),
        "n_draws": int(n),
        "interval_label": "P10-P90",
        "draws": draws,
        "delta_j_draws": delta_j_arr,
        "option_percentiles": option_percentiles,
    }
