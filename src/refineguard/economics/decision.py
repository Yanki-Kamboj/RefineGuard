"""Cleaning option evaluation, ΔJ, breakeven growth rate, and guarded recommendations."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from refineguard.economics.cleaning_optimum import average_cost_rate, optimal_interval
from refineguard.engineering.units import require_finite, require_positive

# Configuration candidates (documented thresholds, not buried inside logic).
P_CANDIDATE: float = 0.8
P_NOT_SUPPORTED: float = 0.5
_INTEGRAL_GRID_POINTS: int = 500


@dataclass(frozen=True)
class Option:
    """Evaluated cost summary for a single cleaning-decision option.

    ``p10``, ``p50``, and ``p90`` are ``NaN`` when evaluated deterministically
    via :func:`evaluate_options`; Monte Carlo quantiles are populated in Prompt 7.3.
    """

    name: str
    expected_cost: float
    p10: float
    p50: float
    p90: float
    assumptions: tuple[str, ...]


@dataclass(frozen=True)
class DecisionInputs:
    """Pure input bundle for evaluating cleaning options over a horizon."""

    cost_rate_fn: Callable[[float], float]
    cost_rate_post_fn: Callable[[float], float]
    c_clean: float
    downtime_h: float
    margin_per_h: float
    horizon_h: float
    t_since_clean_now_h: float
    assumption_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_finite("c_clean", self.c_clean)
        if self.c_clean < 0.0:
            raise ValueError(f"c_clean must be >= 0, got {self.c_clean!r}")
        require_finite("downtime_h", self.downtime_h)
        if self.downtime_h < 0.0:
            raise ValueError(f"downtime_h must be >= 0, got {self.downtime_h!r}")
        require_finite("margin_per_h", self.margin_per_h)
        if self.margin_per_h < 0.0:
            raise ValueError(f"margin_per_h must be >= 0, got {self.margin_per_h!r}")
        require_positive("horizon_h", self.horizon_h)
        require_finite("t_since_clean_now_h", self.t_since_clean_now_h)
        if self.t_since_clean_now_h < 0.0:
            raise ValueError(
                f"t_since_clean_now_h must be >= 0, got {self.t_since_clean_now_h!r}"
            )


@dataclass(frozen=True)
class RecommendationState:
    """Guarded engineering-review recommendation state and explanation."""

    state: str
    text: str
    reasons: tuple[str, ...]


def _integrate_rate(
    rate_fn: Callable[[float], float],
    t_start: float,
    t_end: float,
    n_grid: int = _INTEGRAL_GRID_POINTS,
) -> float:
    ts = np.linspace(t_start, t_end, n_grid, dtype=np.float64)
    vals = np.array([float(rate_fn(float(t))) for t in ts], dtype=np.float64)
    return float(np.trapezoid(vals, x=ts))


def evaluate_options(inp: DecisionInputs) -> dict[str, Option]:
    """Evaluate ``continue``, ``clean_now``, and ``clean_later`` expected costs.

    Notes
    -----
    - ``p10``, ``p50``, and ``p90`` are set to ``NaN`` here; uncertainty
      propagation is added in Prompt 7.3.
    - ``clean_later`` uses ``Cbar(T*) * horizon_h``, a long-run average
      cycle-cost approximation when an interior optimum ``T*`` exists.
    """
    c_total = inp.c_clean + inp.downtime_h * inp.margin_per_h

    cost_continue = _integrate_rate(
        inp.cost_rate_fn,
        inp.t_since_clean_now_h,
        inp.t_since_clean_now_h + inp.horizon_h,
    )
    cost_clean_now = c_total + _integrate_rate(inp.cost_rate_post_fn, 0.0, inp.horizon_h)

    t_star, opt_reason = optimal_interval(inp.cost_rate_post_fn, c_total, inp.horizon_h)
    if t_star is not None:
        clean_later_cost = (
            average_cost_rate(t_star, inp.cost_rate_post_fn, c_total) * inp.horizon_h
        )
        clean_later_name = "clean_later"
        clean_later_assumptions = (*inp.assumption_ids, "long_run_average_approx")
    else:
        clean_later_cost = math.nan
        clean_later_name = f"clean_later (unavailable: {opt_reason})"
        clean_later_assumptions = inp.assumption_ids

    return {
        "continue": Option(
            name="continue",
            expected_cost=cost_continue,
            p10=math.nan,
            p50=math.nan,
            p90=math.nan,
            assumptions=inp.assumption_ids,
        ),
        "clean_now": Option(
            name="clean_now",
            expected_cost=cost_clean_now,
            p10=math.nan,
            p50=math.nan,
            p90=math.nan,
            assumptions=inp.assumption_ids,
        ),
        "clean_later": Option(
            name=clean_later_name,
            expected_cost=clean_later_cost,
            p10=math.nan,
            p50=math.nan,
            p90=math.nan,
            assumptions=clean_later_assumptions,
        ),
    }


def delta_j(options: dict[str, Option]) -> float:
    """Compute ``ΔJ = clean_now.expected_cost - continue.expected_cost``.

    Negative values favour cleaning now.
    """
    return float(options["clean_now"].expected_cost - options["continue"].expected_cost)


def breakeven_growth_rate(
    make_inputs: Callable[[float], DecisionInputs],
    b_low: float,
    b_high: float,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> float | None:
    """Find breakeven Kern-Seaton parameter ``b*`` (1/h) where ``ΔJ(b*) = 0``.

    Uses bisection assuming the caller's ``make_inputs(b)`` mapping is
    monotone in ``b``. Returns ``None`` if ``ΔJ`` has the same sign at both
    bracket endpoints.
    """
    require_finite("b_low", b_low)
    require_finite("b_high", b_high)
    if b_high <= b_low:
        raise ValueError(f"b_high ({b_high}) must be > b_low ({b_low}).")
    require_positive("tol", tol)
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {max_iter!r}")

    f_lo = delta_j(evaluate_options(make_inputs(b_low)))
    f_hi = delta_j(evaluate_options(make_inputs(b_high)))

    if f_lo == 0.0:
        return float(b_low)
    if f_hi == 0.0:
        return float(b_high)
    if (f_lo > 0.0 and f_hi > 0.0) or (f_lo < 0.0 and f_hi < 0.0):
        return None

    lo, hi = b_low, b_high
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = delta_j(evaluate_options(make_inputs(mid)))
        if abs(f_mid) <= 1e-12 or abs(hi - lo) <= tol:
            return float(mid)
        if (f_lo < 0.0 and f_mid < 0.0) or (f_lo > 0.0 and f_mid > 0.0):
            lo = mid
            f_lo = f_mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def recommend(
    options: dict[str, Option],
    delta_j_value: float,
    p_clean_better: float | None,
    b_star: float | None,
    b_fitted: float,
    forecast_state: str,
    data_ok: bool,
) -> RecommendationState:
    """Produce a guarded recommendation state without prescriptive wording.

    Evaluation follows strict priority order (rules 1–7). Output text never
    contains forbidden operational directives.
    """
    # Rule 1: data quality / reference gate
    if not data_ok:
        return RecommendationState(
            state="suppressed",
            text="No economic recommendation: data quality or reference check failed.",
            reasons=("data_or_reference_check_failed",),
        )

    # Rule 2: forecast gating
    if forecast_state != "supported":
        return RecommendationState(
            state="suppressed",
            text="No economic recommendation: forecast not supported.",
            reasons=(f"forecast_state={forecast_state}",),
        )

    # Rule 3: Monte Carlo probability required
    if p_clean_better is None:
        return RecommendationState(
            state="suppressed",
            text="Monte Carlo not evaluated.",
            reasons=("monte_carlo_missing",),
        )

    # Rule 4: note clean_later availability without blocking subsequent rules
    reasons: list[str] = []
    clean_later_opt = options.get("clean_later")
    if (
        clean_later_opt is not None
        and math.isnan(clean_later_opt.expected_cost)
        and delta_j_value >= 0.0
    ):
        reasons.append("clean_later_unavailable")

    # Rule 5: candidate for engineering review
    if p_clean_better >= P_CANDIDATE and b_star is not None and b_fitted > b_star:
        return RecommendationState(
            state="candidate_for_review",
            text=(
                "Candidate for engineering review: cleaning now. Cleaning now pays "
                f"if fouling grows faster than b* = {b_star:.3e} 1/h; "
                f"fitted b = {b_fitted:.3e} 1/h."
            ),
            reasons=tuple([*reasons, "p_clean_better_above_threshold", "b_fitted_above_b_star"]),
        )

    # Rule 6: cleaning not supported
    if p_clean_better < P_NOT_SUPPORTED:
        return RecommendationState(
            state="cleaning_not_supported",
            text="Cleaning not supported under current assumptions.",
            reasons=tuple([*reasons, "p_clean_better_below_threshold"]),
        )

    # Rule 7: inconclusive
    return RecommendationState(
        state="inconclusive",
        text="Inconclusive under current uncertainty; see sensitivity.",
        reasons=tuple([*reasons, "uncertainty_inconclusive"]),
    )
