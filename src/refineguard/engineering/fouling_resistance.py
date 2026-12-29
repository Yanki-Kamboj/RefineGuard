"""Fouling resistance definition and Monte Carlo sample summary helpers.

Note
----
``fouling_resistance_with_samples`` is the only place in the engineering core
where percentile reporting occurs. Stored values are never clipped.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from refineguard.engineering.results import CalcResult
from refineguard.engineering.units import require_positive


def fouling_resistance(u_act: float, u_clean: float) -> CalcResult:
    """Compute apparent fouling resistance ``Rf = 1/U_act - 1/U_clean``.

    Negative values are preserved unclipped and annotated with ``"negative_rf"``.
    """
    require_positive("u_act", u_act)
    require_positive("u_clean", u_clean)

    rf = (1.0 / u_act) - (1.0 / u_clean)
    flags: tuple[str, ...] = ("negative_rf",) if rf < 0.0 else ()
    return CalcResult(
        value=rf,
        unit="m2·K/W",
        flags=flags,
        assumption_ids=("HT-08",),
        method="fouling_resistance_difference",
    )


def fouling_resistance_with_samples(
    u_act_samples: NDArray[np.float64],
    u_clean_samples: NDArray[np.float64],
) -> dict[str, float]:
    """Summarize fouling resistance across Monte Carlo samples.

    This is the only function in the engineering core that reports percentiles.
    """
    if u_act_samples.shape != u_clean_samples.shape:
        raise ValueError(
            "Sample arrays must have equal shape, got "
            f"{u_act_samples.shape} vs {u_clean_samples.shape}"
        )
    if u_act_samples.ndim != 1 or u_act_samples.size < 100:
        raise ValueError(
            f"Sample arrays must be 1-D with length >= 100, got shape {u_act_samples.shape}"
        )
    if not (np.all(np.isfinite(u_act_samples)) and np.all(u_act_samples > 0.0)):
        raise ValueError("All u_act_samples must be finite and positive.")
    if not (np.all(np.isfinite(u_clean_samples)) and np.all(u_clean_samples > 0.0)):
        raise ValueError("All u_clean_samples must be finite and positive.")

    rf_samples = (1.0 / u_act_samples) - (1.0 / u_clean_samples)
    p5, p50, p95 = np.percentile(rf_samples, [5.0, 50.0, 95.0])
    mean_val = float(np.mean(rf_samples))
    sigma = float((p95 - p5) / (2.0 * 1.645))
    snr = math.nan if sigma == 0.0 else float(p50 / sigma)

    return {
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "mean": mean_val,
        "snr": snr,
    }


def classify_rf(p5: float, p50: float, p95: float) -> str:
    """Classify a fouling resistance posterior interval relative to zero."""
    _ = p50  # retained in signature per contract
    if p5 > 0.0:
        return "detectable_positive"
    if p95 < 0.0:
        return "detectable_negative"
    return "indistinguishable_from_zero"
