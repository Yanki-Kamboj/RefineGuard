"""Monte Carlo input sampling and percentile summary utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

DistributionKind = Literal["normal_abs", "normal_rel", "lognormal"]


@dataclass(frozen=True)
class InputDistribution:
    """Parametric uncertainty distribution for a scalar input or model-form factor."""

    name: str
    kind: DistributionKind
    center: float
    sigma: float
    assumption_id: str
    strictly_positive: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.center):
            raise ValueError(f"{self.name}: center must be finite, got {self.center!r}")
        if not math.isfinite(self.sigma) or self.sigma < 0.0:
            raise ValueError(f"{self.name}: sigma must be finite and >= 0, got {self.sigma!r}")
        if self.kind in {"lognormal", "normal_rel"} and self.center <= 0.0:
            raise ValueError(
                f"{self.name}: center must be > 0 for kind={self.kind!r}, got {self.center!r}"
            )


def sample_inputs(
    dists: Sequence[InputDistribution],
    n: int,
    rng: np.random.Generator,
) -> dict[str, NDArray[np.float64]]:
    """Draw ``n`` samples for each distribution without resampling rejected values."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}")

    out: dict[str, NDArray[np.float64]] = {}
    for dist in dists:
        z = rng.standard_normal(n)
        if dist.kind == "normal_abs":
            samples = dist.center + dist.sigma * z
        elif dist.kind == "normal_rel":
            samples = dist.center * (1.0 + dist.sigma * z)
        elif dist.kind == "lognormal":
            samples = dist.center * np.exp(dist.sigma * z)
        else:
            raise ValueError(f"Unsupported distribution kind {dist.kind!r}")

        arr = np.asarray(samples, dtype=np.float64)
        if dist.strictly_positive and bool(np.any(arr <= 0.0)):
            raise ValueError(
                f"Sampled non-positive value for strictly_positive input {dist.name!r}"
            )
        out[dist.name] = arr
    return out


def percentile_summary(samples: NDArray[np.float64]) -> dict[str, float]:
    """Summarize 1-D finite samples with P5, P50, P95, mean, and interval width."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 100:
        raise ValueError(f"samples must be 1-D with length >= 100, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("samples must contain only finite values (NaN or inf rejected).")

    p5, p50, p95 = np.percentile(arr, [5.0, 50.0, 95.0])
    return {
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "mean": float(np.mean(arr)),
        "interval_width": float(p95 - p5),
    }


def convergence_ratio(
    summary_small: dict[str, float],
    summary_large: dict[str, float],
) -> float:
    """Compute max relative change in P5 and P95 between ``n`` and ``2n`` runs."""
    rel_p5 = abs(summary_large["p5"] - summary_small["p5"]) / max(
        abs(summary_large["p5"]), 1e-12
    )
    rel_p95 = abs(summary_large["p95"] - summary_small["p95"]) / max(
        abs(summary_large["p95"]), 1e-12
    )
    return float(max(rel_p5, rel_p95))
