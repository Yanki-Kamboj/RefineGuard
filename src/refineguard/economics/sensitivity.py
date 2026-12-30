"""Monte Carlo sensitivity analysis: Spearman rank correlation and tornado swings."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr


def _validate_draws_and_output(
    draws: dict[str, NDArray[np.float64]],
    output: NDArray[np.float64],
) -> NDArray[np.float64]:
    out = np.asarray(output, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"output must be a non-empty 1-D array, got shape {out.shape}")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("output must contain only finite values (NaN or inf rejected).")

    n = out.size
    for name, values in draws.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.size != n:
            raise ValueError(
                f"Length mismatch for draw {name!r}: expected ({n},), got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Draw {name!r} contains non-finite values.")
    return out


def spearman_ranking(
    draws: dict[str, NDArray[np.float64]],
    output: NDArray[np.float64],
) -> list[tuple[str, float]]:
    """Compute Spearman rank correlation per input, sorted by ``|rho|`` descending."""
    out = _validate_draws_and_output(draws, output)
    ranking: list[tuple[str, float]] = []
    for name, values in draws.items():
        arr = np.asarray(values, dtype=np.float64)
        if np.all(arr == arr[0]) or np.all(out == out[0]):
            rho = 0.0
        else:
            res = spearmanr(arr, out)
            rho = float(res.statistic)
            if math.isnan(rho):
                rho = 0.0
        ranking.append((name, rho))

    ranking.sort(key=lambda item: abs(item[1]), reverse=True)
    return ranking


def top_driver(ranking: Sequence[tuple[str, float]]) -> str:
    """Return the input name with the largest ``|rho|`` from a ranking."""
    if not ranking:
        raise ValueError("ranking must not be empty.")
    best_name, _ = max(ranking, key=lambda item: abs(item[1]))
    return str(best_name)


def tornado_from_mc(
    draws: dict[str, NDArray[np.float64]],
    output: NDArray[np.float64],
    low_pct: float = 10.0,
    high_pct: float = 90.0,
) -> list[dict[str, float | str]]:
    """Compute conditional output means in the low and high tails of each input.

    Returns a list of dicts with keys ``name``, ``low_output``, ``high_output``,
    and ``swing`` (``high_output - low_output``), sorted by ``swing`` descending.
    """
    out = _validate_draws_and_output(draws, output)
    if not (0.0 < low_pct < high_pct < 100.0):
        raise ValueError(
            f"Require 0 < low_pct < high_pct < 100, got low_pct={low_pct}, high_pct={high_pct}"
        )

    rows: list[dict[str, float | str]] = []
    for name, values in draws.items():
        arr = np.asarray(values, dtype=np.float64)
        low_thresh = float(np.percentile(arr, low_pct))
        high_thresh = float(np.percentile(arr, high_pct))
        low_mask = arr <= low_thresh
        high_mask = arr >= high_thresh
        low_output = float(np.mean(out[low_mask]))
        high_output = float(np.mean(out[high_mask]))
        swing = float(high_output - low_output)
        rows.append(
            {
                "name": name,
                "low_output": low_output,
                "high_output": high_output,
                "swing": swing,
            }
        )

    rows.sort(key=lambda row: float(row["swing"]), reverse=True)
    return rows
