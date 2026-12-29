"""Clean-reference window selection, Mann-Kendall qualification, and calibration.

Notes
-----
Commissioning windows (``commissioning_windows(...)``) are not implemented here;
commissioning is a manual input path in a later prompt. Without cleaning
history, the platform operates in ``"relative"`` mode (``rf_cal_m2kw`` is
referenced to the first steady row's ``rf_phys_m2kw``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from refineguard.config import Thresholds
from refineguard.data.steady_state import steady_segments
from refineguard.engineering.results import CalcResult

_SECONDS_PER_DAY: float = 86400.0
_BOOTSTRAP_RESAMPLES: int = 2000
_BOOTSTRAP_SEED: int = 0
_MK_ALPHA: float = 0.05


@dataclass(frozen=True)
class ReferenceWindow:
    """Qualified steady-state post-cleaning reference window."""

    start: pd.Timestamp
    end: pd.Timestamp
    n_steady: int
    u_meas_median: float
    u_pred_median: float
    ratio: float
    mk_p_value: float
    passes_balance: bool


def mann_kendall_test(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Compute Mann-Kendall ``S``, ``Var(S)``, and two-sided normal ``p_value``.

    Formulas
    --------
    - ``S = sum_{i < j} sign(x_j - x_i)``
    - ``Var(S) = (n(n-1)(2n+5) - sum_p t_p(t_p-1)(2t_p+5)) / 18``,
      which reduces to ``n(n-1)(2n+5) / 18`` when there are no ties.
    - ``z = (S - sign(S)) / sqrt(Var(S))`` for ``S != 0``, else ``0.0``.
    - Two-sided p-value: ``erfc(|z| / sqrt(2))``.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 3:
        return 0.0, 0.0, 1.0

    # Pairwise differences sign sum
    diffs = arr[None, :] - arr[:, None]
    triu_idx = np.triu_indices(n, k=1)
    s_stat = float(np.sign(diffs[triu_idx]).sum())

    # Variance with exact tie correction
    counts = Counter(arr.tolist())
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in counts.values() if t > 1)
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if var_s <= 0.0:
        return s_stat, 0.0, 1.0

    if s_stat > 0.0:
        z = (s_stat - 1.0) / math.sqrt(var_s)
    elif s_stat < 0.0:
        z = (s_stat + 1.0) / math.sqrt(var_s)
    else:
        z = 0.0

    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return s_stat, float(var_s), float(p_value)


def candidate_windows(
    results: pd.DataFrame,
    cleaning_times: Sequence[pd.Timestamp],
    thresholds: Thresholds,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Find contiguous steady segments after each cleaning transient.

    If ``cleaning_times`` is empty, returns ``[]`` (commissioning-window input
    is a manual path in a later prompt; without cleaning history, analysis runs
    in relative mode).
    """
    if not cleaning_times or results.empty:
        return []

    ts = results["timestamp"]
    dt_s = ts.diff().dt.total_seconds().dropna()
    step_hours = float(dt_s.median()) / 3600.0 if not dt_s.empty else 1.0
    if step_hours <= 0.0:
        return []

    min_rows = max(1, math.ceil(thresholds.reference_min_steady_hours / step_hours))
    sorted_cleans = sorted(cleaning_times)
    post_td = pd.Timedelta(hours=thresholds.reference_post_clean_hours)
    end_horizon = ts.max() + pd.Timedelta(seconds=1)

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for idx, clean_t in enumerate(sorted_cleans):
        period_start = clean_t + post_td
        period_end = sorted_cleans[idx + 1] if idx + 1 < len(sorted_cleans) else end_horizon

        in_period = (ts >= period_start) & (ts < period_end)
        if not bool(in_period.any()):
            continue

        sub = results.loc[in_period].reset_index(drop=True)
        segs = steady_segments(sub, sub["steady"].astype(bool), min_rows=min_rows)
        for s_idx, e_idx in segs:
            w_start = pd.Timestamp(sub["timestamp"].iloc[s_idx])
            w_end = pd.Timestamp(sub["timestamp"].iloc[e_idx - 1])
            windows.append((w_start, w_end))

    return windows


def _evaluate_window(
    results: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    thresholds: Thresholds,
    balance_pass_fraction: float = 0.90,
) -> tuple[ReferenceWindow | None, str]:
    """Evaluate a candidate window and return ``(ReferenceWindow | None, reason)``."""
    ts = results["timestamp"]
    in_span = (ts >= start) & (ts <= end)
    steady_span = results.loc[in_span & results["steady"].astype(bool)]
    steady_valid = steady_span.dropna(
        subset=["u_act_w_m2k", "u_clean_phys_w_m2k", "rf_phys_m2kw"]
    )

    dt_s = ts.diff().dt.total_seconds().dropna()
    step_hours = float(dt_s.median()) / 3600.0 if not dt_s.empty else 1.0
    required_steady = thresholds.reference_min_steady_hours / max(step_hours, 1e-6)
    n_steady = int(len(steady_valid))
    if n_steady < required_steady:
        return None, f"insufficient steady rows ({n_steady} < {required_steady:.1f})"

    if "op_mode" in results.columns:
        span_modes = results.loc[in_span, "op_mode"].dropna().astype(str)
        if span_modes.nunique() > 1:
            return None, "op_mode changed within window"

    bal_ok = (
        steady_valid["balance_error_pct"].abs() <= thresholds.balance_tolerance_pct
    )
    pass_frac = float(bal_ok.mean())
    passes_balance = pass_frac >= balance_pass_fraction
    if not passes_balance:
        return None, (
            f"energy balance pass fraction {pass_frac:.2f} < {balance_pass_fraction:.2f}"
        )

    s_stat, _, p_val = mann_kendall_test(steady_valid["rf_phys_m2kw"].to_numpy(dtype=float))
    if p_val < _MK_ALPHA and s_stat > 0.0:
        return None, f"rejected due to upward trend (Mann-Kendall S={s_stat:.0f}, p={p_val:.4f})"

    u_meas_med = float(np.median(steady_valid["u_act_w_m2k"].to_numpy(dtype=float)))
    u_pred_med = float(np.median(steady_valid["u_clean_phys_w_m2k"].to_numpy(dtype=float)))
    ratio = u_meas_med / u_pred_med

    win = ReferenceWindow(
        start=start,
        end=end,
        n_steady=n_steady,
        u_meas_median=u_meas_med,
        u_pred_median=u_pred_med,
        ratio=ratio,
        mk_p_value=p_val,
        passes_balance=passes_balance,
    )
    return win, "qualified"


def qualify_window_reason(
    results: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    thresholds: Thresholds,
    balance_pass_fraction: float = 0.90,
) -> tuple[bool, str]:
    """Return ``(accepted, reason)`` explaining why a window qualified or was rejected."""
    win, reason = _evaluate_window(results, start, end, thresholds, balance_pass_fraction)
    return (win is not None), reason


def qualify_window(
    results: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    thresholds: Thresholds,
    balance_pass_fraction: float = 0.90,
) -> ReferenceWindow | None:
    """Return a ``ReferenceWindow`` if all qualification rules hold, else ``None``."""
    win, _ = _evaluate_window(results, start, end, thresholds, balance_pass_fraction)
    return win


def calibration_factor(
    windows: Sequence[ReferenceWindow],
    min_windows: int,
    min_separation_days: float = 7.0,
) -> CalcResult | None:
    """Compute clean calibration factor ``kappa`` with bootstrap uncertainty."""
    if min_windows <= 0:
        raise ValueError(f"min_windows must be > 0, got {min_windows!r}")

    sorted_wins = sorted(windows, key=lambda w: w.start)
    accepted: list[ReferenceWindow] = []
    min_sep_s = min_separation_days * _SECONDS_PER_DAY
    for win in sorted_wins:
        if not accepted or (win.start - accepted[-1].start).total_seconds() >= min_sep_s:
            accepted.append(win)

    if len(accepted) < min_windows:
        return None

    ratios = np.array([w.ratio for w in accepted], dtype=float)
    kappa = float(np.median(ratios))

    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    idx = rng.integers(0, len(ratios), size=(_BOOTSTRAP_RESAMPLES, len(ratios)))
    boot_medians = np.median(ratios[idx], axis=1)
    p5, p95 = np.percentile(boot_medians, [5.0, 95.0])
    half_width = 0.5 * float(p95 - p5)

    return CalcResult(
        value=kappa,
        unit="-",
        uncertainty=half_width,
        assumption_ids=("REF-01",),
        method="kappa_median_over_reference_windows",
    )


def calibrated_rf(
    results: pd.DataFrame,
    kappa_result: CalcResult | None,
) -> pd.DataFrame:
    """Compute calibrated ``u_clean_cal_w_m2k`` and ``rf_cal_m2kw`` (or relative mode).

    In ``"relative"`` mode (``kappa_result is None``), ``rf_cal_m2kw`` is
    defined as ``rf_phys_m2kw - rf_phys_first_steady`` so the first steady row
    starts at zero. Negative values are never clipped.
    """
    out = results.copy()
    if kappa_result is not None:
        kappa = kappa_result.value
        u_cal = kappa * out["u_clean_phys_w_m2k"].astype(float)
        rf_cal = (1.0 / out["u_act_w_m2k"].astype(float)) - (1.0 / u_cal)
        out["u_clean_cal_w_m2k"] = u_cal
        out["rf_cal_m2kw"] = rf_cal
        out["rf_mode"] = "absolute"
    else:
        steady_rf = out.loc[out["steady"].astype(bool), "rf_phys_m2kw"].dropna()
        rf_ref = float(steady_rf.iloc[0]) if not steady_rf.empty else math.nan
        out["u_clean_cal_w_m2k"] = math.nan
        out["rf_cal_m2kw"] = out["rf_phys_m2kw"].astype(float) - rf_ref
        out["rf_mode"] = "relative"
    return out


def reference_residual_drift(
    windows: Sequence[ReferenceWindow],
    kappa: CalcResult,
    tolerance: float | None = None,
) -> tuple[str, ...]:
    """Check whether recent reference windows drift beyond calibration tolerance.

    Default log-space tolerance is ``2 * half_width / kappa`` derived from
    the bootstrap half-width stored in ``kappa.uncertainty``.
    """
    if not windows:
        return ()
    if tolerance is None:
        half_width = kappa.uncertainty if kappa.uncertainty is not None else 0.0
        tol = 2.0 * half_width / max(abs(kappa.value), 1e-12)
    else:
        tol = tolerance

    recent = sorted(windows, key=lambda w: w.start)[-3:]
    residuals = [
        math.log(w.u_meas_median / (kappa.value * w.u_pred_median))
        for w in recent
    ]
    med_res = float(np.median(residuals))
    if abs(med_res) > tol:
        return ("reference_invalid",)
    return ()
