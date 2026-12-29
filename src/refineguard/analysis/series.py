"""Run-level steady-point performance evaluation across a historian time series.

This module orchestrates the pure Phase 1 physics functions row-by-row over a
validated historian DataFrame. A Python loop over rows is used because the
underlying Phase 1 physics functions are scalar and return typed ``CalcResult``
containers; runtime for 5,000 rows is benchmarked in ``tests/unit/test_series.py``
and completes well under the 60 s budget (~0.2–0.5 s).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from refineguard.config import Thresholds
from refineguard.data.steady_state import steady_mask
from refineguard.engineering.hydraulics import tube_pressure_drop
from refineguard.engineering.performance import (
    ExchangerGeometry,
    OperatingPoint,
    evaluate_steady_point,
)
from refineguard.engineering.properties import (
    CpCoefficients,
    PropertyValue,
    Provenance,
    density_from_api,
    flag_property_uncertainty,
    specific_heat_cp,
    thermal_conductivity_default,
    viscosity_walther,
)

ViscosityPoints = tuple[tuple[float, float, float], tuple[float, float, float]]

_DEFAULT_RHO_COLD_KG_M3: float = 800.0
_DEFAULT_RHO_HOT_KG_M3: float = 780.0
_DEFAULT_K_HOT_W_MK: float = 0.12
_DEFAULT_MU_HOT_PA_S: float = 0.002
_WALL_MU_FACTOR: float = 0.9  # Placeholder (HT-10 / HT-11)


def _resolve_rho_cold(
    row_rho: object,
    row_api: object,
    t_cold_bulk: float,
    rho_cold_fn: Callable[[float], PropertyValue] | None,
) -> tuple[float, tuple[str, ...], tuple[str, ...]]:
    """Resolve cold-side density with provenance and flags."""
    if row_rho is not None and isinstance(row_rho, (int, float)) and math.isfinite(float(row_rho)):
        if float(row_rho) > 0.0:
            return float(row_rho), (), ()
    if row_api is not None and isinstance(row_api, (int, float)) and math.isfinite(float(row_api)):
        if 0.0 < float(row_api) <= 80.0:
            pv = density_from_api(float(row_api), t_cold_bulk)
            return pv.value, flag_property_uncertainty(pv), (pv.assumption_id,)
    if rho_cold_fn is not None:
        pv = rho_cold_fn(t_cold_bulk)
        return pv.value, flag_property_uncertainty(pv), (pv.assumption_id,)
    pv_default = PropertyValue(
        value=_DEFAULT_RHO_COLD_KG_M3,
        unit="kg/m3",
        provenance=Provenance.DEFAULT,
        assumption_id="HT-10",
        source_note="Default cold crude density placeholder.",
    )
    return pv_default.value, flag_property_uncertainty(pv_default), ("HT-10",)


def compute_series(
    df: pd.DataFrame,
    geom: ExchangerGeometry,
    cp_coeffs: CpCoefficients,
    viscosity_points: ViscosityPoints,
    rho_cold_fn: Callable[[float], PropertyValue] | None,
    thresholds: Thresholds,
    hot_viscosity_points: ViscosityPoints | None = None,
) -> pd.DataFrame:
    """Evaluate steady-point physics for every row of a historian DataFrame.

    All rows are evaluated (including ``steady=False``) so transient behaviour
    remains auditable; downstream code filters on the ``steady`` column. Rows
    are never dropped and values are never filled.

    Output columns and units
    ------------------------
    | Column | Unit |
    |---|---|
    | ``timestamp`` | UTC datetime |
    | ``steady`` | bool |
    | ``row_critical`` | bool |
    | ``flags`` | str (comma-joined) |
    | ``q_cold_kw`` | kW |
    | ``q_hot_kw`` | kW |
    | ``balance_error_pct`` | % |
    | ``lmtd_k`` | K |
    | ``f_factor`` | - |
    | ``u_act_w_m2k`` | W/(m2·K) |
    | ``u_clean_phys_w_m2k`` | W/(m2·K) |
    | ``rf_phys_m2kw`` | m2·K/W |
    | ``h_tube_w_m2k`` | W/(m2·K) |
    | ``h_shell_w_m2k`` | W/(m2·K) |
    | ``dp_tube_kpa_pred`` | kPa |
    | ``assumption_ids`` | str (comma-joined) |
    """
    steady_col = steady_mask(df, thresholds)
    has_critical = "row_critical" in df.columns
    has_rho_cold = "rho_cold_kg_m3" in df.columns
    has_api = "api_gravity" in df.columns

    rows_out: list[dict[str, object]] = []

    for idx in range(len(df)):
        row = df.iloc[idx]
        ts = row["timestamp"]
        is_steady = bool(steady_col.iloc[idx])
        is_crit = bool(row["row_critical"]) if has_critical else False

        th_in = float(row["t_hot_in_c"])
        th_out = float(row["t_hot_out_c"])
        tc_in = float(row["t_cold_in_c"])
        tc_out = float(row["t_cold_out_c"])
        m_c = float(row["m_cold_kg_s"])
        m_h = float(row["m_hot_kg_s"])

        inputs_ok = (
            math.isfinite(th_in)
            and math.isfinite(th_out)
            and math.isfinite(tc_in)
            and math.isfinite(tc_out)
            and math.isfinite(m_c)
            and m_c > 0.0
            and math.isfinite(m_h)
            and m_h > 0.0
        )

        if not inputs_ok:
            rows_out.append(
                {
                    "timestamp": ts,
                    "steady": is_steady,
                    "row_critical": is_crit,
                    "flags": "invalid_input",
                    "q_cold_kw": math.nan,
                    "q_hot_kw": math.nan,
                    "balance_error_pct": math.nan,
                    "lmtd_k": math.nan,
                    "f_factor": math.nan,
                    "u_act_w_m2k": math.nan,
                    "u_clean_phys_w_m2k": math.nan,
                    "rf_phys_m2kw": math.nan,
                    "h_tube_w_m2k": math.nan,
                    "h_shell_w_m2k": math.nan,
                    "dp_tube_kpa_pred": math.nan,
                    "assumption_ids": "",
                }
            )
            continue

        t_cold_bulk = 0.5 * (tc_in + tc_out)
        t_hot_bulk = 0.5 * (th_in + th_out)

        cp_cold_pv = specific_heat_cp(cp_coeffs, t_cold_bulk)
        cp_hot_pv = specific_heat_cp(cp_coeffs, t_hot_bulk)
        k_cold_pv = thermal_conductivity_default(t_cold_bulk)

        rho_cold_val, rho_flags, rho_aids = _resolve_rho_cold(
            row["rho_cold_kg_m3"] if has_rho_cold else None,
            row["api_gravity"] if has_api else None,
            t_cold_bulk,
            rho_cold_fn,
        )

        mu_cold_pv = viscosity_walther(viscosity_points, t_cold_bulk, rho_cold_val)
        mu_cold_wall = mu_cold_pv.value * _WALL_MU_FACTOR  # Placeholder (HT-10)

        rho_hot_val = _DEFAULT_RHO_HOT_KG_M3  # Placeholder (HT-11)
        k_hot_val = _DEFAULT_K_HOT_W_MK  # Placeholder (HT-11)
        prop_flags: list[str] = [
            *flag_property_uncertainty(cp_cold_pv),
            *flag_property_uncertainty(k_cold_pv),
            *rho_flags,
        ]
        prop_aids: list[str] = [
            cp_cold_pv.assumption_id,
            k_cold_pv.assumption_id,
            mu_cold_pv.assumption_id,
            *rho_aids,
            "HT-10",
            "HT-11",
        ]

        if hot_viscosity_points is not None:
            mu_hot_pv = viscosity_walther(hot_viscosity_points, t_hot_bulk, rho_hot_val)
            mu_hot_bulk = mu_hot_pv.value
            prop_aids.append(mu_hot_pv.assumption_id)
        else:
            mu_hot_bulk = _DEFAULT_MU_HOT_PA_S
            prop_flags.append("default_property")
        mu_hot_wall = mu_hot_bulk * _WALL_MU_FACTOR  # Placeholder (HT-11)

        op = OperatingPoint(
            m_cold=m_c,
            m_hot=m_h,
            t_hot_in=th_in,
            t_hot_out=th_out,
            t_cold_in=tc_in,
            t_cold_out=tc_out,
            cp_cold=cp_cold_pv.value,
            cp_hot=cp_hot_pv.value,
            rho_cold=rho_cold_val,
            mu_cold_bulk=mu_cold_pv.value,
            mu_cold_wall=mu_cold_wall,
            k_cold=k_cold_pv.value,
            mu_hot_bulk=mu_hot_bulk,
            mu_hot_wall=mu_hot_wall,
            k_hot=k_hot_val,
            rho_hot=rho_hot_val,
        )

        perf = evaluate_steady_point(geom, op)
        dp_res = tube_pressure_drop(
            m_dot_per_tube=m_c / geom.n_tubes_per_pass,
            rho=rho_cold_val,
            mu=mu_cold_pv.value,
            d_inner=geom.d_inner,
            length_per_pass=geom.tube_length_per_pass,
            n_passes=geom.n_passes,
        )

        row_flags: list[str] = [*perf.flags, *dp_res.flags, *prop_flags]
        if (
            math.isfinite(perf.balance_error_pct.value)
            and abs(perf.balance_error_pct.value) > thresholds.balance_tolerance_pct
        ):
            row_flags.append("balance_suspect")

        unique_flags = tuple(dict.fromkeys(row_flags))
        all_aids = (
            *prop_aids,
            *perf.q_cold.assumption_ids,
            *perf.lmtd.assumption_ids,
            *perf.f_factor.assumption_ids,
            *perf.effectiveness.assumption_ids,
            *perf.h_tube.assumption_ids,
            *perf.h_shell.assumption_ids,
            *perf.u_clean_phys.assumption_ids,
            *dp_res.assumption_ids,
        )
        unique_aids = tuple(dict.fromkeys(a for a in all_aids if a))

        rows_out.append(
            {
                "timestamp": ts,
                "steady": is_steady,
                "row_critical": is_crit,
                "flags": ",".join(unique_flags),
                "q_cold_kw": perf.q_cold.value / 1000.0,
                "q_hot_kw": perf.q_hot.value / 1000.0,
                "balance_error_pct": perf.balance_error_pct.value,
                "lmtd_k": perf.lmtd.value,
                "f_factor": perf.f_factor.value,
                "u_act_w_m2k": perf.u_act.value,
                "u_clean_phys_w_m2k": perf.u_clean_phys.value,
                "rf_phys_m2kw": perf.rf_phys.value,
                "h_tube_w_m2k": perf.h_tube.value,
                "h_shell_w_m2k": perf.h_shell.value,
                "dp_tube_kpa_pred": dp_res.value,
                "assumption_ids": ",".join(unique_aids),
            }
        )

    return pd.DataFrame(rows_out)


def summarize_run(results: pd.DataFrame) -> dict[str, object]:
    """Summarize counts and steady-state medians from a ``compute_series`` table."""
    steady_df = results[results["steady"].astype(bool)]
    u_steady = steady_df["u_act_w_m2k"].dropna()
    rf_steady = steady_df["rf_phys_m2kw"].dropna()

    median_u = float(np.median(u_steady)) if not u_steady.empty else math.nan
    median_rf = float(np.median(rf_steady)) if not rf_steady.empty else math.nan

    return {
        "n_rows": int(len(results)),
        "n_steady": int(results["steady"].astype(bool).sum()),
        "n_critical": int(results["row_critical"].astype(bool).sum()),
        "n_flagged_balance_suspect": int(
            results["flags"].astype(str).str.contains("balance_suspect", na=False).sum()
        ),
        "median_u_act_w_m2k": median_u,
        "median_rf_phys_uncalibrated_m2kw": median_rf,
    }
