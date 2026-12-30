"""Pure view-model helpers for Performance & Fouling Evidence (no Streamlit calls)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from app.components.banners import forbidden_word_check
from app.components.display import assert_display_contract


def balance_summary(
    steady_df: pd.DataFrame,
    tolerance_pct: float = 5.0,
    data_window: str = "unknown",
) -> dict[str, Any]:
    """Summarize energy-balance tolerance pass counts and median error on steady rows."""
    if steady_df.empty or "balance_error_pct" not in steady_df.columns:
        valid = np.array([], dtype=np.float64)
    else:
        sub = (
            steady_df[steady_df["steady"].astype(bool)]
            if "steady" in steady_df.columns
            else steady_df
        )
        valid = sub["balance_error_pct"].dropna().to_numpy(dtype=np.float64)
        valid = valid[np.isfinite(valid)]

    total_count = int(valid.size)
    if total_count == 0:
        within_count = 0
        pass_pct = math.nan
        median_err = math.nan
    else:
        within_count = int(np.sum(np.abs(valid) <= tolerance_pct))
        pass_pct = 100.0 * float(within_count) / float(total_count)
        median_err = float(np.median(valid))

    assump = ["ENERGY-01"]
    return {
        "within_count": {
            "value": within_count,
            "unit": "rows",
            "classification": "calculated",
            "assumption_ids": assump,
            "data_window": data_window,
        },
        "total_count": {
            "value": total_count,
            "unit": "rows",
            "classification": "calculated",
            "assumption_ids": assump,
            "data_window": data_window,
        },
        "pass_pct": {
            "value": pass_pct if math.isfinite(pass_pct) else None,
            "raw_value": pass_pct,
            "unit": "%",
            "classification": "calculated",
            "assumption_ids": assump,
            "data_window": data_window,
        },
        "median_error_pct": {
            "value": median_err if math.isfinite(median_err) else None,
            "raw_value": median_err,
            "unit": "%",
            "classification": "calculated",
            "assumption_ids": assump,
            "data_window": data_window,
        },
    }


def reference_table(
    windows: Sequence[Mapping[str, Any]],
    data_window: str = "unknown",
) -> list[dict[str, Any]]:
    """Normalize reference-window rows preserving input order."""
    rows: list[dict[str, Any]] = []
    for win in windows:
        raw_ratio = win.get("ratio")
        if isinstance(raw_ratio, Mapping):
            ratio_vm: dict[str, Any] = dict(raw_ratio)
            ratio_vm.setdefault("unit", "-")
            ratio_vm["classification"] = "estimated"
            ratio_vm.setdefault("assumption_ids", ["REF-01"])
            ratio_vm.setdefault("data_window", data_window)
        else:
            ratio_vm = {
                "value": float(raw_ratio) if raw_ratio is not None else None,
                "unit": "-",
                "classification": "estimated",
                "assumption_ids": ["REF-01"],
                "data_window": data_window,
            }
        assert_display_contract(ratio_vm)

        reason_text = str(win.get("reason", ""))
        forbidden_word_check(reason_text)

        rows.append(
            {
                "start": str(win.get("start", "")),
                "end": str(win.get("end", "")),
                "n_steady": int(win.get("n_steady", 0)),
                "ratio": ratio_vm,
                "mk_p_value": float(win.get("mk_p_value", 1.0)),
                "accepted": bool(win.get("accepted", False)),
                "reason": reason_text,
            }
        )
    return rows


def forecast_panel(forecast: Mapping[str, Any]) -> dict[str, Any]:
    """Build display-ready forecast evidence panel enforcing forbidden-word rules."""
    state = str(forecast.get("state", "suppressed"))
    physics_model = str(forecast.get("physics_model", "none"))
    raw_reasons = forecast.get("reasons", [])
    reasons = [str(r) for r in raw_reasons] if isinstance(raw_reasons, Sequence) else []
    for r in reasons:
        forbidden_word_check(r)

    data_window = str(forecast.get("data_window", "unknown"))

    if state == "supported":
        a_raw = dict(forecast.get("a_fit") or {})
        b_raw = dict(forecast.get("b_fit") or {})
        a_vm: dict[str, Any] = {
            **a_raw,
            "unit": str(a_raw.get("unit", "m²·K/(W·h)")),
            "classification": "estimated",
            "assumption_ids": list(a_raw.get("assumption_ids", ["HT-01", "REF-01"])),
            "data_window": str(a_raw.get("data_window", data_window)),
        }
        b_vm: dict[str, Any] = {
            **b_raw,
            "unit": str(b_raw.get("unit", "1/h")),
            "classification": "estimated",
            "assumption_ids": list(b_raw.get("assumption_ids", ["HT-01", "REF-01"])),
            "data_window": str(b_raw.get("data_window", data_window)),
        }
        assert_display_contract(a_vm)
        assert_display_contract(b_vm)
        note = "Kern-Seaton model: dR/dt = a - b*R (90% parameter-only intervals)."
        forbidden_word_check(note)
        return {
            "state": state,
            "physics_model": physics_model,
            "reasons": reasons,
            "note": note,
            "a_fit": a_vm,
            "b_fit": b_vm,
        }

    note = (
        "Benchmark only: physics fouling projection withheld because gating criteria failed."
        if state == "benchmark_only"
        else "Physics fouling forecast suppressed until minimum steady history and gates pass."
    )
    forbidden_word_check(note)
    return {
        "state": state,
        "physics_model": physics_model,
        "reasons": reasons,
        "note": note,
        "a_fit": None,
        "b_fit": None,
    }


def uncertainty_note(dashboard: Mapping[str, Any]) -> str:
    """Return one-paragraph explanation of the P5-P95 Monte Carlo uncertainty band."""
    mode = str(dashboard.get("mode", "relative"))
    text = (
        f"Current calibration mode is '{mode}'. When calibrated in absolute mode, the R_f "
        "uncertainty band (P5 to P95) is propagated via Monte Carlo over measured flow/temperature "
        "inputs and heat-transfer model-form uncertainty, where the shell-side Kern correlation "
        "(HT-07, lognormal sigma=0.15) dominates overall thermal resistance width."
    )
    forbidden_word_check(text)
    return text
