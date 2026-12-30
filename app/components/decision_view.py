"""Pure view-model helpers for Cleaning Decision Support (no Streamlit calls)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from app.components.banners import forbidden_word_check
from app.components.display import assert_display_contract

INPUT_LABELS: dict[str, str] = {
    "fuel_price_per_gj": "Fuel price",
    "c_clean": "Direct cleaning cost",
    "downtime_h": "Cleaning downtime",
    "margin_per_h": "Lost throughput margin",
    "eta_clean": "Cleaning effectiveness",
    "b_growth": "Fouling growth rate b",
    "furnace_efficiency": "Furnace thermal efficiency",
}

_DECISION_DISCLAIMER_TEXT = (
    "This is decision support for engineering review. It does not issue operating or "
    "maintenance instructions. Results depend on the assumptions listed and on the "
    "economic inputs supplied by the user."
)


def _finite_or_none(val: object) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def options_table(decision: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build normalized option comparison rows for continue, clean_now, and clean_later."""
    data_window = str(decision.get("data_window", "unknown"))
    interval_label = str(decision.get("interval_label", "P10-P90"))
    raw_opts = decision.get("options", {})
    opts_map = dict(raw_opts) if isinstance(raw_opts, Mapping) else {}
    assump_ids = [str(a) for a in decision.get("assumption_ids", ["ECON-01", "ECON-02"])]

    rows: list[dict[str, Any]] = []
    for key in ("continue", "clean_now", "clean_later"):
        raw = dict(opts_map.get(key, {})) if isinstance(opts_map.get(key), Mapping) else {}
        name = str(raw.get("name", key))
        exp_val = _finite_or_none(raw.get("expected_cost"))
        p10_val = _finite_or_none(raw.get("p10"))
        p90_val = _finite_or_none(raw.get("p90"))

        cost_vm: dict[str, Any] = {
            "value": exp_val,
            "unit": "currency",
            "classification": "predicted",
            "assumption_ids": assump_ids,
            "data_window": data_window,
        }
        assert_display_contract(cost_vm)

        if exp_val is None:
            status_flag = "not applicable"
            explanation = str(
                raw.get("explanation")
                or "Not applicable: no finite expected cost or interior optimum within horizon."
            )
            interval_text = f"{interval_label}: not available"
        else:
            status_flag = "evaluated"
            explanation = str(raw.get("explanation") or "Evaluated over decision horizon.")
            if p10_val is not None and p90_val is not None:
                interval_text = f"{interval_label}: [{p10_val:.0f}, {p90_val:.0f}] currency"
            else:
                interval_text = f"{interval_label}: not computed"

        forbidden_word_check(name)
        forbidden_word_check(explanation)

        rows.append(
            {
                "key": key,
                "name": name,
                "expected_cost": cost_vm,
                "p10": p10_val,
                "p90": p90_val,
                "interval_label": interval_label,
                "interval_text": interval_text,
                "status_flag": status_flag,
                "explanation": explanation,
            }
        )
    return rows


def sensitivity_table(decision: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build Spearman sensitivity ranking sorted by ``|rho|`` descending."""
    data_window = str(decision.get("data_window", "unknown"))
    raw_ranking = decision.get("spearman_ranking", [])
    assump_ids = ["ECON-03", "ECON-04", "ECON-05", "ECON-06", "ECON-07", "ECON-08"]

    parsed: list[tuple[str, float]] = []
    if isinstance(raw_ranking, Sequence):
        for item in raw_ranking:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                rho_val = _finite_or_none(item[1])
                if rho_val is not None:
                    parsed.append((str(item[0]), rho_val))
            elif isinstance(item, Mapping):
                rho_val = _finite_or_none(item.get("rho"))
                if rho_val is not None:
                    parsed.append((str(item.get("name", "")), rho_val))

    parsed.sort(key=lambda pair: abs(pair[1]), reverse=True)
    rows: list[dict[str, Any]] = []
    for input_key, rho_val in parsed:
        label = INPUT_LABELS.get(input_key, input_key)
        forbidden_word_check(label)
        rho_vm: dict[str, Any] = {
            "value": rho_val,
            "unit": "-",
            "classification": "calculated",
            "assumption_ids": assump_ids,
            "data_window": data_window,
        }
        assert_display_contract(rho_vm)
        rows.append({"input_key": input_key, "label": label, "rho": rho_vm})
    return rows


def recommendation_panel(decision: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and assemble recommendation state, text, reasons, and key numbers."""
    state = str(decision.get("recommendation_state", "suppressed"))
    text = str(decision.get("recommendation_text", ""))
    forbidden_word_check(state)
    forbidden_word_check(text)

    raw_reasons = decision.get("reasons", [])
    reasons = [str(r) for r in raw_reasons] if isinstance(raw_reasons, Sequence) else []
    for r in reasons:
        forbidden_word_check(r)

    data_window = str(decision.get("data_window", "unknown"))
    interval_label = str(decision.get("interval_label", "P10-P90"))

    def _norm_vm(
        key: str, *, default_unit: str, default_cls: str, default_assump: list[str]
    ) -> dict[str, Any]:
        raw = decision.get(key)
        if isinstance(raw, Mapping):
            vm: dict[str, Any] = dict(raw)
        else:
            vm = {"value": _finite_or_none(raw)}
        vm["value"] = _finite_or_none(vm.get("value"))
        vm.setdefault("unit", default_unit)
        vm.setdefault("classification", default_cls)
        vm.setdefault("assumption_ids", default_assump)
        vm.setdefault("data_window", data_window)
        assert_display_contract(vm)
        return vm

    p_clean_vm = _norm_vm(
        "p_clean_better",
        default_unit="-",
        default_cls="estimated",
        default_assump=["ECON-03", "ECON-07"],
    )
    p_clean_interval = (
        "not computed" if p_clean_vm["value"] is None else f"{interval_label} basis"
    )

    b_star_vm = _norm_vm(
        "b_star",
        default_unit="1/h",
        default_cls="calculated",
        default_assump=["ECON-01", "ECON-02"],
    )
    b_fitted_vm = _norm_vm(
        "b_fitted",
        default_unit="1/h",
        default_cls="estimated",
        default_assump=["HT-01", "REF-01"],
    )
    dj_p50_vm = _norm_vm(
        "delta_j_p50",
        default_unit="currency",
        default_cls="estimated",
        default_assump=["ECON-01", "ECON-02"],
    )

    badge_level = "warning" if state == "candidate_for_review" else "info"
    return {
        "state": state,
        "badge_level": badge_level,
        "text": text,
        "reasons": reasons,
        "p_clean_better": p_clean_vm,
        "p_clean_interval": p_clean_interval,
        "b_star": b_star_vm,
        "b_fitted": b_fitted_vm,
        "delta_j_p50": dj_p50_vm,
    }


def assumptions_panel(
    decision: Mapping[str, Any],
    register: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expand assumption IDs against ``configs/assumptions.yaml``; raise KeyError if unknown."""
    data_window = str(decision.get("data_window", "unknown"))
    raw_ids = decision.get("assumption_ids", [])
    rows: list[dict[str, Any]] = []
    for aid in raw_ids:
        aid_str = str(aid)
        if aid_str not in register:
            raise KeyError(f"Unknown assumption ID {aid_str!r} not found in register.")
        entry = register[aid_str]
        raw_val = entry.get("value")
        unit = str(entry.get("unit", "-"))
        status = str(entry.get("status", "assumed"))
        source = str(entry.get("source", ""))
        forbidden_word_check(source)

        val_vm: dict[str, Any] = {
            "value": _finite_or_none(raw_val),
            "unit": unit,
            "classification": "estimated",
            "assumption_ids": [aid_str],
            "data_window": data_window,
        }
        assert_display_contract(val_vm)

        rows.append(
            {
                "assumption_id": aid_str,
                "value": val_vm,
                "unit": unit,
                "status": status,
                "source": source,
            }
        )
    return rows


def decision_disclaimer() -> str:
    """Return fixed decision-support disclaimer text verified against forbidden words."""
    forbidden_word_check(_DECISION_DISCLAIMER_TEXT)
    return _DECISION_DISCLAIMER_TEXT
