"""Unit tests for pure Overview view-model logic and display-contract enforcement."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from app.components.overview_logic import build_overview_view_model
from refineguard.api.errors import DisplayContractError


def _valid_payload() -> dict[str, Any]:
    win = "2026-01-01T00:00:00+00:00..2026-01-02T00:00:00+00:00"
    return {
        "status": "complete",
        "run_id": 1,
        "mode": "relative",
        "kappa": {
            "kappa": {
                "value": None,
                "unit": "-",
                "classification": "diagnosed",
                "assumption_ids": ["REF-01"],
                "data_window": win,
            },
            "n_windows": {
                "value": 0,
                "unit": "windows",
                "classification": "diagnosed",
                "data_window": win,
            },
        },
        "rf_series": {
            "timestamps": ["2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00"],
            "rf_p5": {"values": [-1e-5, 0.0], "unit": "m²·K/W", "classification": "estimated"},
            "rf_p95": {"values": [1e-5, 2e-5], "unit": "m²·K/W", "classification": "estimated"},
            "latest_rf": {
                "value": 1e-5,
                "unit": "m²·K/W",
                "classification": "calculated",
                "interval_p5": 0.0,
                "interval_p95": 2e-5,
                "data_window": win,
            },
            "latest_u_act": {
                "value": 450.0,
                "unit": "W/(m²·K)",
                "classification": "calculated",
                "data_window": win,
            },
        },
        "data_window": {
            "start": "2026-01-01T00:00:00+00:00",
            "end": "2026-01-02T00:00:00+00:00",
        },
        "flags_summary": {
            "diagnosis_counts": {
                "normal_variation": {
                    "value": 2,
                    "unit": "rows",
                    "classification": "diagnosed",
                    "data_window": win,
                }
            }
        },
    }


def _steady_items() -> list[dict[str, Any]]:
    return [
        {
            "timestamp": "2026-01-01T00:00:00+00:00",
            "steady": True,
            "rf_cal_m2kw": 0.0,
            "u_act_w_m2k": 450.0,
            "diagnosis_class": "normal_variation",
            "flags": "",
        },
        {
            "timestamp": "2026-01-01T01:00:00+00:00",
            "steady": True,
            "rf_cal_m2kw": 1e-5,
            "u_act_w_m2k": 448.0,
            "diagnosis_class": "normal_variation",
            "flags": "",
        },
    ]


def test_overview_view_model_builds_display_contract_kpis() -> None:
    vm = build_overview_view_model(
        exchanger_id="E-101A",
        payload=_valid_payload(),
        steady_items=_steady_items(),
        total_steady_items=2,
        register={"REF-01": {"status": "assumed"}, "HT-01": {"status": "assumed"}},
    )
    assert "E-101A" in vm["header"]
    assert "Relative R_f" in vm["mode_badge"]
    assert "[calculated]" in vm["kpis"]["latest_rf"]["value"]
    assert "m²·K/W" in vm["kpis"]["latest_rf"]["value"]
    assert "100.0 %" in vm["kpis"]["balance_pass"]["value"]
    assert len(vm["steady_df"]) == 2
    assert vm["truncated"] is False


def test_overview_view_model_raises_when_unit_missing() -> None:
    bad = copy.deepcopy(_valid_payload())
    del bad["rf_series"]["latest_rf"]["unit"]
    with pytest.raises(DisplayContractError, match="unit"):
        build_overview_view_model(
            exchanger_id="E-101A",
            payload=bad,
            steady_items=_steady_items(),
            total_steady_items=2,
            register={},
        )
