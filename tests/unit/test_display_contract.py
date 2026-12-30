"""Unit tests for UI display-contract formatters, assertions, DataSource, and banners."""

from __future__ import annotations

import pytest

from app.components.banners import (
    forbidden_word_check,
    read_disclaimer_text,
    status_banner_messages,
)
from app.components.client import DataSource
from app.components.display import (
    assert_display_contract,
    assumption_text,
    format_interval,
    format_value,
    mode_badge,
)
from refineguard.api.errors import DisplayContractError


def test_format_value_scientific_and_fixed() -> None:
    vm_sci = {
        "value": 2.9e-4,
        "unit": "m²·K/W",
        "classification": "calculated",
        "data_window": "2026-01-01..2026-02-01",
    }
    assert format_value(vm_sci) == "2.90e-04 m²·K/W [calculated]"

    vm_fixed = {
        "value": 12.5,
        "unit": "W/(m²·K)",
        "classification": "measured",
        "data_window": "2026-01-01..2026-02-01",
    }
    assert format_value(vm_fixed) == "12.500 W/(m²·K) [measured]"


def test_assert_display_contract_raises_on_missing_fields() -> None:
    complete = {
        "value": 1.2,
        "unit": "-",
        "classification": "estimated",
        "data_window": "2026-01-01..2026-02-01",
    }
    assert_display_contract(complete)

    missing_unit = {"value": 1.2, "classification": "estimated", "data_window": "w"}
    with pytest.raises(DisplayContractError, match="unit"):
        assert_display_contract(missing_unit)

    missing_class = {"value": 1.2, "unit": "-", "data_window": "w"}
    with pytest.raises(DisplayContractError, match="classification"):
        assert_display_contract(missing_class)

    missing_window = {"value": 1.2, "unit": "-", "classification": "estimated"}
    with pytest.raises(DisplayContractError, match="data_window"):
        assert_display_contract(missing_window)


def test_forbidden_word_check() -> None:
    with pytest.raises(ValueError, match="digital twin"):
        forbidden_word_check("This Digital Twin predicts fouling.")
    with pytest.raises(ValueError, match="shutdown"):
        forbidden_word_check("Recommend immediate SHUTDOWN now.")
    forbidden_word_check("candidate for engineering review")


def test_mode_badge_exact_strings() -> None:
    assert mode_badge("absolute") == "Absolute R_f (reference windows: n)"
    assert (
        mode_badge("relative")
        == "Relative R_f: change since first steady window. No absolute claim."
    )


def test_format_interval_and_assumption_text() -> None:
    assert format_interval({"value": 1.0, "unit": "m²·K/W", "interval_p5": None}) == (
        "interval not available"
    )
    txt = assumption_text(
        {"assumption_ids": ["REF-01", "HT-01"]},
        {"REF-01": {"status": "assumed"}, "HT-01": {"status": "assumed"}},
    )
    assert "REF-01 (assumed)" in txt
    assert "HT-01 (assumed)" in txt


def test_data_source_is_abstract() -> None:
    with pytest.raises(TypeError):
        DataSource()  # type: ignore[abstract]


def test_banner_helpers_without_streamlit() -> None:
    msgs = status_banner_messages({"status": "no_complete_run"})
    assert msgs == [("info", "No completed analysis. Upload data and run analysis.")]
    disclaimer = read_disclaimer_text()
    assert "validated on industrial plant data" in disclaimer.lower() or (
        "not validated on plant data" in disclaimer.lower()
    )


def test_no_forbidden_terms_in_app_directory() -> None:
    from pathlib import Path

    app_root = Path(__file__).resolve().parents[2] / "app"
    forbidden = (
        "digital twin",
        "shutdown",
        "must clean",
        "schedule",
        "accurate to",
        "predicts failure",
    )
    hits: list[str] = []
    for py_file in sorted(app_root.rglob("*.py")):
        if py_file.name == "banners.py":
            continue
        text = py_file.read_text(encoding="utf-8").lower()
        for phrase in forbidden:
            if phrase in text:
                hits.append(f"{py_file}: contains {phrase!r}")

    assert not hits, f"Forbidden UI terms found outside banners.py: {hits}"
