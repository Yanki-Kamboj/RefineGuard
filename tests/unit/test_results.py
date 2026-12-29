"""Unit tests for CalcResult."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from refineguard.engineering.results import CalcResult


def test_construction_defaults() -> None:
    res = CalcResult(value=42.0, unit="W")
    assert res.value == 42.0
    assert res.unit == "W"
    assert res.uncertainty is None
    assert res.flags == ()
    assert res.assumption_ids == ()
    assert res.method == ""


def test_immutability() -> None:
    res = CalcResult(value=10.0, unit="K")
    with pytest.raises(FrozenInstanceError):
        res.value = 20.0  # type: ignore[misc]


def test_with_flag_returns_new_object() -> None:
    orig = CalcResult(
        value=100.0,
        unit="W",
        uncertainty=5.0,
        flags=("info",),
        assumption_ids=("A-01",),
        method="test_method",
    )
    updated = orig.with_flag("low_F")
    assert updated is not orig
    assert orig.flags == ("info",)
    assert updated.flags == ("info", "low_F")
    assert updated.value == orig.value
    assert updated.unit == orig.unit
    assert updated.uncertainty == orig.uncertainty
    assert updated.assumption_ids == orig.assumption_ids
    assert updated.method == orig.method


@pytest.mark.parametrize(
    "flag",
    ["invalid", "unsupported_regime", "temperature_cross", "nan"],
)
def test_is_valid_false_for_invalidating_flags(flag: str) -> None:
    res = CalcResult(value=float("nan"), unit="K", flags=(flag,))
    assert res.is_valid() is False


def test_is_valid_true_for_empty_and_informational_flags() -> None:
    assert CalcResult(value=1.0, unit="K").is_valid() is True
    assert CalcResult(value=1.0, unit="K", flags=("low_F", "negative_rf")).is_valid() is True
