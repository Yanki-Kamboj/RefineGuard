"""Display-contract formatters and assertions (pure functions, no Streamlit calls)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from refineguard.api.errors import DisplayContractError
from refineguard.config import load_assumptions

_VALID_CLASSIFICATIONS = frozenset(
    {"measured", "calculated", "estimated", "predicted", "diagnosed"}
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ASSUMPTIONS_PATH = _REPO_ROOT / "configs" / "assumptions.yaml"


def _format_scalar(value: float, decimals: int) -> str:
    abs_val = abs(value)
    if abs_val > 0.0 and (abs_val < 1e-3 or abs_val > 1e4):
        sci_prec = max(0, decimals - 1)
        return f"{value:.{sci_prec}e}"
    return f"{value:.{decimals}f}"


def assert_display_contract(vm: Mapping[str, Any]) -> None:
    """Validate that a numeric ValueWithMeta dict includes unit, classification, and window."""
    unit = vm.get("unit")
    classification = vm.get("classification")
    data_window = vm.get("data_window")
    if not isinstance(unit, str) or not unit.strip():
        raise DisplayContractError("Display contract violation: missing or empty 'unit'.")
    if not isinstance(classification, str) or classification not in _VALID_CLASSIFICATIONS:
        raise DisplayContractError(
            f"Display contract violation: invalid or missing classification {classification!r}."
        )
    if not isinstance(data_window, str) or not data_window.strip():
        raise DisplayContractError("Display contract violation: missing or empty 'data_window'.")


def format_value(vm: Mapping[str, Any], decimals: int = 3) -> str:
    """Format a ValueWithMeta mapping as ``'<value> <unit> [<classification>]'``."""
    unit = str(vm.get("unit", "")).strip()
    classification = str(vm.get("classification", "")).strip()
    raw = vm.get("value")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return f"unavailable {unit} [{classification}]".strip()
    fval = float(raw)
    if not math.isfinite(fval):
        return f"unavailable {unit} [{classification}]".strip()
    formatted = _format_scalar(fval, decimals)
    return f"{formatted} {unit} [{classification}]"


def format_interval(vm: Mapping[str, Any], decimals: int = 3) -> str:
    """Format ``[P5, P95]`` interval bounds or report unavailable."""
    p5 = vm.get("interval_p5")
    p95 = vm.get("interval_p95")
    if (
        p5 is None
        or p95 is None
        or isinstance(p5, bool)
        or isinstance(p95, bool)
        or not isinstance(p5, (int, float))
        or not isinstance(p95, (int, float))
    ):
        return "interval not available"
    fp5 = float(p5)
    fp95 = float(p95)
    if not (math.isfinite(fp5) and math.isfinite(fp95)):
        return "interval not available"
    unit = str(vm.get("unit", "")).strip()
    s5 = _format_scalar(fp5, decimals)
    s95 = _format_scalar(fp95, decimals)
    return f"[{s5}, {s95}] {unit}".strip()


def load_register(path: Path | None = None) -> dict[str, dict[str, object]]:
    """Load the assumptions register via the Phase 2 loader."""
    res: dict[str, dict[str, object]] = load_assumptions(path or _DEFAULT_ASSUMPTIONS_PATH)
    return res


def assumption_text(
    vm: Mapping[str, Any],
    register: Mapping[str, Mapping[str, Any]],
) -> str:
    """Format assumption IDs referenced by ``vm`` with their register statuses."""
    raw_ids = vm.get("assumption_ids", [])
    if not isinstance(raw_ids, list) or not raw_ids:
        return "Assumptions: none"
    parts: list[str] = []
    for aid in raw_ids:
        aid_str = str(aid)
        entry = register.get(aid_str)
        status = str(entry.get("status", "unknown")) if entry is not None else "unregistered"
        parts.append(f"{aid_str} ({status})")
    return "Assumptions: " + ", ".join(parts)


def mode_badge(mode: str, n_windows: int | str = "n") -> str:
    """Return exact mode badge text for ``absolute`` or ``relative`` calibration mode."""
    if mode == "absolute":
        return f"Absolute R_f (reference windows: {n_windows})"
    if mode == "relative":
        return "Relative R_f: change since first steady window. No absolute claim."
    return f"Unknown mode: {mode}"
