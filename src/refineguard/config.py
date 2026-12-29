"""Configuration loading and validation for RefineGuard.

This module keeps the configuration layer separate from the physics: it only
reads and validates YAML files and returns typed containers or plain dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

_ASSUMPTION_REQUIRED_KEYS: tuple[str, ...] = (
    "value",
    "unit",
    "status",
    "source",
    "description",
)
_VALID_STATUSES: frozenset[str] = frozenset(
    {"assumed", "datasheet", "measured", "verified", "default"}
)


@dataclass(frozen=True)
class Thresholds:
    """Operational and statistical thresholds used across RefineGuard."""

    f_warn: float = 0.80
    f_limit: float = 0.75
    balance_tolerance_pct: float = 5.0
    geometry_area_tolerance: float = 0.02
    steady_flow_rel: float = 0.02
    steady_temp_rate_c_per_h: float = 0.2
    steady_min_hours: float = 4.0
    reference_min_windows: int = 5
    reference_post_clean_hours: float = 72.0
    reference_min_steady_hours: float = 48.0
    mc_samples: int = 5000
    mc_convergence_tol: float = 0.02
    forecast_min_days: int = 60
    forecast_envelope_rel: float = 0.20
    economics_horizon_days: int = 90
    rf_negative_tol_sigma: float = 1.0
    stuck_window_hours: float = 6.0
    temp_min_c: float = -50.0
    temp_max_c: float = 500.0
    flow_max_kg_s: float = 500.0


def load_thresholds(path: Path) -> Thresholds:
    """Load threshold configuration from a YAML file.

    Parameters
    ----------
    path : Path
        Path to a YAML mapping whose keys must match the ``Thresholds``
        dataclass fields exactly.

    Returns
    -------
    Thresholds
        Frozen thresholds container. Keys absent from the file use the
        dataclass defaults.

    Raises
    ------
    ValueError
        If the file does not contain a mapping or contains unknown keys. The
        message names the offending key(s).
    """
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return Thresholds()
    if not isinstance(data, dict):
        raise ValueError(
            f"Thresholds file {path} must contain a mapping, got {type(data).__name__}"
        )

    data_map: dict[str, Any] = {str(key): value for key, value in data.items()}
    valid_names = {f.name for f in fields(Thresholds)}
    unknown = sorted(key for key in data_map if key not in valid_names)
    if unknown:
        raise ValueError(f"Unknown threshold key(s) in {path}: {unknown}")
    return Thresholds(**data_map)


def load_assumptions(path: Path) -> dict[str, dict[str, object]]:
    """Load and validate the machine-readable assumptions register.

    Parameters
    ----------
    path : Path
        Path to ``configs/assumptions.yaml``: a mapping of assumption IDs to
        entries.

    Returns
    -------
    dict[str, dict[str, object]]
        Mapping of assumption ID to its entry. Every entry is validated to
        contain the keys ``value``, ``unit``, ``status``, ``source``, and
        ``description``, with ``status`` in ``{"assumed", "datasheet",
        "measured", "verified", "default"}``.

    Raises
    ------
    ValueError
        If the file is not a non-empty mapping of IDs to entries, an entry is
        missing a required key, or a status value is invalid.
    """
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"Assumptions file {path} must contain a non-empty mapping of IDs to entries."
        )

    result: dict[str, dict[str, object]] = {}
    for aid, entry in data.items():
        aid_str = str(aid)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Assumption {aid_str} must be a mapping with keys "
                f"{list(_ASSUMPTION_REQUIRED_KEYS)}."
            )
        entry_map: dict[str, object] = {str(key): value for key, value in entry.items()}
        missing = [key for key in _ASSUMPTION_REQUIRED_KEYS if key not in entry_map]
        if missing:
            raise ValueError(f"Assumption {aid_str} is missing key(s): {missing}")
        status = entry_map["status"]
        if status not in _VALID_STATUSES:
            raise ValueError(
                f"Assumption {aid_str} has invalid status {status!r}; "
                f"must be one of {sorted(_VALID_STATUSES)}."
            )
        result[aid_str] = entry_map
    return result


def assumption(assumptions: dict[str, dict[str, object]], aid: str) -> dict[str, object]:
    """Return the register entry for assumption ID ``aid``.

    Parameters
    ----------
    assumptions : dict[str, dict[str, object]]
        Register loaded by :func:`load_assumptions`.
    aid : str
        Assumption ID (e.g. ``"HT-06"``).

    Returns
    -------
    dict[str, object]
        The entry for ``aid``.

    Raises
    ------
    KeyError
        If ``aid`` is not present. The message includes the missing ID.
    """
    if aid not in assumptions:
        raise KeyError(f"Assumption ID {aid!r} not found in the assumptions register.")
    return assumptions[aid]
