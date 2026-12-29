"""Exchanger geometry loading from YAML configuration files.

This module is the I/O boundary for exchanger configuration: it reads YAML
and constructs typed engineering objects. The physics layer never imports
this module (that would create a circular dependency); pure geometry helpers
live in ``refineguard.engineering.geometry``.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from refineguard.engineering.geometry import shell_flow_area
from refineguard.engineering.performance import ExchangerGeometry

__all__ = ["load_exchanger", "shell_flow_area"]


def load_exchanger(path: Path) -> ExchangerGeometry:
    """Load an :class:`ExchangerGeometry` from a YAML file.

    Parameters
    ----------
    path : Path
        Path to a YAML file with a top-level ``"exchanger"`` mapping whose
        keys exactly match the ``ExchangerGeometry`` constructor fields. A
        ``"source"`` key under ``exchanger`` documents data provenance and is
        treated as metadata (it is not part of the geometry model).

    Returns
    -------
    ExchangerGeometry
        Validated geometry object (validation runs in ``__post_init__``).

    Raises
    ------
    ValueError
        If the file has no ``"exchanger"`` mapping, contains unknown keys,
        or is missing required keys. The message names the offending key(s).
    """
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "exchanger" not in data:
        raise ValueError(f"Exchanger file {path} must contain a top-level 'exchanger' mapping.")

    exchanger: Any = data["exchanger"]
    if not isinstance(exchanger, dict):
        raise ValueError(f"The 'exchanger' entry in {path} must be a mapping.")

    entry: dict[str, Any] = {str(key): value for key, value in exchanger.items()}
    # 'source' documents data provenance; it is metadata, not geometry.
    entry.pop("source", None)

    valid_names = {f.name for f in fields(ExchangerGeometry)}
    unknown = sorted(key for key in entry if key not in valid_names)
    if unknown:
        raise ValueError(f"Unknown exchanger key(s) in {path}: {unknown}")
    missing = sorted(key for key in valid_names if key not in entry)
    if missing:
        raise ValueError(f"Missing exchanger key(s) in {path}: {missing}")

    return ExchangerGeometry(**entry)
