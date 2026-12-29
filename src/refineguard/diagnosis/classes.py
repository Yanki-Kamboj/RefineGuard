"""Diagnosis classes, constants, and typed diagnosis result container."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

MK_ALPHA: float = 0.05
MIN_TREND_DAYS: float = 30.0


class DiagnosisClass(StrEnum):
    """Canonical diagnosis categories for steady records and trends."""

    INSTRUMENT_SUSPECT = "instrument_suspect"
    OPERATIONAL_CHANGE = "operational_change"
    NORMAL_VARIATION = "normal_variation"
    POSSIBLE_FOULING = "possible_fouling"
    CONFIRMED_DETERIORATION_TREND = "confirmed_deterioration_trend"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True)
class Diagnosis:
    """Immutable rule-based diagnosis output with supporting evidence."""

    cls: DiagnosisClass
    evidence: tuple[str, ...]
    rules_fired: tuple[str, ...]
    confidence_note: str
