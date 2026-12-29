"""Phase 5 validation gate tests (checks existence and structure of evidence)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_JSON = PROJECT_ROOT / "docs" / "validation" / "phase5_results.json"
REPORT_MD = PROJECT_ROOT / "docs" / "validation" / "phase5_report.md"


def test_phase5_results_json_structure() -> None:
    assert RESULTS_JSON.exists(), "docs/validation/phase5_results.json missing"
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for scenario in (
        "normal_operation",
        "gradual_fouling",
        "cleaning_partial",
        "sensor_drift_no_fouling",
    ):
        assert scenario in data
        criteria = data[scenario]["criteria"]
        assert len(criteria) >= 1
        for item in criteria:
            assert item["status"] in {"pass", "fail", "deferred"}


def test_phase5_report_sections_present() -> None:
    assert REPORT_MD.exists(), "docs/validation/phase5_report.md missing"
    text = REPORT_MD.read_text(encoding="utf-8")
    for heading in (
        "Scope of Phase 5",
        "Synthetic data",
        "Results table per scenario",
        "Failures and deviations",
        "What this does NOT prove",
        "Open items",
        "Decision",
    ):
        assert heading in text, f"Missing report heading: {heading}"
