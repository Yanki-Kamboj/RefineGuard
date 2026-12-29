"""Phase 6 forecasting gate tests (verifies evidence structure, not outcomes)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_JSON = PROJECT_ROOT / "docs" / "validation" / "phase6_results.json"
REPORT_MD = PROJECT_ROOT / "docs" / "validation" / "phase6_report.md"


def test_phase6_results_json_structure() -> None:
    assert RESULTS_JSON.exists(), "docs/validation/phase6_results.json missing"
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
            assert item["status"] in {"pass", "fail", "deferred", "not applicable"}


def test_phase6_report_sections_and_hashes_present() -> None:
    assert REPORT_MD.exists(), "docs/validation/phase6_report.md missing"
    text = REPORT_MD.read_text(encoding="utf-8")
    for heading in (
        "Scope",
        "Pre-registration reference",
        "Data integrity order",
        "Results table",
        "Failures and deviations",
        "Limitations",
        "Decision",
    ):
        assert heading in text, f"Missing report heading: {heading}"
    assert "sha256" in text.lower() or "SHA-256" in text
