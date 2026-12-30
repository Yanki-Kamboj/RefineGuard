"""Phase 7 validation gate test: checks existence, structure, and pre-registration timing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = PROJECT_ROOT / "docs" / "validation" / "phase7_results.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "validation" / "phase7_report.md"
CRITERIA_PATH = PROJECT_ROOT / "docs" / "synthetic_acceptance_criteria.md"

_ALLOWED_STATUSES = {"pass", "fail", "deferred", "not applicable"}
_REQUIRED_HEADINGS = (
    "## 1. Scope",
    "## 2. Pre-registration Reference",
    "## 3. Data Integrity Order",
    "## 4. Results Table",
    "## 5. Scenario-Level Results",
    "## 6. Failures and Deviations",
    "## 7. Sensitivity to Assumptions",
    "## 8. What This Does NOT Prove",
    "## 9. Open Items",
    "## 10. Decision",
)


def test_phase7_artifacts_exist_and_structured() -> None:
    assert RESULTS_PATH.is_file(), f"Missing {RESULTS_PATH}"
    assert REPORT_PATH.is_file(), f"Missing {REPORT_PATH}"

    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert "criteria" in data and len(data["criteria"]) >= 4
    for item in data["criteria"]:
        assert item["status"] in _ALLOWED_STATUSES

    assert "scenarios" in data
    for scen in (
        "normal_operation",
        "gradual_fouling",
        "cleaning_partial",
        "sensor_drift_no_fouling",
    ):
        assert scen in data["scenarios"]

    report_text = REPORT_PATH.read_text(encoding="utf-8")
    for heading in _REQUIRED_HEADINGS:
        assert heading in report_text, f"Missing report heading: {heading}"


def test_phase7_criteria_preregistered_before_results() -> None:
    assert CRITERIA_PATH.is_file(), f"Missing {CRITERIA_PATH}"
    assert RESULTS_PATH.is_file(), f"Missing {RESULTS_PATH}"

    criteria_text = CRITERIA_PATH.read_text(encoding="utf-8")
    assert "Phase 7 Economics Pre-Registered Criteria (2026-12-30)" in criteria_text

    try:
        crit_proc = subprocess.run(
            ["git", "log", "-1", "--format=%ct", "--", str(CRITERIA_PATH)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git executable not available to compare commit timestamps")

    if crit_proc.returncode != 0 or not crit_proc.stdout.strip():
        pytest.skip("git commit timestamp unavailable for criteria file")

    criteria_ts = int(crit_proc.stdout.strip())

    res_proc = subprocess.run(
        ["git", "log", "-1", "--format=%ct", "--", str(RESULTS_PATH)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res_proc.returncode == 0 and res_proc.stdout.strip():
        results_ts = float(int(res_proc.stdout.strip()))
    else:
        results_ts = RESULTS_PATH.stat().st_mtime

    assert criteria_ts <= results_ts, (
        f"Pre-registered criteria timestamp ({criteria_ts}) is not before "
        f"phase7_results.json timestamp ({results_ts})"
    )
