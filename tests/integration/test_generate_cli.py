"""Integration tests for the synthetic dataset generation CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from refineguard.data.loader import load_historian_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_NORMAL = PROJECT_ROOT / "configs" / "scenarios" / "normal_operation.yaml"


def test_generate_cli_outputs_and_determinism(tmp_path: Path) -> None:
    sample_dir = tmp_path / "sample"
    truth_dir = tmp_path / "truth"

    cmd = [
        sys.executable,
        "-m",
        "refineguard.synthetic.generate",
        "--scenario",
        str(SCENARIO_NORMAL),
        "--out",
        str(sample_dir),
        "--truth-out",
        str(truth_dir),
    ]
    res1 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert "wrote" in res1.stdout

    obs_path = sample_dir / "normal_operation_observed.csv"
    manifest_path = sample_dir / "normal_operation_manifest.json"
    truth_path = truth_dir / "normal_operation_truth.parquet"

    assert obs_path.exists()
    assert manifest_path.exists()
    assert truth_path.exists()
    assert not (sample_dir / "normal_operation_truth.parquet").exists()

    df = load_historian_csv(obs_path)
    assert len(df) == 120 * 24

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_disclaimer"] == "Synthetic scenario. Not plant data."
    assert manifest["scenario"] == "normal_operation"
    assert len(manifest["truth_param_hash"]) == 64

    bytes1 = obs_path.read_bytes()
    subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    bytes2 = obs_path.read_bytes()
    assert bytes1 == bytes2
