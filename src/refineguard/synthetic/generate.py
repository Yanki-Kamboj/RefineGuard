"""CLI for generating synthetic observed datasets and isolated ground-truth files."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from refineguard import __version__
from refineguard.data.geometry_io import load_exchanger
from refineguard.synthetic.scenarios import (
    apply_sensor_overrides,
    build_inputs,
    load_scenario,
)
from refineguard.synthetic.sensor_model import default_sensor_specs, observed_and_truth
from refineguard.synthetic.truth_model import simulate_truth

_DEFAULT_EXCHANGER: Path = Path("configs/exchangers/E-101A.yaml")
_DEFAULT_TRUTH_OUT: Path = Path("data/ground_truth")


def generate_dataset(
    scenario_path: Path,
    out_dir: Path,
    truth_out_dir: Path = _DEFAULT_TRUTH_OUT,
    exchanger_path: Path = _DEFAULT_EXCHANGER,
) -> tuple[Path, Path, Path]:
    """Generate observed CSV, manifest JSON, and separate truth Parquet."""
    if out_dir.resolve() == truth_out_dir.resolve():
        raise ValueError(
            "out_dir and truth_out_dir must be separate directories; "
            "truth files must never be written into the sample directory."
        )

    scenario = load_scenario(scenario_path)
    geometry = load_exchanger(exchanger_path)
    inputs = build_inputs(scenario)
    truth = simulate_truth(scenario.truth, geometry, inputs, seed=scenario.seed)

    specs = apply_sensor_overrides(default_sensor_specs(), scenario.sensors)
    observed_df, truth_df = observed_and_truth(truth, inputs, specs, seed=scenario.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    truth_out_dir.mkdir(parents=True, exist_ok=True)

    obs_path = out_dir / f"{scenario.name}_observed.csv"
    manifest_path = out_dir / f"{scenario.name}_manifest.json"
    truth_path = truth_out_dir / f"{scenario.name}_truth.parquet"

    obs_out = observed_df.copy()
    obs_out["timestamp"] = obs_out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    obs_out.to_csv(obs_path, index=False)

    truth_table = pa.Table.from_pandas(truth_df, preserve_index=False)
    truth_params_meta = json.dumps(dataclasses.asdict(scenario.truth))
    existing_meta = truth_table.schema.metadata or {}
    merged_meta = {**existing_meta, b"truth_params_json": truth_params_meta.encode("utf-8")}
    truth_table = truth_table.replace_schema_metadata(merged_meta)
    pq.write_table(truth_table, truth_path)

    yaml_bytes = scenario_path.read_bytes()
    yaml_hash = hashlib.sha256(yaml_bytes).hexdigest()
    manifest = {
        "scenario": scenario.name,
        "seed": scenario.seed,
        "generator_version": __version__,
        "truth_param_hash": yaml_hash,
        "model_disclaimer": "Synthetic scenario. Not plant data.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return obs_path, truth_path, manifest_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic RefineGuard observed dataset and ground truth."
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        required=True,
        help="Path to scenario YAML file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for observed CSV and manifest JSON (e.g. data/sample/).",
    )
    parser.add_argument(
        "--truth-out",
        type=Path,
        default=_DEFAULT_TRUTH_OUT,
        help="Output directory for truth Parquet (default: data/ground_truth/).",
    )
    parser.add_argument(
        "--exchanger",
        type=Path,
        default=_DEFAULT_EXCHANGER,
        help="Path to exchanger geometry YAML (default: configs/exchangers/E-101A.yaml).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = _build_parser().parse_args(argv)
    obs_path, truth_path, manifest_path = generate_dataset(
        scenario_path=args.scenario,
        out_dir=args.out,
        truth_out_dir=args.truth_out,
        exchanger_path=args.exchanger,
    )
    print(f"wrote {obs_path}")
    print(f"wrote {manifest_path}")
    print(f"wrote {truth_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
