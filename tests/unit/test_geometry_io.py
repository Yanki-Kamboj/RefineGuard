"""Unit tests for exchanger geometry loading and the shell flow area helper."""

from __future__ import annotations

from pathlib import Path

import pytest

from refineguard.data.geometry_io import load_exchanger, shell_flow_area

PROJECT_ROOT = Path(__file__).resolve().parents[2]
E101A = PROJECT_ROOT / "configs" / "exchangers" / "E-101A.yaml"

_VALID_YAML = """\
exchanger:
  source: "placeholder"
  n_tubes_per_pass: 120
  n_passes: 2
  tube_length_per_pass: 6.0
  d_outer: 0.01905
  d_inner: 0.0157
  k_wall: 45.0
  shell_pitch: 0.0254
  shell_diameter: 0.5
  n_baffles: 20
  area_outside_datasheet: 86.1802
  pitch_layout: "triangular"
"""


def _write_yaml(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "exchanger.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_load_exchanger_e101a() -> None:
    geom = load_exchanger(E101A)
    assert geom.n_passes == 2
    assert geom.n_tubes_per_pass == 120
    assert geom.geometry_check() == ()


def test_load_exchanger_unknown_key(tmp_path: Path) -> None:
    content = _VALID_YAML + "  nonsense_key: 1.0\n"
    with pytest.raises(ValueError, match="nonsense_key"):
        load_exchanger(_write_yaml(tmp_path, content))


def test_load_exchanger_missing_key(tmp_path: Path) -> None:
    content = _VALID_YAML.replace("  k_wall: 45.0\n", "")
    with pytest.raises(ValueError, match="k_wall"):
        load_exchanger(_write_yaml(tmp_path, content))


def test_load_exchanger_rejects_four_passes(tmp_path: Path) -> None:
    content = _VALID_YAML.replace("n_passes: 2", "n_passes: 4")
    with pytest.raises(ValueError, match="MVP supports 1-2 TEMA E only"):
        load_exchanger(_write_yaml(tmp_path, content))


def test_shell_flow_area_positive_and_bounded() -> None:
    area = shell_flow_area(0.5, 0.0254, 0.01905)
    assert area > 0.0
    assert area < 0.5**2


def test_shell_flow_area_rejects_invalid_pitch() -> None:
    with pytest.raises(ValueError, match="pitch"):
        shell_flow_area(0.5, 0.01905, 0.01905)
    with pytest.raises(ValueError, match="pitch"):
        shell_flow_area(0.5, 0.01, 0.01905)
