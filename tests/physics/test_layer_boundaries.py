"""Layer-boundary test: analysis packages must never import the persistence layer."""

from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src" / "refineguard"

# Packages holding physics/analysis logic; they must stay persistence-free.
_BOUNDED_PACKAGES = (
    "engineering",
    "analysis",
    "forecasting",
    "economics",
    "diagnosis",
    "synthetic",
)

_FORBIDDEN_ROOT = "refineguard.db"


def _package_parts(file_path: Path) -> list[str]:
    """Return the dotted package of the module (e.g. ``refineguard.economics``)."""
    rel_parts = file_path.relative_to(SRC_ROOT).parts
    return ["refineguard", *rel_parts[:-1]]


def _violations_in_file(file_path: Path) -> list[str]:
    """Return descriptions of any imports of ``refineguard.db`` in ``file_path``."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    file_pkg = _package_parts(file_path)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _FORBIDDEN_ROOT or alias.name.startswith(
                    _FORBIDDEN_ROOT + "."
                ):
                    violations.append(f"{file_path}: 'import {alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                module = node.module or ""
                if module == _FORBIDDEN_ROOT or module.startswith(_FORBIDDEN_ROOT + "."):
                    violations.append(
                        f"{file_path}: 'from {module} import ...' (line {node.lineno})"
                    )
            else:
                # Relative import: resolve against the module's package.
                if node.level - 1 > len(file_pkg):
                    continue
                base = file_pkg[: len(file_pkg) - (node.level - 1)]
                module = node.module or ""
                resolved = ".".join([*base, module]) if module else ".".join(base)
                if resolved == _FORBIDDEN_ROOT or resolved.startswith(
                    _FORBIDDEN_ROOT + "."
                ):
                    violations.append(
                        f"{file_path}: relative import resolves to {resolved!r} "
                        f"(line {node.lineno})"
                    )

    return violations


def test_analysis_packages_do_not_import_db() -> None:
    violations: list[str] = []
    for pkg in _BOUNDED_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        assert pkg_dir.is_dir(), f"expected package directory {pkg_dir} to exist"
        for py_file in sorted(pkg_dir.rglob("*.py")):
            violations.extend(_violations_in_file(py_file))

    assert not violations, (
        "Layer-boundary violations (analysis code must not import refineguard.db): "
        + "; ".join(violations)
    )
