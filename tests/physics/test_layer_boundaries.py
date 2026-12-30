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


_ANALYSIS_ROOTS = tuple(f"refineguard.{pkg}" for pkg in _BOUNDED_PACKAGES)


def _imports_matching(file_path: Path, prefixes: tuple[str, ...]) -> list[str]:
    """Return descriptions of any imports matching ``prefixes`` in ``file_path``."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    file_pkg = _package_parts(file_path)
    hits: list[str] = []

    def _matches(mod_name: str) -> bool:
        return any(mod_name == p or mod_name.startswith(p + ".") for p in prefixes)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches(alias.name):
                    hits.append(f"{file_path}: 'import {alias.name}' (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                module = node.module or ""
                if _matches(module):
                    hits.append(f"{file_path}: 'from {module} import ...' (line {node.lineno})")
            else:
                if node.level - 1 > len(file_pkg):
                    continue
                base = file_pkg[: len(file_pkg) - (node.level - 1)]
                module = node.module or ""
                resolved = ".".join([*base, module]) if module else ".".join(base)
                if _matches(resolved):
                    hits.append(
                        f"{file_path}: relative import resolves to {resolved!r} "
                        f"(line {node.lineno})"
                    )

    return hits


def test_analysis_packages_do_not_import_db() -> None:
    violations: list[str] = []
    for pkg in _BOUNDED_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        assert pkg_dir.is_dir(), f"expected package directory {pkg_dir} to exist"
        for py_file in sorted(pkg_dir.rglob("*.py")):
            violations.extend(_imports_matching(py_file, (_FORBIDDEN_ROOT,)))

    assert not violations, (
        "Layer-boundary violations (analysis code must not import refineguard.db): "
        + "; ".join(violations)
    )


def test_only_services_may_import_db_and_analysis_together() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel_parts = py_file.relative_to(SRC_ROOT).parts
        top_pkg = rel_parts[0] if len(rel_parts) > 1 else ""
        if top_pkg == "services":
            continue
        db_hits = _imports_matching(py_file, (_FORBIDDEN_ROOT,))
        analysis_hits = _imports_matching(py_file, _ANALYSIS_ROOTS)
        if db_hits and analysis_hits:
            violations.append(f"{py_file}: mixes db ({db_hits}) and analysis ({analysis_hits})")

    assert not violations, (
        "Only src/refineguard/services/ may import both refineguard.db and analysis modules: "
        + "; ".join(violations)
    )


def test_api_does_not_import_analysis_modules_directly() -> None:
    api_dir = SRC_ROOT / "api"
    assert api_dir.is_dir(), f"expected package directory {api_dir} to exist"
    forbidden = (
        "refineguard.engineering",
        "refineguard.analysis",
        "refineguard.synthetic",
    )
    violations: list[str] = []
    for py_file in sorted(api_dir.rglob("*.py")):
        violations.extend(_imports_matching(py_file, forbidden))

    assert not violations, (
        "API layer must go through services/ rather than importing engineering/analysis/synthetic: "
        + "; ".join(violations)
    )


def test_app_does_not_import_physics_or_analysis_directly() -> None:
    app_dir = PROJECT_ROOT / "app"
    assert app_dir.is_dir(), f"expected app directory {app_dir} to exist"
    forbidden = (
        "refineguard.engineering",
        "refineguard.analysis",
        "refineguard.economics",
        "refineguard.forecasting",
        "refineguard.synthetic",
    )
    violations: list[str] = []
    for py_file in sorted(app_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == f or alias.name.startswith(f + ".") for f in forbidden
                    ):
                        violations.append(f"{py_file}: 'import {alias.name}' (line {node.lineno})")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                module = node.module or ""
                if any(module == f or module.startswith(f + ".") for f in forbidden):
                    violations.append(
                        f"{py_file}: 'from {module} import ...' (line {node.lineno})"
                    )

    assert not violations, (
        "Streamlit app must go through app/components/client.py rather than importing "
        "engineering/analysis/economics/forecasting/synthetic: " + "; ".join(violations)
    )
