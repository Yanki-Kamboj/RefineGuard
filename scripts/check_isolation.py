"""Static AST check enforcing isolation between analysis code and synthetic truth."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_FORBIDDEN_IMPORTS: tuple[str, ...] = (
    "refineguard.synthetic.truth_model",
    "refineguard.synthetic.sensor_model",
)
_FORBIDDEN_SYMBOLS: tuple[str, ...] = ("observed_and_truth",)


def _is_forbidden_module(module_name: str | None) -> bool:
    if not module_name:
        return False
    return any(
        module_name == forbidden or module_name.startswith(f"{forbidden}.")
        for forbidden in _FORBIDDEN_IMPORTS
    )


def find_isolation_violations(src_root: Path) -> list[str]:
    """Scan Python files under ``src_root`` (excluding ``synthetic/``) for isolation violations."""
    violations: list[str] = []
    if not src_root.exists():
        return violations

    for py_file in sorted(src_root.rglob("*.py")):
        rel_parts = py_file.relative_to(src_root).parts
        if "synthetic" in rel_parts or "tests" in rel_parts:
            continue

        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name) or "ground_truth" in alias.name:
                        violations.append(
                            f"{py_file}:{node.lineno}: forbidden import {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if _is_forbidden_module(node.module) or (
                    node.module is not None and "ground_truth" in node.module
                ):
                    violations.append(
                        f"{py_file}:{node.lineno}: forbidden import from {node.module!r}"
                    )
                for alias in node.names:
                    if alias.name in _FORBIDDEN_SYMBOLS:
                        violations.append(
                            f"{py_file}:{node.lineno}: forbidden symbol {alias.name!r}"
                        )
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_SYMBOLS:
                violations.append(
                    f"{py_file}:{node.lineno}: forbidden symbol {node.id!r}"
                )
            elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_SYMBOLS:
                violations.append(
                    f"{py_file}:{node.lineno}: forbidden attribute {node.attr!r}"
                )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "ground_truth" in node.value or any(
                    sym in node.value for sym in _FORBIDDEN_SYMBOLS
                ):
                    violations.append(
                        f"{py_file}:{node.lineno}: forbidden reference {node.value!r}"
                    )

    return violations


def main() -> int:
    """Run isolation check against ``src/refineguard``."""
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src" / "refineguard"
    violations = find_isolation_violations(src_root)
    if violations:
        for item in violations:
            print(item, file=sys.stderr)
        return 1
    print("isolation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
