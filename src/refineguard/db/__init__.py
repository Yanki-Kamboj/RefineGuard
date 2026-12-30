"""Persistence layer for RefineGuard (SQLite-only MVP).

Thin SQLAlchemy 2.0 models and session helpers. Business logic lives in the
analysis packages, never here, and those packages never import from this
subpackage (enforced by ``tests/physics/test_layer_boundaries.py``).
"""
