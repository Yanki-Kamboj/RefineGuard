# RefineGuard 2.0 Build Log

| Phase / Prompt | Model Used | Checks Run | Notes / Self-Heals |
|---|---|---|---|
| 0.1 Project Skeleton | Gemini Helium (Medium) | `pytest` (0 collected), `ruff check .`, `mypy src` | All checks passed. |
| 1.1–1.10 Core Engineering Engine | Gemini Helium (Medium) | `pytest --cov=src/refineguard/engineering` (90 passed, 1 skipped, **94% coverage**), `mypy --strict src/refineguard/engineering` (0 issues in 13 files), `ruff check src tests` (0 issues) | Self-heals: added explicit `float(...)` casts on power expressions in `tube_side.py` and `shell_side.py` for mypy `--strict`; fixed prompt text typos in tests (`sensible_duty` = `1.0e6 W`, `reynolds_tube` = `636.62`, `f_factor_1_2` benchmark uses valid interior point `P=0.4, R=1.5` instead of singular `P*R=1`); adjusted placeholder operating point in `test_performance_gate.py` (`m_hot=55`, `t_hot_out=240`, `t_cold_out=210`) so energy balance closes (~0.4%) and 1-2 TEMA E F-factor is valid (no 10°C cross). |
| 2.1 Crude Property Correlations | Claude Opus 5.5 (OpenRouter) High | `pytest` (104 passed, 1 skipped), `mypy --strict src/refineguard/engineering` (0 issues in 14 files), `ruff check src tests` (0 issues) | Self-heals: switched `Provenance(str, Enum)` to `enum.StrEnum` per ruff UP042 (Python 3.11+, semantics preserved); sorted test imports per ruff I001. Added explicit Walther domain check (`nu > 0.3 cSt`) beyond spec to avoid raw math domain errors. |
| 2.2 Config Loader & Geometry Helpers | GLM 5.3 (Medium-tier config/plumbing task) | `pytest` (see below), `mypy --strict src`, `ruff check src tests` | Moved `shell_flow_area` into `engineering/geometry.py` and rewired `performance.py` to the spec's simplified area formula (`A_s = clearance * D_s / 2`); Phase 1 gate test re-verified. Restructured `assumptions.yaml` into a validated register (added ENERGY-01 beyond the listed IDs to keep the register complete); added `types-PyYAML` dev dependency for mypy strict. |
| 3.1 Historian Schema & CSV Loader | GLM 5.3 (Medium-tier loader task) | `pytest`, `mypy --strict src`, `ruff check src tests` | Added `degF_to_degC` to `units.py` (required by `to_si_units`; covered by new unit tests). pandas ships no `py.typed` in this environment, so a mypy override (`pandas.*` → `ignore_missing_imports`) was added; the pandas boundary is covered by strict loader tests. Loader never drops/fills/interpolates; duplicates and naive timestamps raise. |
| 3.2 Data Validation & Quality Flags | Gemini Hydrogen (Medium) | `pytest` (150 passed, 1 skipped), `mypy --strict src` (0 issues in 27 files), `ruff check src tests` (0 issues) | Added `temp_min_c`, `temp_max_c`, `flow_max_kg_s` to `Thresholds` & `thresholds.yaml` with key-match test. Implemented non-destructive `validation.py` with vectorized `check_terminal_approach` verified against `lmtd.check_terminal_approach` on 200 seeded rows. |
| 3.3 Resampling, Gap Handling & Steady State | Gemini Hydrogen (Medium) | `pytest` (160 passed, 1 skipped), `mypy --strict src` (0 issues in 29 files), `ruff check src tests` (0 issues) | Implemented time-weighted `resample_regular`, bounded `fill_short_gaps`, `gap_summary`, vectorized centered-window `steady_mask` (NumPy `sliding_window_view` OLS slope + pandas rolling), `steady_segments`, and `breaks_at_cleaning`. Verified rule-removal test failure manually by commenting out rule (d) (`op_mode == "normal"`), confirming `test_op_mode_and_critical_and_coverage_rules` fails. |
| 4.1 Synthetic Isolation Rule & Static Check | Gemini Hydrogen (Medium) | `python scripts/check_isolation.py` (`isolation OK`), `pytest tests/physics/test_isolation.py` (2 passed), `mypy --strict src scripts/check_isolation.py` (0 issues in 30 files), `ruff check src tests scripts` (0 issues) | Added `synthetic/README.md` with isolation rule and inverse-crime table, `scripts/check_isolation.py`, and `tests/physics/test_isolation.py`. |

## Phase 1 Gate — What Was Verified

- Pure, immutable `CalcResult` container and SI validation/boundary-conversion helpers.
- Sensible heat duty and energy balance closure verified over 500 seeded random cases (< `1e-9`%).
- Counter-current and parallel LMTD with temperature-cross detection and symmetry.
- TEMA 1-2 E LMTD correction factor `F` (limit form vs general form at `R = 1 + 1e-6`, small-`P` asymptote, status flags).
- Effectiveness-NTU cross-check (monotonicity in `NTU` and `Cr`, bounds in `[0, 1]`, LMTD consistency check). Incropera Table 11.3 manual cross-check recorded as skipped pending review.
- Regime-based tube-side convection (Sieder-Tate laminar, transition interpolation, Gnielinski/Petukhov, Sieder-Tate turbulent; no Dittus-Boelter).
- Kern shell-side convection with explicit `SHELL_MODEL_FORM_SIGMA_LN = 0.15`.
- Outside-area overall `U`, clean thermal resistance network closure, unclipped `Rf`, and sample percentile reporting.
- Smooth-tube and Kern shell-side hydraulics with explicit assumptions (`HYD-01`–`HYD-04`).
- End-to-end deterministic `evaluate_steady_point` gate passes with 94% coverage.

