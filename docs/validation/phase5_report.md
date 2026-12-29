# Phase 5 Validation Report

## 1. Scope of Phase 5

This report records the Phase 5 synthetic validation gate across all four pre-registered scenarios (`normal_operation`, `gradual_fouling`, `cleaning_partial`, and `sensor_drift_no_fouling`). The pipeline tested covers:
- Non-destructive validation and quality flagging (`refineguard.data.validation`)
- Centered-window steady-state detection (`refineguard.data.steady_state`)
- Steady-point physics series evaluation (`refineguard.analysis.series`)
- Monte Carlo uncertainty propagation (`refineguard.analysis.montecarlo`)
- Clean-reference candidate windowing, Mann-Kendall qualification, and calibration (`refineguard.analysis.reference`)
- Rule-based row and trend diagnosis (`refineguard.diagnosis.rules`)

**Not tested in Phase 5:** Kern-Seaton parameter recovery (`a`, `b`) and forecasting (Phase 6), cleaning optimization and `eta_clean` recovery economics (Phase 7), and any industrial plant data.

## 2. Synthetic data

All observed datasets were generated in memory from `configs/scenarios/*.yaml` via `simulate_truth` + `apply_sensors` without reading `data/ground_truth/` during analysis. Ground-truth Parquet files were read only inside `evaluate_against_truth(...)` **after** analysis outputs were written and SHA-256 hashed:

| Scenario | Seed | Analysis Parquet SHA-256 |
|---|---|---|
| `normal_operation` | 101 | `98a30c02758e8904de808c0265b91c291150350e0baef6eff8c70f35de47653e` |
| `gradual_fouling` | 202 | `b4dcdcf7ab195999cbb3b3e55703abe25f8c964c4a10fb1ace1548d9a4e0afa7` |
| `cleaning_partial` | 303 | `548dd145a7d1391fbba431029865ea3d6136cef6d7b930b27bf192d4b5af4249` |
| `sensor_drift_no_fouling` | 404 | `8133773b4e30537b49c79df786682d1f6f7a1f170e283ed9296822e67f52965b` |

## 3. Results table per scenario

| Scenario | Criterion | Actual Value | Threshold | Status |
|---|---|---|---|---|
| `normal_operation` | Zero `confirmed_deterioration_trend` on steady records | `normal_variation` (slope `-9.296e-8` m²·K/(W·day), `p = 0.2784`) | Not `confirmed_deterioration_trend` | **pass** |
| `gradual_fouling` | Recovered `b` within 30% of `b_true` | `trend=possible_fouling` (slope `+1.038e-7` m²·K/(W·day)) | Within 30% of `b_true` | **deferred** |
| `cleaning_partial` | Qualified post-clean reference windows `>= 1` | `0` (`n_candidate_windows = 0`, `mode = relative`) | `>= 1` | **fail** |
| `cleaning_partial` | Recovered `eta_clean` within `±0.10` of truth | `mode = relative`, `n_qualified = 0` | `±0.10` (deferred to Phase 7) | **deferred** |
| `sensor_drift_no_fouling` | Zero `possible_fouling` trend classes | `normal_variation` (slope `-3.504e-7` m²·K/(W·day)) | Not `possible_fouling` | **pass** |
| `sensor_drift_no_fouling` | `instrument_suspect` flagged on `t_cold_out` evidence | `1635` rows | `>= 1` | **pass** |

Additional observed metrics (from `docs/validation/phase5_results.json`):
- `normal_operation`: 177 steady rows (`100` `normal_variation`, `77` `instrument_suspect`), median `rf_cal = -6.514e-5` m²·K/W, median MC P5–P95 width `3.105e-4` m²·K/W, truth MAE `6.440e-5` m²·K/W.
- `gradual_fouling`: 309 steady rows (`160` `normal_variation`, `149` `instrument_suspect`), median `rf_cal = 1.264e-5` m²·K/W, median MC P5–P95 width `3.116e-4` m²·K/W, truth MAE `2.634e-5` m²·K/W.
- `cleaning_partial`: 311 steady rows (`181` `normal_variation`, `130` `instrument_suspect`), median `rf_cal = -1.400e-4` m²·K/W, median MC P5–P95 width `3.105e-4` m²·K/W, truth MAE `1.540e-4` m²·K/W.
- `sensor_drift_no_fouling`: 232 steady rows (`139` `normal_variation`, `93` `instrument_suspect`), median `rf_cal = -4.411e-5` m²·K/W, median MC P5–P95 width `3.102e-4` m²·K/W, truth MAE `4.594e-5` m²·K/W.

## 4. Failures and deviations

1. **`cleaning_partial` qualified reference windows = 0 (FAIL):**
   - `candidate_windows` returned `0` windows, forcing `cleaning_partial` into `relative` mode (`kappa = None`).
   - Root cause: at `step_minutes = 60` (1 h sampling), a 4 h centered steady window has only 5 samples. Under `default_sensor_specs()` (`1%` relative flow noise, `0.5 °C` temperature noise), random Gaussian noise causes `~94.6%` of rows to fail `steady_flow_rel <= 0.02` or `|dT/dt| <= 0.2 °C/h`. Only `152` post-clean rows are `steady=True`, with zero contiguous 48-hour steady runs.
2. **High `instrument_suspect` rate on steady rows (`~40–48%` across all scenarios):**
   - Driven by `balance_error_pct` exceeding `balance_tolerance_pct = 5.0%` on individual noisy hourly samples or `rate_outlier` flags. In `gradual_fouling`, this prevented `diagnose_trend` from upgrading the positive slope (`+1.038e-7` m²·K/(W·day)) to `confirmed_deterioration_trend`, leaving it as `possible_fouling`.

## 5. What this does NOT prove

- Does **not** prove industrial accuracy or real-plant behaviour.
- Does **not** validate the Kern shell-side correlation (`HT-06`, `HT-07`) or tube-side regime correlations (`HT-04`, `HT-05`).
- Does **not** prove real-world calibration (`kappa`) stability, sensor noise levels, or fouling kinetics.

## 6. Open items

All unverified engineering and property assumptions remain tracked in `docs/assumptions_register.md`:
- `HT-02` (Bowman et al. 1940 chart check), `HT-03` (Incropera Table 11.3 skipped manual check), `HT-04`–`HT-07` (convection correlation coefficients/ranges), `HT-08`–`HT-11` (wall model, simplified shell area, wall viscosity ratio, hot-side defaults), `HYD-01`–`HYD-04`, `PROP-01`–`PROP-04`, `GEO-01`, and `REF-01`.

## 7. Decision

**Decision: proceed with documented limitations.**

- **Reason:** All core physics, Monte Carlo convergence (`0.006886 <= 0.02` at `5000 vs 10000`), isolation checks, and diagnosis rules execute deterministically and pass unit/convergence tests. However, `cleaning_partial` failed to form 48 h contiguous steady reference windows on 1-hour noisy synthetic data (remaining in `relative` mode), and single-row balance noise triggers `instrument_suspect` on ~40–48% of steady rows. Proceed to Phase 6 with these limitations documented so Phase 6 forecasting can be evaluated against both `relative` mode and the steady-state noise sensitivity finding.
