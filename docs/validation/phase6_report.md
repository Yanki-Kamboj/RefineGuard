# Phase 6 Forecasting Validation Report

## 1. Scope

This report evaluates the Phase 6 forecasting pipeline (`kern_seaton.py`, `benchmarks.py`, `validation.py`, `gating.py`, and `forecast_run.py`) against the pre-registered synthetic acceptance criteria.

**Tested:**
- Kern-Seaton parameter fitting (`a`, `b`) with `r0` fixed to the window start.
- Delta-method 90% (`z = 1.645`) forecast intervals.
- Theil-Sen linear benchmark and rolling-origin evaluation.
- Gating (`G1`–`G4`) and rolling-median cleaning-step detection (without using `cleaning_days`).

**Not tested:** Ebert-Panchal fouling models, multi-segment forecasting, real industrial plant data, or Phase 7 economics.

## 2. Pre-registration reference

- Criteria file: `docs/synthetic_acceptance_criteria.md`
- Pre-registration commit hash: `1778a21` (`feat(synthetic): add four pre-registered scenarios and generation CLI`)
- Prerequisite metadata commit: `03e69f1` (`chore(synthetic): record truth_params_json metadata in truth parquet`), added strictly to store `truth_params_json` inside truth Parquet schema metadata without altering any observed CSV or truth parameter.

## 3. Data integrity order

All analysis outputs were computed purely from in-memory observed data (no reads from `data/ground_truth/`), written to disk, and SHA-256 hashed **before** `evaluate_against_truth(...)` opened any truth Parquet file:

| Scenario | Analysis JSON | SHA-256 |
|---|---|---|
| `normal_operation` | `data/sample/validation_outputs/phase6_normal_operation.json` | `97d3c82819a1720d7dd87753c87b1380d8f62db72d5e12112911b3e3aa0a2638` |
| `gradual_fouling` | `data/sample/validation_outputs/phase6_gradual_fouling.json` | `b639f5f49346e4b5064dd4122b06300b1802cfbe2e92e77459d95331c36f83a3` |
| `cleaning_partial` | `data/sample/validation_outputs/phase6_cleaning_partial.json` | `debb2da10e73abbb6b790168223595fac2b1aea08738d13957fe65e08b7fa8ea` |
| `sensor_drift_no_fouling` | `data/sample/validation_outputs/phase6_sensor_drift_no_fouling.json` | `236600da3a683ef9708137065de47b9d196c19c47e004c23514289dd264ebd32` |

## 4. Results table

| Scenario | Criterion | Actual | Threshold | Status |
|---|---|---|---|---|
| `normal_operation` | Phase 6 forecasting criteria | Phase 5 criteria unaffected (`gate_state=benchmark_only`) | n/a | **not applicable** |
| `gradual_fouling` | Recovered `b` within 30% of `b_true` | `b_fit=1.000e-12`, `b_true=8.000e-04`, `rel_err=1.000` | `<= 0.30` | **fail** |
| `gradual_fouling` | `P5–P95` of `R_f` trend contains truth at `>= 80%` of steady points | `0.531` | `>= 0.80` | **fail** |
| `cleaning_partial` | Cleaning event detected within 2 days | `detected_day=12.04`, `true_day=120.0`, `err=107.96 d` | `<= 2.0 days` | **fail** |
| `cleaning_partial` | Recovered `eta_clean` within `±0.10` of truth | `eta_est=0.740`, `eta_true=0.800`, `err=0.060` | `<= 0.10` | **pass*** |
| `sensor_drift_no_fouling` | Phase 6 forecasting criteria | Phase 5 criteria unaffected (`gate_state=benchmark_only`) | n/a | **not applicable** |

*\*Note on `cleaning_partial` `eta_clean`: although `eta_est = 0.740` lies within `±0.10` of `0.800`, the detector triggered on day **12.04** rather than day **120.0** (a 108-day error). That numerical agreement is coincidental and must NOT be treated as a successful recovery.*

## 5. Failures and deviations

1. **`gradual_fouling` failed both `b` recovery (`rel_err = 1.000`) and interval coverage (`0.531 < 0.80`):**
   - `fit_kern_seaton` pinned `b` at the lower bound (`1.0e-12`), collapsing to the linear limit (`a_fit = 4.737e-9`).
   - All four scenarios remained in `gate_state = "benchmark_only"` due to `n_rolling_origins < 3` (only `175–309` steady rows passed the Phase 3 filter at 1 h sampling with 1% flow / 0.5 °C temperature noise).
   - Signal-to-noise note: with `a_true = 1.5e-8` and `b_true = 8e-4`, the true fouling asymptote `R_inf = a_true / b_true = 1.875e-5` m²·K/W is ~16× smaller than the Phase 5 MC P5–P95 uncertainty width (`~3.1e-4` m²·K/W), making `b` unidentifiable under current scenario noise levels.
2. **`cleaning_partial` cleaning-day detection failed (`err = 107.96 d`) and benchmark beat physics model:**
   - The 7-day rolling-median step detector picked a noise drop of `4.689e-5` m²·K/W at day `12.04` instead of the true cleaning event at day `120.0`.
   - On the single rolling origin in `cleaning_partial`, the **Theil-Sen benchmark (`MAE = 1.154e-4`) beat Kern-Seaton (`MAE = 1.390e-4`)**.

## 6. Limitations

- **Shared structural assumption (honesty note):** The synthetic truth generator uses the Kern-Seaton form for fouling growth (documented in `truth_model.py`). Therefore recovery of `b` is a test of parameter estimation under the assumed form, **not** a test of whether the form is correct for real refinery fouling.
- **Single-mechanism assumption:** No coke vs. asphaltene vs. salt decomposition.
- **Parameter-only intervals:** Delta-method intervals capture parameter covariance only and underestimate model-form error.
- **7-day envelope proxy:** `forecast_run.py` checks the last 7 days of inputs as a proxy for future operating conditions, not a predictive envelope.
- **Relative mode:** All four scenarios ran in `rf_mode = "relative"` because zero post-clean reference windows qualified in Phase 5.

## 7. Decision

**Decision: proceed to Phase 7 — no (stop and revise scenario SNR / steady-state windowing before claiming forecast validation); if continuing MVP scaffolding, proceed strictly with documented limitations.**

- **Reason:** The forecasting, gating, and rolling-origin software itself is verified by unit tests (analytical gradient, noise-free and noisy recovery, leakage-free splits), and the gating layer **correctly refused** to display unsupported physics forecasts (`benchmark_only` on all 4 scenarios). However, 3 of 4 evaluated pre-registered criteria failed on the current synthetic dataset due to insufficient SNR (`R_inf ~ 1.9e-5` vs MC width `~3.1e-4`) and sparse steady rows at 60-minute sampling.
