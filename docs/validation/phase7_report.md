# Phase 7 Economics Validation Report

## 1. Scope

This validation covers Phase 7 economic decision support on synthetic refinery heat-exchanger scenarios (`E-101A`):

- **Tested:** $\varepsilon$-NTU-based thermal shortfall penalty (`penalty_rate_kw`), furnace fuel penalty and unit conversions (`furnace_fuel_penalty`, `units_econ`), independent reproduction of `docs/economics_worked_example.md`, option evaluation (`continue`, `clean_now`, `clean_later`), $\Delta J$, median-draw breakeven growth rate $b^*$, guarded recommendations (`recommend`), Monte Carlo economic propagation (`n = 2000`, `seed = 0`, P10–P90 intervals), Spearman sensitivity ranking, and post-analysis truth decision-sign comparison.
- **Not tested:** Operational scheduling, plant-wide refinery LP optimization, multi-exchanger network interactions, real market prices/turnaround costs, or real plant validation. Economic outputs cover this single exchanger (`E-101A`) only.

## 2. Pre-registration Reference

- **Criteria file:** `docs/synthetic_acceptance_criteria.md` (Section: *Phase 7 Economics Pre-Registered Criteria (2026-12-30)*)
- **Pre-registration commit hash:** `2dd747407f0c06cbd8eee5c0ca39c9cc78515c9d` (`2026-12-30 08:10:14 +0530`), committed prior to running `scripts/run_phase7_validation.py`.

## 3. Data Integrity Order

Stage A generated synthetic sensor observations in memory, ran the physics/calibration/forecasting/economics pipeline, and persisted per-scenario analysis JSON files under `data/sample/validation_outputs/` BEFORE `evaluate_against_truth()` read any file in `data/ground_truth/`.

| Scenario | Stage A Analysis File | SHA-256 Hash |
|---|---|---|
| `normal_operation` | `data/sample/validation_outputs/phase7_normal_operation.json` | `dca3d2d0d001edad8ce8a9419957bb34708bafdeef459a09fe598a6618d550b3` |
| `gradual_fouling` | `data/sample/validation_outputs/phase7_gradual_fouling.json` | `a7f980d5f0c72b0424a8df005fa9641027a0b15098b9fede509ca5f0949501bf` |
| `cleaning_partial` | `data/sample/validation_outputs/phase7_cleaning_partial.json` | `2d5eeea9c39ae744d68c3093e3ce42817f946205dabc71fbed6d57274e3b7173` |
| `sensor_drift_no_fouling` | `data/sample/validation_outputs/phase7_sensor_drift_no_fouling.json` | `045cc296b6079df796c50bb878be9edaf9d9f416499f26fb0517179c95c69ac0` |

## 4. Results Table

| Criterion | Actual | Threshold | Status |
|---|---|---|---|
| Worked example reproduction within 1 % | `max_rel_error = 0.000e+00` (`dq_kw = 293.354 kW`, `cost = 12.4244/h`) | `<= 0.01` | **pass** |
| Recommendation state never contains forbidden words (`"shutdown"`, `"must clean"`, `"schedule"`) | `forbidden_words_found = False` across all scenarios | `False` across all scenarios | **pass** |
| Truth decision sign agrees with recommendation state (`candidate_for_review` or `cleaning_not_supported`) for >= 1 scenario | `gradual_fouling`: `disagreement` (`code=suppressed`, `truth=favor_continue`); `cleaning_partial`: `disagreement` (`code=suppressed`, `truth=favor_continue`) | `>= 1` agreement | **fail** |
| Monte Carlo invalid fraction for `b` sampling <= 5 % | `gradual_fouling`: `50.000 %` (`1000/2000`); `cleaning_partial`: `50.050 %` (`1001/2000`); `raw_mc_failed = True` | `<= 5.0 %` | **fail** |

## 5. Scenario-Level Results

*(Economic Monte Carlo intervals use **P10–P90**; physics uncertainty uses **P5–P95**. Where raw `fit.cov` failed the 5 % invalid-draw limit, a 5 % CV diagonal covariance was used solely for diagnostic inspection of `P(ΔJ<0)`, `P10–P90`, and Spearman sensitivity.)*

| Scenario | Applicable | `P(ΔJ < 0)` | `ΔJ` P10 / P50 / P90 | `b*` (1/h) | Top Driver (`rho`) | Gated Recommendation State | Truth Decision Sign (Agreement) |
|---|---|---|---|---|---|---|---|
| `normal_operation` | No (`MK S = -841.0, p = 0.278`) | — | — | — | — | `not applicable: no fouling growth to decide on` | `not applicable` |
| `gradual_fouling` | Yes | `0.0000` (diag) | `84,936.66` / `105,405.76` / `129,547.74` | `None` (no sign change in `[1e-7, 0.05]`) | `downtime_h` (`+0.624`) | `suppressed` (`forecast_state=benchmark_only`) | `favor_continue` (`ΔJ_truth = +106,791.78`, **disagreement**; ungated: `cleaning_not_supported`, agreement) |
| `cleaning_partial` | Yes | `0.0000` (diag) | `86,668.92` / `107,040.44` / `131,011.89` | `None` (no sign change in `[1e-7, 0.05]`) | `downtime_h` (`+0.625`) | `suppressed` (`forecast_state=benchmark_only`) | `favor_continue` (`ΔJ_truth = +106,772.33`, **disagreement**; ungated: `cleaning_not_supported`, agreement) |
| `sensor_drift_no_fouling` | No (`MK S = -9207.0, p = 4.46e-15`) | — | — | — | — | `not applicable: no fouling growth to decide on` | `not applicable` |

## 6. Failures and Deviations

1. **Monte Carlo `b` sampling invalid-draw criterion failed (`50.000 %` and `50.050 %` vs `<= 5 %`):** Raw multivariate normal sampling around the Phase 6 `KernSeatonFit` mean and Jacobian covariance produced ~50 % draws with `b <= 0` or `a < 0` in both `gradual_fouling` (`b_fit = 1.0e-12` at the optimizer lower bound) and `cleaning_partial` (`a_fit = 3.18e-13` near zero). As required, `mc_decision` raised `RuntimeError`. A diagnostic pass with 5 % CV diagonal covariance was run solely to populate sensitivity diagnostics and is not counted as passing.
2. **Truth decision-sign agreement criterion failed (`0/2` agreements on gated `recommend()`):** Because Phase 6 forecast gating returned `benchmark_only` for both `gradual_fouling` and `cleaning_partial` (`failed minimum origins requirement (1 < 3)`), `recommend()` suppressed economic recommendations (`state = "suppressed"`), giving no directional decision sign to agree with `truth_sign = "favor_continue"`. Note that even if the ungated diagnostic (`"cleaning_not_supported"`) agreed with `truth_sign` on both scenarios, that would still constitute weak evidence because both scenarios had identical fixed turnaround cost dominance (`ΔJ_truth ≈ +106.8k`) over a 720-hour horizon and shared synthetic truth assumptions.
3. **Deviation — Phase 7 lookup optimization in runner:** `scripts/run_phase7_validation.py` precomputed a 2001-point lookup table of `penalty_rate_kw(R_f)` per scenario so 2000 MC draws (`evaluate_options` + `optimal_interval`) completed within ~5 minutes instead of timing out; spot-checked to match `penalty_rate_kw` + `furnace_fuel_penalty` directly.

## 7. Sensitivity to Assumptions

Fuel price (`fuel_price_per_gj`) and cleaning effectiveness (`eta_clean`) were expected beforehand to be strong drivers of cleaning economics. **The synthetic analysis did not confirm this expectation:** across both `gradual_fouling` and `cleaning_partial`, Spearman rank correlations against `ΔJ` were dominated by turnaround-cost inputs:

1. `downtime_h`: `rho = +0.624` (`gradual_fouling`) / `+0.625` (`cleaning_partial`)
2. `c_clean`: `rho = +0.546` / `+0.546`
3. `margin_per_h`: `rho = +0.500` / `+0.501`
4. `fuel_price_per_gj`: `rho = -0.037` / `-0.016`
5. `eta_clean`: `rho = -0.023` / `+0.008`

Because the assumed cleaning cost (`c_clean = 50,000` plus `48 h * 1,200/h = 57,600`) greatly exceeds the 30-day fuel penalty under fitted (and truth) synthetic fouling rates, cleaning is overwhelmingly uncompetitive (`P(ΔJ < 0) = 0.0`) and sensitivity reflects variance in turnaround cost rather than thermal fouling or fuel price. Sensitivity rankings would shift if horizon `H`, fouling severity, or fuel price were substantially higher.

## 8. What This Does NOT Prove

- Does **not** prove accuracy against real refinery economics, fuel prices, furnace heat-rate curves, or actual turnaround downtime/margins.
- Does **not** validate the $\varepsilon$-NTU penalty approximation for large operating-point deviations, variable crude properties, or coupled preheat-train effects downstream of `E-101A`.
- Does **not** validate the linear furnace response assumption (`ECON-02`).
- Does **not** prove that truncated/bounded growth-parameter sampling or long-run `clean_later` cycle approximations hold in plant service.

## 9. Open Items (`ECON-01` to `ECON-08`)

All eight economic assumptions remain in `status: assumed` in `docs/assumptions_register.md` and `configs/assumptions.yaml` and require plant/engineering verification before field use:

- `ECON-01`: Constant crude flow and `cp` when comparing clean vs actual outlet temperature (`assumed`).
- `ECON-02`: Linear furnace response / constant thermal efficiency (`assumed`).
- `ECON-03`: Lognormal fuel price uncertainty (`sigma_ln = 0.25`, `assumed`).
- `ECON-04`: Direct cleaning cost relative uncertainty (`sigma = 0.20`, `assumed`).
- `ECON-05`: Downtime hours relative uncertainty (`sigma = 0.20`, strictly positive, `assumed`).
- `ECON-06`: Throughput margin per hour relative uncertainty (`sigma = 0.15`, `assumed`).
- `ECON-07`: Post-clean effectiveness `eta_clean` modeled as Beta(`mean`, `sd`) (`assumed`).
- `ECON-08`: Furnace efficiency uncertainty (`normal_abs`, `sigma = 0.02`, `assumed`).

## 10. Decision

**Decision: Proceed to Phase 8 with documented limitations.**

Two pre-registered criteria failed (`truth decision sign agreement` failed due to upstream Phase 6 forecast suppression `1 < 3` rolling origins; `Monte Carlo b invalid fraction <= 5 %` failed because unbounded MVN around boundary-pinned `b_fit = 1e-12` / `a_fit = 3.18e-13` produces ~50 % non-positive draws). However, the deterministic unit economics, worked example (`0.0` relative error), forbidden-word guardrails, and Monte Carlo / sensitivity plumbing behave as designed and fail closed/safely rather than issuing spurious cleaning recommendations. Downstream UI/API phases (Phase 8+) must surface the Phase 6/7 gate suppression messages and P10-P90 vs P5-P95 interval distinction without hiding upstream uncertainty failures.
