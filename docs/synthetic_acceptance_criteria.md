# Synthetic Scenario Acceptance Criteria

Pre-registration: commit hash TBD (filled in after commit).

These criteria are fixed. If results miss them, the code is changed and the criteria are not.

| Scenario | Pre-registered Acceptance Criteria |
|---|---|
| `normal_operation` | Zero `"possible_fouling"` or `"confirmed_deterioration_trend"` classes on steady records (checked in Phase 6). |
| `gradual_fouling` | Recovered `b` within 30% of `b_true`; `P5–P95` of `R_f` trend contains truth at >= 80% of steady points. |
| `cleaning_partial` | Recovered `eta_clean` within `±0.10` of truth (from the post-clean reference change); cleaning event detected within 2 days. |
| `sensor_drift_no_fouling` | Zero `"possible_fouling"` classes; at least one `"instrument_suspect"` flag on `t_cold_out` channel. |

## Phase 7 Economics Pre-Registered Criteria (2026-12-30)

Registered on `2026-12-30` before running `scripts/run_phase7_validation.py`:

| Criterion | Threshold / Requirement |
|---|---|
| Worked example reproduction | Hand-computed `docs/economics_worked_example.md` reproduced by `test_penalty.py` within `1 %` |
| Forbidden-word check | Recommendation text/state never contains `"shutdown"`, `"must clean"`, or `"schedule"` across all scenarios |
| Truth decision sign agreement | With truth `b` and `eta_clean`, truth-based `ΔJ` sign agrees with recommendation state (`candidate_for_review` vs `cleaning_not_supported`) for at least one scenario (`gradual_fouling` / `cleaning_partial`); weak evidence if only one scenario |
| Monte Carlo `b` invalid draw fraction | Invalid `(a, b)` draw fraction (`b <= 0` or `a < 0`) is `<= 5 %` |
