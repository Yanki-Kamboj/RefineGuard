# Synthetic Scenario Acceptance Criteria

Pre-registration: commit hash TBD (filled in after commit).

These criteria are fixed. If results miss them, the code is changed and the criteria are not.

| Scenario | Pre-registered Acceptance Criteria |
|---|---|
| `normal_operation` | Zero `"possible_fouling"` or `"confirmed_deterioration_trend"` classes on steady records (checked in Phase 6). |
| `gradual_fouling` | Recovered `b` within 30% of `b_true`; `P5–P95` of `R_f` trend contains truth at >= 80% of steady points. |
| `cleaning_partial` | Recovered `eta_clean` within `±0.10` of truth (from the post-clean reference change); cleaning event detected within 2 days. |
| `sensor_drift_no_fouling` | Zero `"possible_fouling"` classes; at least one `"instrument_suspect"` flag on `t_cold_out` channel. |
