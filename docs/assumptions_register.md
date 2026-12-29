# Assumptions Register

<!-- Core assumptions populated during Phase 1; expanded in Phase 2. -->

| ID | Topic | Statement | Status |
|---|---|---|---|
| ENERGY-01 | Sensible heat duty | Constant `cp` over temperature interval; negligible shell heat loss. | assumed |
| HT-01 | LMTD | Constant `U` and `cp` along exchanger; single phase, no phase change. | assumed |
| HT-02 | TEMA 1-2 F-factor | Equal flow split across tube passes, no leakage, constant `U`. Formula to be verified against Bowman et al. (1940) charts during Phase 1 review. | assumed, source check pending |
| HT-03 | Effectiveness-NTU | Constant `U` and heat capacity rates `C` along exchanger; 1 shell pass with even tube passes. | assumed |
| HT-04 | Tube-side turbulent correlations | Gnielinski (with Petukhov friction) for `3000 <= Re < 1e4`, `0.5 <= Pr <= 2000`; Sieder-Tate turbulent for `Re >= 1e4`, `0.7 <= Pr <= 16700`. | assumed, source check pending |
| HT-05 | Tube-side laminar/transition | Sieder-Tate laminar for `Re < 2100`; linear Nu interpolation between `Re=2100` and `Re=3000` with 30% relative uncertainty flag. | assumed, source check pending |
| HT-06 | Shell-side Kern correlation | `Nu = 0.36 * Re^0.55 * Pr^(1/3) * (mu_b/mu_w)^0.14`, assumed range `2000 <= Re <= 1e6`, `0.5 <= Pr <= 1000`. Must be verified against Kern (1950). | assumed, source check pending |
| HT-07 | Shell-side ideal flow | Segmental baffles, ideal cross-flow, no leakage or bypass streams. Model-form `sigma_ln = 0.15`. | assumed, source check pending |
| HT-08 | Overall U wall model | Outside-area basis cylindrical wall resistance `(r_o * ln(r_o/r_i)) / k_wall`; uniform wall temperature. | assumed, verify wall-model form |
| HT-09 | Simplified shell cross-flow area | `A_s = D_s * ((pitch - d_outer) / pitch) * (tube_length_per_pass / (n_baffles + 1))`. | assumed, replace with full Kern geometry later |
| HYD-01 | Tube-side friction factor | Smooth-tube Petukhov correlation (turbulent) and `64/Re` (laminar); no roughness in MVP. | assumed, verify before validation |
| HYD-02 | Tube-side return loss | Return-loss allowance `4 * rho * v^2 / 2` per pass (Kern-style). | assumed, verify before validation |
| HYD-03 | Pressure-drop viscosity correction | No wall-viscosity correction applied to pressure drop in MVP. | assumed, verify before validation |
| HYD-04 | Shell-side pressure drop | Friction factor `f_shell` supplied by caller; Kern friction fit not verified in MVP. Reported as trend/ratio only. | assumed, verify before validation |
| GEO-01 | Tube count convention | `n_tubes_per_pass` is tubes per single pass; total bundle length is `n_tubes_per_pass * n_passes * tube_length_per_pass`. | to be confirmed with datasheet |
| PROP-01 | Density temperature correction | API-gravity definition (`sg60 = 141.5/(API+131.5)`, `rho_60 = sg60*999.016 kg/m³`) with ASSUMED linear coefficient `alpha = 0.00075 1/K`. Verify against ASTM D1250. | assumed, verify before validation |
| PROP-02 | Specific heat correlation | Placeholder linear form `cp(T) = a0 + a1*T + a2*T²` with unverified default coefficients (see `configs/assumptions.yaml`). | assumed, verify before validation |
| PROP-03 | Viscosity Walther (ASTM D341) | `log10(log10(nu+0.7)) = A - B*log10(T_K)` fitted from two lab points; constant form to be verified against ASTM D341. | assumed, verify before validation |
| PROP-04 | Thermal conductivity | Constant placeholder `0.13 W/(m·K)`, temperature-independent in MVP. | assumed, verify before validation |

## Pending verification

- **Incropera Table 11.3 cross-check** (`tests/unit/test_effectiveness.py::test_incropera_table_11_3_cross_check`): skipped manual reference check for 1-shell, even-tube-pass effectiveness formula at `NTU = 1.5, Cr = 1.0`.
- **Bowman et al. (1940) F-factor charts** (`HT-02`): verify analytical formula against published charts during Phase 1 review.
- **Original source check for HT-04, HT-05, HT-06, HT-07**: confirm coefficients and validity ranges before validation.
