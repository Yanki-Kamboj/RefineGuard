# Assumptions Register

This table is maintained by hand from `configs/assumptions.yaml` (the machine-readable source of truth). Every correlation in the codebase must reference an ID below. Values shown as `—` are non-numeric assumptions (see description).

| ID | Description | Value | Unit | Status | Source |
|---|---|---|---|---|---|
| ENERGY-01 | Constant cp over the temperature interval; negligible heat loss to ambient. | — | - | assumed | First-law energy balance. |
| PROP-01 | Density from API gravity: rho(T) = rho_60 * (1 - alpha * (T - 15.56)) with rho_60 = sg60 * 999.016 kg/m³ and sg60 = 141.5 / (API + 131.5). | 0.00075 | 1/K | assumed | API gravity definition; alpha ASSUMED, verify against ASTM D1250 tables. |
| PROP-02 | Specific heat cp(T) = a0 + a1 * T + a2 * T² with T in °C; placeholder coefficients. | a0=1900.0, a1=3.0, a2=0.0, t_ref_c=20.0 | J/(kg·K) | assumed | Placeholder linear form; replace with verified correlation in Phase 2 review. |
| PROP-03 | Viscosity interpolation log10(log10(ν + 0.7)) = A - B * log10(T_K), fitted from two lab points; ν in cSt. | 0.7 | cSt | assumed | ASTM D341 Walther form; verify constant form against ASTM D341 before validation. |
| PROP-04 | Thermal conductivity, temperature-independent in MVP. | 0.13 | W/(m·K) | default | Constant placeholder; replace with measured or correlated value. |
| HT-01 | Constant U and cp along the exchanger; single phase, no phase change. | — | - | assumed | Standard LMTD derivation. |
| HT-02 | TEMA 1-2 F-factor: equal flow split across tube passes, no leakage, constant U. | — | - | assumed | Bowman et al. (1940); verify against published charts during review. |
| HT-03 | Constant U and heat capacity rates along the exchanger. | — | - | assumed | Effectiveness-NTU method for one shell pass with even tube passes. |
| HT-04 | Tube-side turbulent correlations: Gnielinski for 3000 ≤ Re < 1e4 with 0.5 ≤ Pr ≤ 2000; Sieder-Tate turbulent for Re ≥ 1e4 with 0.7 ≤ Pr ≤ 16700. | — | - | assumed | Gnielinski and Sieder-Tate; verify coefficients and ranges against original sources. |
| HT-05 | Tube-side laminar Nu for Re < 2100; transition band 2100 ≤ Re < 3000 interpolated with 30 percent relative uncertainty. | — | - | assumed | Sieder-Tate laminar form; transition handled by linear Nu interpolation. |
| HT-06 | Shell-side Nu = 0.36 * Re^0.55 * Pr^(1/3) * (mu_b/mu_w)^0.14; assumed range 2000 ≤ Re ≤ 1e6 and 0.5 ≤ Pr ≤ 1000. | 0.36 | - | assumed | Commonly cited Kern-type form; verify against Kern (1950) or a current textbook. |
| HT-07 | Segmental baffles, ideal cross-flow, no leakage or bypass streams; lognormal model-form sigma_ln = 0.15. | 0.15 | - | assumed | Model-form uncertainty estimate; verify. |
| HT-08 | Overall U network retains the thick-wall term (r_o * ln(r_o/r_i)) / k_wall; uniform wall temperature. | — | - | assumed | Cylindrical wall resistance on the outside-area basis. |
| HT-09 | Shell cross-flow area A_s = clearance * D_s / 2 with clearance = ((pitch - d_outer) / pitch) * D_s. | — | - | assumed | Simplified estimate; replace with Kern full-bundle geometry in a later prompt. |
| HT-10 | Tube-side wall viscosity estimated as 0.9 * mu_cold_bulk; default cold density 800 kg/m3 when rho_cold not supplied. | 0.9 | - | assumed | Placeholder wall-viscosity ratio in series.py. |
| HT-11 | Default hot-side properties in MVP: rho_hot=780 kg/m3, k_hot=0.12 W/(m*K), mu_hot_bulk=0.002 Pa*s, mu_hot_wall=0.9*mu_hot_bulk. | — | - | default | Placeholder hot-side fluid properties in series.py. |
| HYD-01 | Tube-side friction factor forms; roughness not supported in MVP. | — | - | assumed | Petukhov smooth-tube friction factor; 64/Re for laminar flow. |
| HYD-02 | Tube-side return loss per pass = 4 * rho * v² / 2. | 4.0 | - | assumed | Kern-style return-loss allowance; verify against TEMA guidance. |
| HYD-03 | No wall-viscosity correction applied to pressure drop. | — | - | assumed | Not applied in MVP. |
| HYD-04 | Shell-side pressure drop reported as a trend and ratio only, not as a design check. | — | - | assumed | Friction factor supplied by caller; Kern fit coefficients not verified. |
| GEO-01 | n_tubes_per_pass is tubes per single pass; total bundle tube length = n_tubes_per_pass * n_passes * tube_length_per_pass. | — | - | assumed | To be confirmed with datasheet. |
| REF-01 | Calibration factor kappa = median(u_act / u_clean_phys) across independent non-trending post-cleaning windows; bootstrap 5th-95th half-width uncertainty. | — | - | assumed | Clean-reference calibration over post-cleaning steady windows. |
| ECON-01 | Constant crude mass flow rate and specific heat capacity when comparing clean vs actual outlet temperature. | — | - | assumed | Economic penalty calculation assumption. |
| ECON-02 | Linear furnace response to a small feed inlet temperature change (constant furnace thermal efficiency). | — | - | assumed | Furnace response simplification. |
| ECON-03 | Fuel price per GJ uncertainty modeled as lognormal with sigma_ln = 0.25. | 0.25 | - | assumed | Expert / market volatility placeholder for refinery fuel price. |
| ECON-04 | Direct cleaning cost uncertainty modeled as normal_rel with relative sigma = 0.20. | 0.20 | - | assumed | Turnaround / mechanical cleaning cost contingency placeholder. |
| ECON-05 | Cleaning downtime hours uncertainty modeled as normal_rel with relative sigma = 0.20 (strictly positive). | 0.20 | - | assumed | Cleaning duration contingency placeholder. |
| ECON-06 | Throughput margin per hour uncertainty modeled as normal_rel with relative sigma = 0.15. | 0.15 | - | assumed | Refinery unit margin variability placeholder. |
| ECON-07 | Post-cleaning effectiveness eta_clean uncertainty modeled as Beta(mean, sd). | — | - | assumed | Beta parameterization from user-supplied mean and sd. |
| ECON-08 | Furnace thermal efficiency uncertainty modeled as normal_abs with sigma = 0.02 in (0, 1]. | 0.02 | - | assumed | Fired heater efficiency instrument uncertainty placeholder. |

## Pending verification

- **Incropera Table 11.3 cross-check** (`tests/unit/test_effectiveness.py::test_incropera_table_11_3_cross_check`): skipped manual reference check for 1-shell, even-tube-pass effectiveness formula at `NTU = 1.5, Cr = 1.0`.
- **Bowman et al. (1940) F-factor charts** (`HT-02`): verify analytical formula against published charts during review.
- **Original source check for HT-04, HT-05, HT-06, HT-07**: confirm coefficients and validity ranges before validation.
- **PROP-01 alpha and PROP-03 Walther constant**: verify against ASTM D1250 / ASTM D341 before validation.
- **GEO-01 tube count convention**: confirm against the exchanger datasheet.
