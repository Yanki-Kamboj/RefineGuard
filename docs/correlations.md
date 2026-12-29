# Fluid Property Correlations

Every correlation below is a placeholder or approximate form used by the
RefineGuard MVP. **Status: assumed, verify before validation.** Each entry
carries an assumption ID registered in `docs/assumptions_register.md`.
No property value may be used in performance calculations without a
provenance tag (see `Provenance` in
`src/refineguard/engineering/properties.py`).

## Density from API gravity — PROP-01

- **Form:** `sg60 = 141.5 / (API + 131.5)` (standard API definition);
  `rho(60 °F) = sg60 * 999.016 kg/m³` (water density at 60 °F);
  `rho(T) = rho_60 * (1 - alpha * (T - 15.56))` with `alpha = 0.00075` 1/K (ASSUMED).
- **Validity range:** `0 < API <= 80`; `-20 °C <= T <= 300 °C`.
- **Provenance:** correlated.
- **Status:** assumed, verify before validation (verify `alpha` against ASTM D1250 tables).

## Specific heat capacity (placeholder linear) — PROP-02

- **Form:** `cp(T) = a0 + a1 * T + a2 * T²` (T in °C, cp in J/(kg·K)).
- **Coefficients:** placeholder defaults `a0 = 1900.0`, `a1 = 3.0`, `a2 = 0.0`,
  `t_ref_c = 20.0` (reference metadata only). Stored in `configs/assumptions.yaml`
  under the `PROP-02` entry; passed as arguments to keep the function pure.
- **Validity range:** none established (placeholder).
- **Provenance:** default (placeholder coefficients) or correlated (caller-supplied).
- **Status:** assumed, verify before validation (placeholder linear form; replace with
  verified correlation in Phase 2 review).

## Dynamic viscosity, ASTM D341 (Walther) — PROP-03

- **Form:** `log10(log10(nu + 0.7)) = A - B * log10(T_K)`, kinematic viscosity
  `nu` in cSt, `T_K` in kelvin. `A` and `B` are fitted from two lab points
  `(t_c, mu_pa_s, rho_kg_m3)`.
- **Unit conversions:** `nu [cSt] = mu [Pa·s] / rho [kg/m³] × 1e6`;
  `1 cSt = 1e-6 m²/s`; output `mu = nu * 1e-6 * rho(t_c)` with caller-supplied
  density at the target temperature.
- **Validity range:** lab-point kinematic viscosities must exceed 0.3 cSt
  (Walther log domain); distinct lab temperatures required.
- **Provenance:** lab.
- **Status:** assumed, verify before validation (verify the constant form against
  ASTM D341).

## Thermal conductivity (constant default) — PROP-04

- **Form:** `k = 0.13 W/(m·K)`, temperature-independent in the MVP (temperature
  argument accepted but unused).
- **Validity range:** none established (constant placeholder).
- **Provenance:** default.
- **Status:** assumed, verify before validation (constant placeholder; replace with
  measured or correlated value).
