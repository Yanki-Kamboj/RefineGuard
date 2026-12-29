# Synthetic Data Generator

## Isolation rule

- Code under `src/refineguard/synthetic/truth_model.py` is used **ONLY** for generating test data.
- Analysis code (every package under `src/refineguard/` except `synthetic/`) must never import from `src/refineguard/synthetic/truth_model.py` or `src/refineguard/synthetic/sensor_model.py`, or read files under `data/ground_truth/`.
- The truth model uses different discretization (finite-difference, multi-segment) and different correlations (Gnielinski for all tube-side flows, an exponential viscosity law, and a Dittus-Boelter-type shell correlation) than the analysis code.

## Inverse-crime mitigations

| Aspect | Analysis code | Truth model |
|---|---|---|
| Thermal discretization | Lumped 0-D LMTD (`F`-factor) and effectiveness-NTU | 1-D finite-difference marching across `N_SEGMENTS = 20` segments per pass |
| Tube-side convection | Regime-selected (Sieder-Tate laminar, transition interpolation, Gnielinski, Sieder-Tate turbulent) | Gnielinski for all tube-side flows with `Re` floored at 2300 |
| Viscosity law | ASTM D341 Walther form fitted from two lab points | Exponential Arrhenius-type law `mu_ref * exp(B * (1/T - 1/T_ref))` |
| Shell-side convection | Kern correlation (`0.36 * Re^0.55 * Pr^(1/3) * (mu_b/mu_w)^0.14`) | Dittus-Boelter-type shell correlation (`C_SHELL * Re^0.6 * Pr^0.33`) |
| Fouling & hidden states | Estimated from observations with Monte Carlo uncertainty | Stochastic Kern-Seaton gamma-process `R_f(t)`, cleaning events, viscosity drift, and hidden bypass fraction |

## Sensor model defaults

The defaults returned by `default_sensor_specs()` in `sensor_model.py` are **placeholder values** (not calibrated to any plant instrument): 0.5 °C temperature noise, 0.1 °C/year drift, 0.1 °C quantization, 0.1% dropout, 0.05% 5 °C outliers, 0.00005/day 6 h stuck runs, and 1% relative flow noise.
