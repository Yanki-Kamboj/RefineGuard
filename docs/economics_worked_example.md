# Fuel Penalty Worked Example (Placeholder Numbers)

This worked example illustrates the ε-NTU fuel-penalty calculation step by step using simple placeholder numbers (**not plant data**). It is independently reproduced in `tests/unit/test_penalty.py::test_worked_example_independent_reproduction`.

## 1. Inputs

| Quantity | Value | Unit |
|---|---|---|
| Outside heat-transfer area, $A$ | `80.0` | m² |
| Cold capacity rate, $C_{\text{cold}}$ | `40,000` | W/K (`40 kW/K`) |
| Hot capacity rate, $C_{\text{hot}}$ | `50,000` | W/K (`50 kW/K`) |
| Hot inlet temperature, $T_{h,\text{in}}$ | `300.0` | °C |
| Cold inlet temperature, $T_{c,\text{in}}$ | `150.0` | °C |
| Clean overall coefficient, $U_{\text{clean}}$ | `500.0` | W/(m²·K) |
| Actual overall coefficient, $U_{\text{actual}}$ | `400.0` | W/(m²·K) |
| Furnace efficiency, $\eta$ | `0.85` | - |
| Fuel price (LHV thermal basis) | `10.0` | $/GJ |

## 2. Capacity ratio and effectiveness (1-2 TEMA E)

- $C_{\min} = \min(40{,}000,\; 50{,}000) = 40{,}000\;\text{W/K}$
- $C_r = 40{,}000 / 50{,}000 = 0.8$
- $s = \sqrt{1 + 0.8^2} = \sqrt{1.64} \approx 1.280625$

Using $\varepsilon = \frac{2}{1 + C_r + s\,\frac{1 + e^{-\text{NTU}\,s}}{1 - e^{-\text{NTU}\,s}}}$:

- **Clean:** $\text{NTU}_{\text{clean}} = \frac{500 \times 80}{40{,}000} = 1.0 \implies \varepsilon_{\text{clean}} \approx 0.4919$
- **Actual:** $\text{NTU}_{\text{actual}} = \frac{400 \times 80}{40{,}000} = 0.8 \implies \varepsilon_{\text{actual}} \approx 0.4430$

## 3. Cold outlet temperatures and lost recovery duty

- $T_{c,\text{out,clean}} = 150.0 + \varepsilon_{\text{clean}} (300.0 - 150.0) \approx 223.78\;\text{°C}$
- $T_{c,\text{out,actual}} = 150.0 + \varepsilon_{\text{actual}} (300.0 - 150.0) \approx 216.45\;\text{°C}$
- $\Delta Q_{\text{lost}} = C_{\text{cold}} (T_{c,\text{out,clean}} - T_{c,\text{out,actual}}) / 1000 \approx 293.35\;\text{kW}$

## 4. Furnace fuel heat input and hourly cost

- Fuel heat input: $Q_{\text{fuel}} = \Delta Q_{\text{lost}} / \eta \approx 293.35 / 0.85 \approx 345.12\;\text{kW}$
- Fuel energy rate: $345.12 \times 3.6 / 1000 \approx 1.2424\;\text{GJ/h}$
- **Hourly fuel penalty cost:** $1.2424 \times 10.0 \approx \$12.42/\text{h}$

*(Cost is computed directly on fuel heat input $Q_{\text{fuel}}$, never on duty $\Delta Q_{\text{lost}}$, and LHV is not double-counted.)*
