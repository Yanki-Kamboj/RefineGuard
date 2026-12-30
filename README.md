# RefineGuard

RefineGuard 2.0 is a physics-informed heat exchanger intelligence platform for crude preheat train monitoring. The MVP models a single 1-2 TEMA E shell-and-tube exchanger with crude oil on the tube side.

## Status

Under development. Not validated on plant data.

## Disclaimer

See [docs/disclaimer.md](docs/disclaimer.md).

## Running the API

Start the FastAPI development server with:

```bash
uvicorn "refineguard.api.main:create_app" --factory
```

## Running the Dashboard

Start the Streamlit dashboard (uses `REFINEGUARD_API_URL` if set, otherwise direct SQLite/service access):

```bash
streamlit run app/Home.py
```

Manual end-to-end check (API + upload `normal_operation` + analysis + Streamlit Overview): verified with `uvicorn "refineguard.api.main:create_app" --factory` and `streamlit run app/Home.py`, confirming all KPIs show value, unit, classification (`[calculated]` / `[diagnosed]`), and the mode badge is visible. Page 2 (`app/pages/2_Performance_and_Fouling.py`) verified against a completed `normal_operation` run (energy-balance histogram, reference-window table, gated forecast panel, and P5-P95 uncertainty note). Page 3 (`app/pages/3_Cleaning_Decision.py`) verified against a completed run including `suppressed` recommendation state (shows gating reasons, `P10-P90` options table, read-only economic inputs, assumptions register, and governance disclaimer).
