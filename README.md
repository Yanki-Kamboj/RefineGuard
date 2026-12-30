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
