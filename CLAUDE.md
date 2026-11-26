# CLAUDE.md: Strata project rules

Strata is a Climate Digital Twin for Yugaantar DevForge Track 2 ("Multiverse of Monsoon").

**New session? Read `HANDOFF.md` first.** It holds the context, findings, status, and next steps from earlier sessions. Then read `ARCHITECTURE.md`, then `TODO.md` for the current phase.

## Non-negotiable compliance rules (the organiser repo scanner punishes these)

The inference closure is `serve.py` plus every local module it imports transitively, plus any `.py` file containing the string `/simulate`.

1. Never import `strata.data`, `strata.train`, `strata.eval`, `scripts/`, or `dashboard/` from `serve.py`, `strata.api`, `strata.engine`, `strata.model`, `strata.physics`, `strata.core`, or `strata.impact`.
2. Third-party imports inside the closure are limited to numpy, scipy, torch, fastapi, starlette, pydantic, uvicorn, and the standard library. Nothing else exists in the offline sandbox.
3. The closure must contain no date literals (`2019-05-03`, `20190503`), no `date(20…`/`datetime(20…`, no weather-API or dataset names (weatherbench2, cdsapi, imdlib, open-meteo, arco-era5, …), and no plotting or UI libraries (plotly, matplotlib.pyplot, streamlit, gradio, `dash(`). This applies even in comments and docstrings.
4. Only closure files and API tests may contain the string `/simulate`. Such test files must not import date-bearing modules.
5. Never commit `.nc/.grib/.zarr` files, and never commit `.npy/.npz` with first dim > 400 and trailing shape `(32, 36)`. The dataset lives in gitignored `data/`.
6. Never use or download post-2021 weather data (the hidden test is 2023–24).
7. Event windows are found with data-driven criteria, never typed date tables.

`tests/test_repo_compliance.py` enforces all of this. Keep it green.

## Workflow

* TDD: write a failing test, then make it pass, then refactor. Tests that need `data/` or trained weights must skip cleanly when those are absent.
* Fast suite: `.venv/bin/python -m pytest`. E2E: `-m e2e`. Evaluation: `-m eval`.
* Use `.venv/bin/python -m pip`, not `.venv/bin/pip` (the venv was copied, so the pip shebang is stale).
* The kit (`monsoon_r1`) is a dev-only oracle for parity tests and the local grader. Runtime code must never import it.
* `/simulate` must stay deterministic: no dropout, sampling, or caching on that path.
* Physical units on the wire, always. Channel order: t2m, tp, u10, v10, msl, tcwv.

## Layout

`strata/core` (contract, grid, calendar, normalisation, climatology, constraints) · `strata/physics` · `strata/model` · `strata/engine` (twin, shocks, safety, diagnostics, calibration, ensemble, adjoint) · `strata/impact` · `strata/api` belong to the inference side. `strata/data` · `strata/train` · `strata/eval` · `scripts/` belong to the training side. `dashboard/` is the React Studio.
