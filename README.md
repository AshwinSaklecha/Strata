# Strata: a Climate Digital Twin of the Indian Monsoon

Yugaantar DevForge, Track 2: **Multiverse of Monsoon**.

Strata rolls India's atmosphere forward day by day: 2 m temperature, rain, 10 m wind, sea-level pressure, and column water vapour on a 32×36 grid of 1° cells. It also branches alternate universes from localised shocks, like a warmer Bay of Bengal or a weaker monsoon wind. A compact, physics-aware neural core runs on CPU in milliseconds. **Multiverse Studio** is a live dashboard where you paint a shock and watch it ripple across India, with causality diagnostics, uncertainty, adjoint sensitivity, and impact lenses.

> Status: Phases 0–1 done (contract server, fallback twin, local grader replica). Phase 2 neural core code is done and tested; the dev model needs a full training run (see HANDOFF.md §8). See [TODO.md](TODO.md) for progress and [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

## Quick start

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements-dev.txt
# put india_climate_train.nc in data/ (from the organiser kit release)
.venv/bin/python scripts/build_artifacts.py          # climatology, damping, static fields -> artifacts/
.venv/bin/python -m pytest                           # fast test suite
.venv/bin/python serve.py --port 8000                # contract server on 0.0.0.0:8000
.venv/bin/python -m monsoon_r1.schema_validator http://localhost:8000
```

Local Stage-1 replica (scored with the organiser's own code on data-driven windows from the 2020–21 holdout):

```bash
.venv/bin/python scripts/build_artifacts.py --last-year 2018 --out runs/dev_artifacts   # train-years-only artifacts
.venv/bin/python scripts/evaluate.py --artifacts runs/dev_artifacts --name baseline     # projected score table
.venv/bin/python -m pytest -m eval                                                      # real-data gates
```

Training (Phase 2): `python scripts/train.py --config configs/core_v1.json`. See [docs/MODEL.md](docs/MODEL.md).

## Repository map

| Path | Purpose |
|---|---|
| `serve.py` | Contract server (`/health`, `/simulate`) plus the `/v1` engine API |
| `strata/core`, `physics`, `model`, `engine`, `impact`, `api` | Inference side (what `serve.py` imports) |
| `strata/data`, `train`, `eval`, `scripts/` | Training and evaluation side (never imported by the server) |
| `artifacts/` | Shipped model artifacts (weights, climatology harmonics, static fields, stats) |
| `dashboard/` | Multiverse Studio (React), separate from the server |
| `docs/` | Design docs and ADRs |
| `kit/` | Organiser kit (wheel and API contract) |

## Data and integrity

* Training data: the organiser's `india_climate_train.nc` (2005–2021). It is not committed, so put it in `data/`.
* The server is fully offline, with no weather APIs, no hardcoded dates, and no archives of past weather. The shipped climatology is a 13-coefficient annual harmonic fit.
* We never use post-2021 data.
