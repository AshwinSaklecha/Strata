# Strata: a Climate Digital Twin of the Indian Monsoon

Yugaantar DevForge, Track 2: **Multiverse of Monsoon**.

Strata rolls India's atmosphere forward day by day: 2 m temperature, rain, 10 m wind, sea-level pressure, and column water vapour on a 32×36 grid of 1° cells. It also branches alternate universes from localised shocks, like a warmer Bay of Bengal or a weaker monsoon wind. A compact, physics-aware neural core runs on CPU in milliseconds. **Multiverse Studio** is a live dashboard where you paint a shock and watch it ripple across India, with causality diagnostics, uncertainty, adjoint sensitivity, and impact lenses.

**Project brief (2-page PDF): [docs/brief/Strata_brief.pdf](docs/brief/Strata_brief.pdf).** Ablations: [docs/ABLATIONS.md](docs/ABLATIONS.md).

> Status: see [TODO.md](TODO.md) for progress, [HANDOFF.md](HANDOFF.md) for the latest state, and [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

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

Training: `python scripts/train.py --config configs/core_v1.json` (dev model, validation on 2019), then
`python scripts/calibrate.py --artifacts runs/core_v1/export` (CSI-aware rain thresholds) and
`python scripts/evaluate.py --artifacts runs/core_v1/export --name core_v1_eval`. See [docs/MODEL.md](docs/MODEL.md).

## Multiverse Studio (dashboard)

```bash
.venv/bin/python serve.py --port 8000                # the twin, with the /v1 engine API
cd dashboard && npm install && npm run dev           # http://localhost:5173 (?api=http://host:8000 to point elsewhere)
```

* **Multiverse**: Timeline Prime, a Branch from a preset or a shock painted on the map, and their difference with the
  grader's causality checks evaluated live (response front and speed-limit rings), plus Impact Lens deltas.
* **Adjoint lab**: click a place and an outcome; one backward pass through the neural twin shows where today's state
  decides it, the influence cone flows back in time, and "Double it" designs the smallest smooth shock that does so.
* **Hindcast**: forecast against what happened and against persistence and climatology, lead by lead.
* Keys: space plays, arrows step days, 1/2/3 switch modes. Deep links: `?scenario=<id>&mode=adjoint&target=19,73&tday=5`.

The scenario pack (`dashboard/public/scenarios/`, built by `scripts/export_scenarios.py`) holds 25 data-driven event
windows from the 2005–2021 training archive as float16 binaries: demo initial conditions only, never read by `serve.py`.
Map outlines are Natural Earth (public domain, India point of view), built by `scripts/build_geo.py`.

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
