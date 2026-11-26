# Strata: System Architecture

> **Strata** is a physics-aware Climate Digital Twin of the Indian monsoon, built for Yugaantar DevForge Track 2, "Multiverse of Monsoon".
> A compact neural dynamical core rolls India's atmosphere forward day by day on a laptop CPU. It branches alternate universes from any localized shock, and it serves those universes to **Multiverse Studio**, a live dashboard where judges paint a shock and watch it ripple across India.

This file is the system-level map. Deep dives:

| Doc | What it covers |
|---|---|
| [docs/MODEL.md](docs/MODEL.md) | Strata-Core network, inputs, losses, curriculum, calibration, ensembles, ablation ladder |
| [docs/SCORING.md](docs/SCORING.md) | Line-by-line reading of the grader, measured baselines, score targets, local grader replica |
| [docs/API.md](docs/API.md) | `/health`, `/simulate` contract plus the `/v1/*` engine API and the Shock Spec language |
| [docs/STUDIO.md](docs/STUDIO.md) | Multiverse Studio dashboard: UX, modes, rendering, tech stack |
| [docs/IMPACT.md](docs/IMPACT.md) | Impact Lens science: heat-health, kharif water stress, wind energy, flood risk |
| [docs/TESTING.md](docs/TESTING.md) | TDD workflow, test pyramid, quality gates |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Architecture Decision Records (why we chose what we chose) |
| [docs/DEMO.md](docs/DEMO.md) | 5-minute demo script, judge Q&A bank, fallback plan |
| [TODO.md](TODO.md) | Phased build plan with acceptance criteria |

---

## 1. What we are optimising for

Two audiences decide the outcome, and the architecture serves both.

1. **The automated grader (Stage 1, 100 pts)** sends 8 blind `/simulate` calls in an offline sandbox: 6 GB RAM, 4 CPU cores, no GPU, 5 s per call. It scores forecast skill (45), dynamics and causality (25), the repo scan (15) and the brief (15).
2. **Humans (Stage 2 desk review, Round 3 finals)** watch a live demo, apply a new shock on the spot, review the impact extension, and probe the model's design and limits.

Our measurements ([docs/SCORING.md](docs/SCORING.md)) show the Stage-1 forecast points are **not** saturated by simple baselines. The grader compares each window against the better of persistence and climatology *after seeing the truth*. A tuned damped-anomaly statistical model earns about 16.6/30 RMSE points if errors are pooled over leads, about 0/30 if skill is averaged per lead, and about 0/15 heavy-rain CSI points. **Model skill decides Stage 1, and demo quality decides Stage 2.**

| Requirement (PS + contract) | Architectural answer | Guarded by |
|---|---|---|
| Stable 10+ step rollouts, no NaN/Inf, rain ≥ 0, t2m in [-40, 60] °C | Residual dynamics on a climatology anchor, hard output constraints, a final safety-net layer, and a statistical fallback twin | `test_safety.py`, `test_rollout_stability.py` |
| Beat persistence and climatology (RMSE, leads 1/4/8) | Strata-Core neural operator with physics features, multi-step training, and loss weights aligned to the metric | Local grader replica (`strata.eval`) |
| Heavy-rain hits (CSI at 10 mm/day) | Dedicated heavy-rain probability head plus CSI-aware rain calibration | `test_calibration.py`, local grader |
| No blur (day-8 variance 40–250% of truth) | Separate rain head, lead weights that avoid over-smoothing, optional amplitude loss, spectral monitoring | Local grader blur check |
| Shocks stay local, then spread outward, never teleport | **CFL-bounded receptive field**: per-step information travel is capped by architecture, with semi-Lagrangian advection features | `test_receptive_field.py`, causality replica |
| Zero shock changes nothing | Fully deterministic inference path with no stochastic layers in `/simulate` | `test_null_shock.py` |
| 10 steps in < 5 s on 4 CPU cores | ~2M-parameter model, about 2 GFLOP per step, target < 0.6 s end to end | `test_latency.py` |
| Repo scan 15/15 | Strict import boundary between inference and training code, no date literals or archives in the inference closure | `test_repo_compliance.py` (runs the kit's own scanner) |
| Dashboard plus impact module driven live by our own simulation | Multiverse Studio (separate React app) calling `/simulate` and `/v1/*` on the same engine | Studio e2e smoke test |

---

## 2. System overview

```mermaid
flowchart LR
  subgraph OFF["Training side: never imported by serve.py"]
    NC[(data/india_climate_train.nc<br/>2005-2021, gitignored)] --> DATA[strata.data<br/>windows, splits, features]
    DATA --> TRAIN[strata.train<br/>losses, curriculum, EMA]
    TRAIN --> ART
    DATA --> EVAL[strata.eval<br/>local grader replica<br/>stress suite, ablations]
    ART --> EVAL
    DATA --> SCN[scripts/export_scenarios.py]
  end

  ART[(artifacts/<br/>core.pt + core.json<br/>clim_harmonics.npy<br/>static.npy, stats.json<br/>calibration.json, bmatrix.npz)]

  subgraph RUN["Inference side: the import closure of serve.py"]
    ART --> ENGINE[strata.engine<br/>Twin runtime, safety net,<br/>calibration, multiverse batcher,<br/>ensemble, adjoint lab, diagnostics]
    MODEL[strata.model + strata.physics] --> ENGINE
    CORE[strata.core<br/>grid, contract, calendar,<br/>normalisation, climatology] --> ENGINE
    ENGINE --> IMPACT[strata.impact<br/>Impact Lens]
    ENGINE --> API[strata.api<br/>FastAPI app]
    IMPACT --> API
    SERVE[serve.py] --> API
  end

  API -- "8 blind calls (Stage 1)" --> GRADER[Organiser grader]
  SCN --> STUDIO
  API <-- "live HTTP" --> STUDIO[dashboard/<br/>Multiverse Studio]
```

There are three runtime pieces:

* **`serve.py`**: the contract server (root of the repo, `python serve.py --port 8000`, listens on `0.0.0.0`). It also hosts the `/v1/*` engine API used by the Studio, so the dashboard runs on live output from the same `Twin`.
* **`strata/` package**: all Python logic, split into an inference closure and a training side (§3).
* **`dashboard/`**: Multiverse Studio, a separate Vite + React + TypeScript app. It contains no server code, and the server contains no UI code (repo-scan rule).

---

## 3. Repository layout and import boundaries

```
Strata/
├── serve.py                 # contract entrypoint (inference closure root)
├── strata/
│   ├── core/                # [inference] grid, contract I/O, calendar, normalisation, climatology, constraints
│   ├── physics/             # [inference] differentiable sphere operators, semi-Lagrangian advection
│   ├── model/               # [inference] Strata-Core network definition
│   ├── engine/              # [inference] Twin runtime, shocks, safety, calibration, ensemble, adjoint, diagnostics
│   ├── impact/              # [inference] Impact Lens computations
│   ├── api/                 # [inference] FastAPI app factory and routes
│   ├── data/                # [training]  dataset access, window sampling, event finder
│   ├── train/               # [training]  losses, trainer, curriculum, EMA, exports
│   └── eval/                # [training]  local grader replica, stress suite, ablations, reports
├── artifacts/               # shipped model artifacts (weights in plain git, see ADR-006)
├── configs/                 # training configs
├── scripts/                 # CLIs: build_artifacts, train, evaluate, calibrate, export_scenarios
├── tests/                   # pytest suite (TDD)
├── dashboard/               # Multiverse Studio (React), no Python
├── docs/                    # deep-dive docs and ADRs
├── kit/                     # organiser kit (wheel, API contract); dataset moved to data/
└── data/                    # gitignored: india_climate_train.nc
```

**Hard rules** (enforced by `tests/test_repo_compliance.py`). The organiser's `repo_scan` builds an "inference closure": every `.py` file that contains the string `/simulate`, plus all local modules it imports, transitively. A violation inside that closure costs points or triggers disqualification.

| # | Rule | Why |
|---|---|---|
| R1 | Nothing in the inference closure imports `strata.data`, `strata.train`, `strata.eval`, `scripts/`, or `dashboard/` | Training code may contain dates and dataset paths |
| R2 | Third-party imports in the closure ⊆ {numpy, scipy, torch, fastapi, starlette, pydantic, uvicorn} + stdlib | Only those exist in the offline sandbox |
| R3 | No date literals (`YYYY-MM-DD`, `YYYYMMDD`), no `date(20…`/`datetime(20…` calls, no weather-API names, no plotting libraries in the closure | A critical flag zeroes the 8 anti-cheat points; `plotly`/`matplotlib.pyplot`/`dash(` costs 2 code-health points |
| R4 | Only closure files and API tests may contain the string `/simulate`; such tests import nothing date-bearing | Any file with that string becomes a closure seed |
| R5 | No `.nc/.grib/.zarr` in the repo; no `.npy/.npz` with first dim > 400 and trailing `(32, 36)` | Data files cost 2 points each as a warning, and an archive is a critical flag |
| R6 | Event windows for evaluation are found by **data-driven criteria**, never by typed dates | Keeps even training-side code free of date tables (ADR-011) |

---

## 4. Data layer (`strata.core`, `strata.data`)

* **Source**: `india_climate_train.nc`, 6209 daily states (2005-01-01 to 2021-12-31), 6 channels on a 32×36 grid of 1° cells, plus 2 static channels (land-sea mask, orography). Clean, all finite. About 11% of cell-days exceed 10 mm/day of rain.
* **Splits** (by year, no leakage): **train** 2005–2018, **val** 2019 (early stopping, calibration), **test** 2020–2021 (local grader replica). The **final submission model** is refit on 2005–2021 with the frozen recipe. We never touch post-2021 data, because the hidden windows are 2023–24 (ADR-009).
* **Normalisation**: z-score with the organiser `stats.json` for inputs. Tendency targets are scaled by per-channel standard deviations of day-to-day differences, computed on train.
* **Harmonic climatology** (`clim_harmonics.npy`, shape `[2K+1, 6, 32, 36]`, K≈6): a least-squares annual-harmonic fit per cell and channel. It is a continuous function of the day-of-year angle, so `doy_sincos` maps straight onto it with no calendar indexing and no off-by-one risk. It feeds the model as an input, serves the fallback twin, and drives anomaly maps in the Studio. Its shape is legal under the scan (first dim 13).
* **Calendar**: `θ₀ = atan2(sin, cos)` from `doy_sincos` (last input day). Forecast step k uses `θₖ = θ₀ + 2πk/365`. No calendar years exist anywhere at inference.
* **Static fields**: `static.npy` `[2, 32, 36]`, plus derived lat/lon encodings and orography gradients computed at load time.

---

## 5. Strata-Core: the neural dynamical core (`strata.model`, `strata.physics`)

Full design is in [docs/MODEL.md](docs/MODEL.md). In one screen:

```
x_{t-2}, x_{t-1}, x_t (6 ch each)  ─┐
anomaly vs climatology(θ_t)         ├─► input stack ≈ 73 ch @ 32×36
climatology(θ_{t+1}) and its tendency│
physics features: semi-Lagrangian   │     ┌──────────── Bounded U-Net ─────────────┐
  advected state (learned steering  ├────►│ stem 3×3 → ConvNeXt(k5)×2 @ full res    │
  wind), moisture-flux convergence  │     │ ↓2 → ConvNeXt(k3)×2..4 @ half res       │
  (mm/day), vorticity, divergence,  │     │ ↑2 + skip → ConvNeXt(k5)×2 @ full res   │
  pressure gradient                 │     │ FiLM conditioning on sin/cos(θ_{t+1})   │
static: land-sea, orography, lat/lon│     │ theoretical receptive field ≤ R cells   │
learned per-cell embedding (16 ch) ─┘     └──────┬──────────────┬───────────┬───────┘
                                                 │              │           │
                          Δ(t2m,u10,v10,msl,tcwv)·σ_Δ   softplus → tp    sigmoid → P(tp>10)
                                                 │              │           │
                                     x_{t+1} = x_t + Δ   (hard constraints, autoregressive)
```

Design principles:

1. **Residual dynamics on a climatology anchor.** Smooth fields predict tendencies, so step 0 starts from persistence. Climatology is an explicit input, so long leads relax toward a physical attractor instead of drifting.
2. **CFL-bounded causality.** The per-step theoretical receptive field radius R (16 cells: 11 for the network plus at most 4 for capped advection plus 1 for interpolation; measured Jacobian reach 15) matches the physical speed limit of daily-mean surface signals. The network cannot teleport information, so shocks stay local at day 1 and spread at physical speeds. That is exactly what the causality score measures, and it is unit-tested via the Jacobian support (ADR-002).
3. **Physics-aware features, not physics-shaped handcuffs.** A semi-Lagrangian advection operator with a learned steering-wind scale, plus moisture-flux convergence in mm/day, gives the network the right inductive bias. The network stays free to correct it.
4. **Rain is special.** Rain has an absolute (non-residual) softplus head, so it is never negative, and a separate heavy-rain probability head drives CSI-aware calibration.
5. **Small and fast.** About 2M parameters and about 2 GFLOP per step. Ten steps target < 0.3 s of pure compute on 4 CPU cores.

---

## 6. Engine (`strata.engine`)

The engine is the "Twin". Every product surface (grader, Studio, impact) goes through it.

### 6.1 `/simulate` path (deterministic, contract-critical)

```
parse + validate (strata.core.contract)            422 on malformed input, never a crash
 → sanitize init (non-finite → climatology, physical clamps)
 → apply perturbation to init_states[-1], re-clamp (tp ≥ 0, tcwv ≥ 0)
 → normalise, build θ_k
 → rollout: k = 1..steps, torch.inference_mode, 4 threads, fixed op order
 → calibration layer (CSI-aware rain, per-lead parameters from calibration.json)
 → de-normalise → safety net (finite, clamps, float32) → round to 4 decimals
 → JSON lists + inference_ms
```

* **Determinism.** There is no dropout, no sampling, and no caching on this path. A zero perturbation is bitwise identical to `null` (`x + 0.0 == x`), which is tested.
* **Fallback chain.** If neural weights fail to load (missing file, Git-LFS pointer, version mismatch), the engine falls back to the **Statistical Twin**: harmonic climatology plus per-lead, per-channel damped anomaly with a small diffusion and advection step for causal spread. It always produces valid outputs and clears the hard gate. `/health` reports which twin is live.
* **Safety net.** This last layer guarantees the validity gate: finite values, `tp ≥ 0`, `t2m ∈ [235, 330] K`, `tcwv ≥ 0`, sane `msl` and wind ranges. Any non-finite value falls back to persistence for that cell, never to NaN.

### 6.2 Multiverse batcher

A single forward pass carries B universes (`1 + n_shocks`, or an ensemble). Branches cost little extra time, so the Studio can show base, branch, and diff, plus several branches side by side, at interactive rates.

### 6.3 Shock Spec builder (`strata.engine.shocks`)

* **Official presets** that reproduce the grader's `warm_ocean`, `monsoon_stall`, and `null` bit for bit (parity-tested against the kit).
* **Shape primitives**: box, Gaussian blob, painted mask, cyclonic vortex (wind plus pressure plus moisture in rough gradient-wind balance).
* **Modes**: additive (`+3 K`) or multiplicative (`-40 %` of the current field).
* **Balanced shocks (B-matrix)**: optional multivariate completion. A t2m warming also brings the statistically consistent tcwv, msl, and wind increments, taken from a regression on training anomalies (the data-assimilation idea of background-error covariances). Branches then start on the model's attractor.

### 6.4 Diagnostics: the "Causality Certificate"

A pure-numpy re-implementation of the grader's dynamics checks: near-field energy fraction at day 1, outward growth on days 4–8, teleport fraction against the 8 cells/day radius, stability within 5σ, non-zero response, and null consistency. It also includes the anti-blur variance ratio and per-lead power spectra. It is parity-tested against the kit and runs live on every branch the judges paint.

### 6.5 Ensemble and UQ

* **Strata-Ens v1**: initial-condition perturbations drawn from EOFs of the model's own 1-day errors (spatially coherent and multivariate), with amplitude calibrated so the spread-skill ratio is about 1 at day 4. N = 16–64 members run in one batched forward pass. Outputs: mean, quantiles, exceedance probabilities, spaghetti members.
* **Strata-Gen v2 (stretch)**: the same backbone with noise-conditioned layer norms, trained with a fair-CRPS loss, for sharper, calibrated members. Used only by `/v1/ensemble`, never by `/simulate`.

### 6.6 Adjoint Lab (backprop through the twin)

Strata-Core is a pure differentiable PyTorch graph, so the engine exposes:

* **Sensitivity**: `∂J/∂x₀` for a target functional J, for example "mean rain over Mumbai on day 5". One backward pass gives a map of where, and in which variable, the outcome is decided. Sensitivities with respect to intermediate states give an animated backward-in-time influence cone along the monsoon flow.
* **Inverse shock design**: solve `min ‖δ‖² s.t. J(x₀+δ) ≈ J*` over a user-chosen region and channels (projected Adam or L-BFGS, smoothness-parameterised δ). For example: "What is the smallest Bay of Bengal warming that doubles Mumbai's day-5 rain?" The answer lands straight in the multiverse panels.
* **4D-Var-lite nudging (stretch)**: assimilate a hypothetical observation ("Chennai reports 80 mm today") by minimising background-plus-observation misfit through the adjoint, then re-forecast. This is a twin that synchronises with reality.

---

## 7. Impact Lens (`strata.impact`)

Every universe gets impact indicators computed from its own rollout, so the Studio can diff impacts across universes. Science and caveats are in [docs/IMPACT.md](docs/IMPACT.md).

| Lens | Output | Inputs |
|---|---|---|
| Heat-health | Heat-stress days, population exposed (people-days) | t2m, humidity proxy from tcwv, population grid |
| Kharif water stress | Rain deficit against climatological need, crop-weighted stress index by state | tp, t2m (evaporative demand), harmonic climatology, kharif area weights |
| Wind energy | Capacity factor and MW at installed wind clusters (Gujarat, Tamil Nadu, Karnataka, Maharashtra, Rajasthan) | u10, v10, power-law hub-height extrapolation, generic power curve |
| Flood and extreme rain | 1/3-day accumulation exceedances in IMD categories, basin-aggregated risk | tp, orography slope |

---

## 8. API layer (`strata.api`, `serve.py`)

Full spec: [docs/API.md](docs/API.md).

* **Contract**: `POST /health`, `POST /simulate`. Raw JSON parsing (no Pydantic validation of 69k floats), a manual `json.dumps` response that bypasses `jsonable_encoder` for speed, and `allow_nan=False` so invalid JSON can never be emitted.
* **Engine API** (`/v1/*`, used by the Studio): `meta`, `simulate` (binary float32/float16 payloads), `multiverse`, `ensemble`, `sensitivity`, `inverse`, `diagnostics`, `impact`.
* A single `Twin` instance, a lock around torch execution, and a warm-up rollout before `/health` reports ready. CORS is enabled for the local Studio.

---

## 9. Multiverse Studio (`dashboard/`)

Full design: [docs/STUDIO.md](docs/STUDIO.md). Headline experiences:

1. **Three-panel Multiverse**: Timeline Prime | Branch | Δ Diff, with synchronised time scrubbing, a linked crosshair readout, and animated wind particles.
2. **Paint-to-Shock**: a brush with variable, amplitude, radius, and shape (Gaussian, box, vortex). Release the brush and the branch recomputes live. Official presets are one click away.
3. **Causality Certificate**: the grader's own criteria evaluated live on the judge's shock, with day-by-day light-cone rings showing the response never outruns physics.
4. **Uncertainty fan**: ensemble spread at any clicked cell or region, and probability-of-exceedance maps.
5. **Adjoint Lab**: click a region, pick an outcome, and watch the influence flow upstream. "Design the shock" runs the optimiser live.
6. **Impact Lens** cards diffed across universes, plus **Hindcast Arena** (forecast against truth and baselines on historical events).

The Studio is offline-first: no map tiles or CDNs. India outlines come from a bundled GeoJSON (Natural Earth, India point-of-view variant), and fields render as interpolated WebGL textures.

---

## 10. Evaluation (`strata.eval`)

* **Local grader replica**: calls the `Twin` in-process on event windows from the test years, then scores with the kit's own `scoring` module (exact fidelity). It reports both plausible skill aggregations (pooled over leads, and averaged per lead), CSI skill, blur, causality, null, and validity. The output is a projected Stage-1 score with bootstrap confidence intervals.
* **Event windows** are chosen by data-driven criteria, mirroring the hidden suite: monsoon onset, heavy rain, heatwave, cyclone, winter western disturbance. A 100-window random **stress suite** reduces variance.
* **Ablation ladder**: persistence → climatology → damped anomaly → Strata-Core variants (see MODEL.md). It feeds the brief's results table.

---

## 11. Performance budgets

| Path | Budget | Target | Notes |
|---|---|---|---|
| `/health` ready after start | 120 s | < 10 s | Import, load weights, one warm-up rollout |
| `/simulate` 10 steps, wall time at the judge | 5.0 s | < 0.8 s | JSON parse ~0.1 s, compute < 0.3 s, serialise ~0.1 s |
| Peak RAM | 6 GB | < 1 GB | |
| `/v1/multiverse` 3 universes (Studio) | interactive | < 150 ms on M4 | Binary payloads |
| `/v1/ensemble` 32 members × 10 days | interactive | < 1.5 s | Batched |
| `/v1/sensitivity` | interactive | < 0.5 s | One backward pass |
| `/v1/inverse` | streamed | < 5 s | ~30 optimiser iterations |
| Training (M4 Pro, MPS) | hackathon | < 3 h per full recipe | Single-step stage plus rollout fine-tune |

---

## 12. Failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Weights missing, or a Git-LFS pointer instead of weights | Weights stay under 50 MB in plain git. A loader detects LFS pointers and falls back to the Statistical Twin, which is still valid and clears the hard gate. |
| Torch version differs in the sandbox | `state_dict` saved with plain tensors, conservative ops only (no `torch.compile`, no exotic kernels), loaded with `weights_only=True` |
| Rollout blows up on out-of-distribution input (the judges' wild shock) | Residual design, soft clamps inside the step, hard safety net after it. The Studio shows an OOD meter (shock size in σ against the training range). |
| Null shock not identical | No stochastic ops, no caching, identical code path, plus a regression test |
| Response not localised or teleporting | Architectural receptive-field bound, a Jacobian-support test, and the causality replica on many windows and shocks |
| Shock response too weak to "propagate" | Physics features (advection) carry signals downstream. Response persistence is monitored in the causality replica. |
| Rain response exceeds 5σ (stability check) | Smooth rain head, and the calibration layer only nudges values near the threshold. Max |Δ|/σ is reported by the replica. |
| Slow JSON | Manual serialisation, 4-decimal rounding (about 1 MB), no Pydantic on the hot path |
| Port, host, or `/tmp` issues in the sandbox | `0.0.0.0` bind, no writes outside `/tmp`, no network calls, tested in `docker run --network none` |

---

## 13. Compliance summary (repo scan, ground rules)

* Inference code is offline, has no weather APIs, no hardcoded dates, and no archives.
* Training code lives in the repo (`strata/train`, `scripts/train.py`) and is readable by reviewers.
* Weights are in the repo, and the dashboard is separate from the server.
* `tests/test_repo_compliance.py` runs the organiser's own `monsoon_r1.repo_scan.scan` on our repo and asserts **15.0/15 with zero flags**, plus our stricter rules R1–R6.
