# Strata: Build Plan

The priority order is **qualify, then score, then wow**. Every task is TDD: write the test first. Check a box only when its acceptance criterion is verified.

Legend: **P0** must ship to qualify · **P1** needed to win the desk review · **P2** dominate the finals · **P3** only if time is left.

---

## Phase 0: Foundation (P0)

- [x] Read the kit end to end (scoring, contract, client, repo_scan, validator, template)
- [x] Measure baselines (persistence, climatology, damped anomaly), documented in `docs/SCORING.md`
- [x] Architecture docs: ARCHITECTURE, MODEL, SCORING, API, STUDIO, IMPACT, TESTING, DECISIONS, DEMO
- [x] Repo skeleton, dataset moved to gitignored `data/`, `.gitignore`, `pyproject.toml`, requirements
- [x] `strata.core.grid`: constants, `box_mask`, `lat_weights` (kit parity tests)
- [x] `strata.core.contract`: decode lists and b64, validate the request, `ContractError` (422 path)
- [x] `strata.core.calendar`: `doy_sincos` to angle, lead angles
- [x] `strata.core.normalize`: `Stats`, normalise and denormalise round-trip
- [x] `strata.core.climatology`: harmonic fit and evaluation, tp ≥ 0
- [x] `strata.core.constraints`: physical bounds, sanitise, clamp (validity gate)
- [x] `strata.engine.shocks`: official presets (kit parity), box, Gaussian, mask, Shock Spec builder, apply-and-clamp
- [x] `strata.engine.diagnostics`: validity, variance ratio, causality certificate (kit parity)
- [x] `strata.engine.baseline.StatisticalTwin`: damped anomaly plus a causal diffusion step (the fallback twin)
- [x] `strata.engine.twin`: `Twin` protocol, `load_twin` with a fallback chain, LFS-pointer detection
- [x] `strata.api.app` plus root `serve.py`: `/health`, `/simulate` (fast JSON path, 422 on bad input, CORS)
- [x] `scripts/build_artifacts.py`: stats, harmonic climatology, damping, static, built from `data/`
- [x] Compliance tests: kit `repo_scan` gives 15/15 with zero flags; import boundary; allowed libraries; no date literals
- [x] E2E: the server passes the kit `schema_validator`

**Gate G0: PASSED.** 128 tests green (1 skipped until weights exist). The kit validator reports "all checks passed" at 0.01–0.02 s per call. The kit scan's only flag is "no model checkpoint" (cleared in Phase 2). The compliance test checks a stricter-than-kit import closure.

## Phase 1: Data and evaluation harness (P0)

- [x] `strata.data.dataset`: year splits, windows, weighted window sampler (history 3 + K future), extremeness score (the archive is only 172 MB, so it is held in RAM; no memory-mapping needed)
- [x] `strata.data.regions` + `strata.data.events`: data-driven event finder (onset, heavy rain, heatwave, cyclone, western disturbance) over any year range, tested on planted synthetic events
- [x] `strata.eval.grader`: local replica using `monsoon_r1.scoring`; both aggregations; shocks; null; validity; bootstrap CI; strict-JSON report; text table
- [x] `scripts/evaluate.py`: evaluates any twin (baseline or neural). It runs an event suite (with all shocks plus null on every window) and a 100-window random stress suite, and prints the projected Stage-1 table
- [x] Baseline report for the Statistical Twin in `runs/keep/baseline/grader_report.json`: beats persistence at day 4 (SS 0.198, 90% of windows)
- [x] Metric-aligned weights `w[c, k]` and tendency σ_Δ computed on train, written to `train_stats.json` by `scripts/build_artifacts.py`
- [x] Onset detector validated against IMD Kerala onset dates 2005–2021: mean absolute error 3.1 days, 0 misses (validation script kept out of the repo, so no date table)
- [x] Real-data `eval` tests: 10 event windows found in 2020–21; the statistical twin clears the hard gate; the replica stays in its documented band

**Gate G-P1: PASSED.** 154 fast tests (1 skipped until weights exist), 2 e2e and 3 eval tests green. Baseline projection on the event suite (dev artifacts fitted on 2005–2018, tested on 2020–21):

| Part | Pooled | Per-lead |
|---|---|---|
| RMSE skill | 0.059 → 14.8/30 | −0.036 → 0/30 |
| CSI skill | 0.016 → 2.5/15 | |
| Anti-blur | 9.8/10 (rain day-8 ratio only 0.34) | |
| Causality | 11.25/15 (non-zero, localised, stable all pass; **propagates fails on every shock**) | |
| **Projected auto points** | **38.2/70** | **23.5/70** |

**What Phase 2 must beat:**
* Roughly double the pooled skill, and make per-lead skill positive (it needs a real gain at day 1).
* Real heavy-rain skill.
* Rain variance at day 8.
* A shock response that spreads outward (diffusion alone does not).

## Phase 2: Strata-Core v1 (P0, then P1)

- [x] `strata.physics.ops`: sphere gradient, divergence, vorticity, moisture-flux convergence (analytic-field tests), semi-Lagrangian advection (constants preserved, exact one-cell shifts, displacement capped at 4 cells), all differentiable
- [x] `strata.model.blocks`: ConvNeXt block, per-pixel LayerNorm (no global norms), FiLM, bounded U-Net; `receptive_field(config)` = 16 (network 11 + advection 4 + 1); Jacobian-support test (measured reach 15)
- [x] `strata.model.core.StrataCore`: 73-channel input assembly, residual, rain and heavy-rain heads, soft clip, positivity; starts as persistence; deterministic; 1.25M params; 58 ms for 10 steps on 4 CPU threads
- [x] `strata.train.losses`: lat-weighted metric-aligned MSE (exactly 1 at reference skill), lead boost ×2 at days 1/4/8, heavy-rain BCE (AMSE deferred to Phase 3, only if blur needs it)
- [x] `strata.train.trainer`: Stage A (one-step), Stage B (rollout curriculum with input noise), event-aware sampling, EMA, best-EMA selection on 2019 validation, JSONL logging, export
- [x] `scripts/train.py` (with `--bench`) plus `configs/core_v1.json`; the trainer saves the best checkpoint every epoch
- [x] Dev model trained on 2005–2018 (30 epochs, 62 min on an M5 with MPS; gradient checkpointing for K ≥ 8, best-of EMA/raw selection). Best validation pooled skill **0.203** (day 1 0.350, day 4 0.129, day 8 +0.029), raw weights at K=10 epoch 0. Log: `runs/keep/core_v1_log.jsonl`
- [x] Engine integration: `strata.engine.neural` (torch, 4 threads, inference mode, warm-up, `weights_only` load, self-contained state_dict); `load_twin` picks it up automatically; latency and shipped-model tests
- [x] Gate **G1** on the local replica (hard gate on every window and shock): see the table below
- [x] Export `artifacts/core.pt` plus `core.json`, `calibration.json`, `bmatrix.npz` and the model card; the kit scan reaches **15/15 with zero flags**; 253 tests, 0 skipped; e2e and eval green

**Gate G1: PASSED** (dev model on unseen 2020–21, calibration and safety net on; `runs/keep/core_v1_eval/grader_report.json`):

| Part | Statistical baseline | Strata-Core v1 |
|---|---|---|
| RMSE skill, pooled | 0.059 (14.8/30) | **0.175 (30/30)** |
| RMSE skill, per-lead | −0.036 (0/30) | **0.103 (25.7/30)** |
| Heavy-rain CSI skill | 0.016 (2.5/15) | **0.110 (15/15)** |
| Anti-blur | 9.8/10 | 9.9/10 (rain day-8 ratio 0.39) |
| Causality (10 windows × 2 shocks + null) | 11.25/15 | **13.88/15** (min 9.38; all stable, max 3.9σ) |
| **Projected auto points** | 38.2 / 23.5 | **68.8 / 64.5** of 70 |

Stress suite (100 random windows): pooled 0.145, per-lead 0.110 (27.5/30), CSI 0.116. `/simulate` over HTTP: 136 ms (shocked: ~300–470 ms, base + branch).

## Phase 3: Score maximisation (P1)

- [x] Ablation pieces A, B, C (`docs/ABLATIONS.md`, `scripts/ablation_table.py`): rollout training decisive (48.5 → 67.0 projected), physics features no measurable gain (0.180 pooled both ways), calibration +0.6, safety net +0.9
- [ ] Remaining ablation pieces (optional): D plain-MSE loss, F1–F3 receptive field 6/9/12 (short schedule, ~25 min each, `configs/abl_*.json` pattern)
- [ ] Event-aware sampling, input-noise, and rollout-length tuning
- [x] `strata.engine.calibration` + `scripts/calibrate.py`: CSI-aware rain thresholds per lead, tuned on 2019 with the kit's metrics (val CSI skill 0.080 → 0.105, RMSE skill unchanged)
- [x] Stability: branch-relative safety net (ADR-014), 4σ soft limit; all 20 official-shock tests stable (max 3.9σ; without it 5/20 fail, up to 9.1σ)
- [ ] Rain day-8 variance ratio 0.39 on event windows (needs 0.40): conditional variance restoration (worth ~0.04 pts)
- [x] Final refit on 2005–2021 (`configs/core_v1_refit.json`, end-of-schedule EMA, 76 min) **shipped** with the dev-tuned calibration and a refit B-matrix (γ 3, spread/skill 0.51). In-sample replica sanity: 69.4/70, all shocks stable, causality 14.44, rain blur 0.42 (`runs/keep/core_v1_refit_eval`)
- [ ] Gate **G2**

## Phase 4: Engine extensions (P1/P2)

- [x] P1 `/v1/meta`, `/v1/climatology`, `/v1/simulate` (list/b64/b64f16), `/v1/multiverse` (batched branches, diff, certificate, impact deltas, raw response size)
- [x] P1 Strata-Ens: B-matrix EOFs of 1-day errors (32 modes, 41% of variance), γ capped at 3 (one day of change; day-4 spread/skill 0.43: initial-state uncertainty only), `/v1/ensemble`
- [x] P1 Impact Lens: heat, kharif, wind, flood with coarse in-code geography (ADR-016); `/v1/impact`; map outlines via `scripts/build_geo.py`
- [x] P2 Adjoint Lab: `/v1/sensitivity` (finite-difference and causality tests), influence cone, `/v1/inverse` (no SSE stream yet)
- [x] P2 Vortex stamp: `{"shape": "vortex"}` cyclone seed (balanced low, moist core, zero beyond 4 radii) + "Cyclone seed" preset
- [ ] P2 Balanced shocks (B-matrix regression completion)
- [ ] P2 Diagnostics: power spectra per lead (blur-o-meter), drift meter, long free-run stability (365 days)
- [ ] P3 4D-Var-lite observation nudging
- [ ] P3 Strata-Gen (CRPS stochastic core)

## Phase 5: Multiverse Studio (P1/P2)

- [x] P1 Scaffold Vite + React + TS + Zustand (plain CSS tokens instead of Tailwind); typed API client with binary decoders (Vitest, 13 tests)
- [x] P1 `scripts/export_scenarios.py`: 25 data-driven training-period events (5 per category), float16 + JSON index, 4.3 MB
- [x] P1 Map renderer: Canvas2D bicubic field layer (32×36 upsampled 6×) + Natural Earth India-POV outlines and states + colormaps
- [x] P1 Three-panel Multiverse plus time scrubber plus linked probe
- [x] P1 Paint-to-shock brush (Gaussian) plus presets plus σ meter
- [x] P1 Causality Certificate panel plus light-cone rings (response front and grader speed limit, marching squares)
- [x] P1 Impact Lens cards (branch against prime, plain-language deltas)
- [x] P1 Ensemble 80% band and heavy-rain chance in the probe (no probability maps yet)
- [x] P1 Hindcast view (truth against forecast against persistence and climatology, per-lead bars and skill)
- [x] P2 Wind particle layer (Canvas2D trails; reduced motion respected)
- [x] P2 Adjoint Lab mode (smoothed sensitivity, backward cone animation, "Double it" / "Halve it" inverse design into the multiverse)
- [x] P2 Story Mode (7 beats with live numbers, S / N / B / Esc) plus keyboard shortcuts plus deep links
- [ ] P2 Blur-o-meter and drift meter views; swipe mode
- [ ] P3 Bilingual bulletins (EN/HI); Copilot (optional, online only)
- [ ] Playwright smoke: load, paint, branch rendered, certificate shown

## Phase 6: Submission (P0)

- [x] README: train and run instructions, Studio, scenario-pack note (results live in TODO and the brief)
- [x] 2-page brief PDF (`docs/brief/Strata_brief.pdf`, source `brief.html`, rendered by headless Chrome). Page 1: model design, drift and blur prevention, failure modes, held-out results. Page 2: Studio, adjoint lab, Impact Lens. Refresh figures/numbers if the shipped model changes
- [ ] Gate **G4**: clean clone on a read-only copy + kit validator **passed** (neural core, all checks); scan 15/15 **passed**; still to do: `docker run --network none` with only the sandbox libraries (needs Docker Desktop running)
- [ ] Demo rehearsal ×3 with timer; record the fallback video
- [ ] Freeze: final commit before the deadline, tag `submission`

---

## Open questions for the team

1. What are the hackathon deadline and team split (model / engine / Studio)? This sets how deep P2 goes.
2. Is any cloud GPU available? The M4 Pro is enough for v1, and a GPU would speed up ablations.
3. GitHub repo name and visibility timing: public at submission.
