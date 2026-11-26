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
- [ ] First dev model trained on 2005–2018. **The first run was stopped after Stage A + K=2 to switch machines.** Best validation pooled skill was 0.163 (day 1 0.358, day 4 0.103, day 8 −0.049); the log is in `runs/keep/core_v1_partial_log.jsonl`. **Re-run the full schedule** (HANDOFF.md §8).
- [x] Engine integration: `strata.engine.neural` (torch, 4 threads, inference mode, warm-up, `weights_only` load, self-contained state_dict); `load_twin` picks it up automatically; latency and shipped-model tests
- [ ] Gate **G1** on the local replica (hard gate on every window and shock)
- [ ] Export `artifacts/core.pt` plus `core.json` and the model card (`scripts/make_model_card.py`); the scan reaches 15/15 and `tests/test_shipped_model.py` unskips

## Phase 3: Score maximisation (P1)

- [ ] Ablation ladder rows 1–6 (MODEL.md §9) with projected points
- [ ] Receptive-field sweep against causality (near fraction, far fraction, propagation)
- [ ] Event-aware sampling, input-noise, and rollout-length tuning
- [ ] `strata.engine.calibration`: CSI-aware rain thresholds per lead bucket tuned on val; conditional variance restoration
- [ ] Stability audit: max |Δ|/σ for official shocks over 20+ windows < 4
- [ ] Final refit on 2005–2021; re-run the replica (in-sample sanity only); freeze weights
- [ ] Gate **G2**

## Phase 4: Engine extensions (P1/P2)

- [ ] P1 `/v1/meta`, `/v1/climatology`, `/v1/simulate` (binary formats), `/v1/multiverse` (batched branches, diff, certificate)
- [ ] P1 Strata-Ens: B-matrix EOFs from 1-day errors, γ calibration (spread-skill), `/v1/ensemble`
- [ ] P1 Impact Lens: heat, kharif, wind, flood (+ `scripts/build_geo.py` for population, states, clusters, basins); `/v1/impact`
- [ ] P2 Adjoint Lab: `/v1/sensitivity` (gradient check against finite differences), influence cone, `/v1/inverse` (+ SSE stream)
- [ ] P2 Balanced shocks (B-matrix regression completion), vortex stamp (cyclone seed)
- [ ] P2 Diagnostics: power spectra per lead (blur-o-meter), drift meter, long free-run stability (365 days)
- [ ] P3 4D-Var-lite observation nudging
- [ ] P3 Strata-Gen (CRPS stochastic core)

## Phase 5: Multiverse Studio (P1/P2)

- [ ] P1 Scaffold Vite + React + TS + Tailwind + Zustand; typed API client with binary decoders (Vitest)
- [ ] P1 `scripts/export_scenarios.py` produces the scenario pack (≤ 40 training-period events, float16 + JSON index)
- [ ] P1 Map renderer: d3-geo India (Natural Earth IND POV) + WebGL bicubic field layer + colormaps
- [ ] P1 Three-panel Multiverse plus time scrubber plus linked crosshair
- [ ] P1 Paint-to-shock brush (Gaussian, box, mask) plus presets plus OOD meter
- [ ] P1 Causality Certificate panel plus light-cone rings
- [ ] P1 Impact Lens cards (branch against prime)
- [ ] P1 Ensemble fan chart plus probability maps
- [ ] P1 Hindcast Arena (truth against forecast against baselines, per-lead bars)
- [ ] P2 Wind particle layer (GPU)
- [ ] P2 Adjoint Lab mode (sensitivity, cone animation, live inverse design)
- [ ] P2 Story Mode (5 beats) plus presenter typography plus keyboard shortcuts
- [ ] P2 Blur-o-meter and drift meter views; swipe mode
- [ ] P3 Bilingual bulletins (EN/HI); Copilot (optional, online only)
- [ ] Playwright smoke: load, paint, branch rendered, certificate shown

## Phase 6: Submission (P0)

- [ ] README: train and run instructions, architecture diagram, results table, scenario-pack note
- [ ] 2-page brief PDF. Page 1: model design, drift and blur prevention, failure modes. Page 2: visualisation and impact.
- [ ] Gate **G4**: clean clone, fresh venv with only the sandbox libraries, `docker run --network none`, validator, scan 15/15
- [ ] Demo rehearsal ×3 with timer; record the fallback video
- [ ] Freeze: final commit before the deadline, tag `submission`

---

## Open questions for the team

1. What are the hackathon deadline and team split (model / engine / Studio)? This sets how deep P2 goes.
2. Is any cloud GPU available? The M4 Pro is enough for v1, and a GPU would speed up ablations.
3. GitHub repo name and visibility timing: public at submission.
