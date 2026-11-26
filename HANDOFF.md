# HANDOFF: start here (context for a new Claude session)

This file carries everything the previous sessions knew that is **not** obvious from the code. Read it fully, then `CLAUDE.md` (rules), `ARCHITECTURE.md` (design), and `TODO.md` (plan and status). Last updated in the second session: the neural dev model is shipped (Gate G1 passed, scan 15/15), the engine API, Impact Lens, Adjoint Lab, ensemble and Multiverse Studio are built, and the final 2005–2021 refit was training.

---

## 1. The project in one paragraph

**Strata** is our team's entry for the Yugaantar DevForge hackathon, **Track 2 "Multiverse of Monsoon"**. It is a physics-aware Climate Digital Twin of India: from 3 days of state (6 channels on a 32×36 grid of 1° cells, daily), it rolls the weather forward day by day (`/simulate`) and branches "alternate universes" when a localised shock is applied. An organiser grader calls our `serve.py` offline (CPU only, 4 cores, 6 GB, 5 s per 10-step call). Then human judges review a live demo, where they apply a shock on the spot, look at the impact extension, and ask about the model. **The team's goal is to win, not just qualify.** Competitors also use Claude, so we need standout features beyond the spec (see §7) and a very impressive dashboard.

GitHub: `https://github.com/AshwinSaklecha/Strata` (branch `main`). Collaborators include `Vikramaditya144`.

## 2. Status (updated after the second session)

* **Phases 0–1: DONE.** Contract server, statistical fallback twin, local grader replica, event finder.
* **Phase 2: DONE.** Dev model `strata-core-core_v1` (1.25M params, trained 2005–2018, 30 epochs, 62 min on an Apple M5 / MPS) is **shipped in `artifacts/`** with `calibration.json` and `bmatrix.npz`.
  * Best validation (2019) pooled skill **0.203** (day 1 0.350, day 4 0.129, day 8 +0.029). Log: `runs/keep/core_v1_log.jsonl`.
  * **Gate G1 on unseen 2020–21 (kit scoring): 68.8/70 pooled, 64.5/70 per-lead** (baseline 38.2 / 23.5): RMSE 30/30 pooled (0.175) and 25.7/30 per-lead (0.103), CSI 15/15 (0.110), blur 9.9/10, causality 13.88/15, hard gate passes on every window. Report: `runs/keep/core_v1_eval/grader_report.json`, table in `TODO.md`.
  * Kit repo scan **15/15, zero flags**. 253 fast tests (0 skipped), e2e 2/2, eval 3/3. `/simulate` over HTTP 136 ms (shocked 300–470 ms).
* **Phase 3: mostly done.** CSI-aware rain calibration (`strata/engine/calibration.py`, `scripts/calibrate.py`), branch-relative 4σ safety net (ADR-014). **Final refit on 2005–2021 is shipped** in `artifacts/` (`strata-core-core_v1_refit`, end-of-schedule EMA; log `runs/keep/core_v1_refit_log.jsonl`; in-sample sanity replica 69.4/70). Held-out claims use the dev model's G1. **Ablations deferred by team decision** (see TODO).
* **Phase 4: P1 done, P2 partly.** `/v1/meta|climatology|simulate|multiverse|impact|ensemble|sensitivity|inverse` (`strata/api/v1.py`), Impact Lens (`strata/impact/`), Adjoint Lab (`strata/engine/adjoint.py`), Strata-Ens (`strata/engine/ensemble.py`). Left: balanced/vortex shocks, blur-o-meter, 4D-Var-lite.
* **Phase 5: P1 and most P2 done.** Multiverse Studio in `dashboard/` (Vite + React + TS + Zustand, Canvas2D): Multiverse, Adjoint lab, Hindcast, Story mode, wind particles, ensemble band. See README "Multiverse Studio".
* **Phase 6: not started** (brief PDF, clean-machine offline gate G4, demo rehearsal, freeze).

## 3. Setting up the new machine

```bash
git clone https://github.com/AshwinSaklecha/Strata.git && cd Strata
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # includes ./kit/monsoon_r1_kit-1.0.0-py3-none-any.whl
.venv/bin/python -m pip install --resume-retries 60 --timeout 60 torch   # big download, the network was flaky before
```

* **The dataset is NOT in git, on purpose** (the grader penalises `.nc` files in the repo). Get `india_climate_train.nc` (about 123 MB) from the organiser kit's Releases page or from a teammate. Put it at **`data/india_climate_train.nc`**. Verify with `shasum -a 256` against `kit/SHA256SUMS.txt` (`f37bdbd0…`).
* With data present: `.venv/bin/python scripts/build_artifacts.py` rebuilds `artifacts/` (it is already committed, so this is only needed if you change the fit).
* Tests: `.venv/bin/python -m pytest` (fast) · `-m e2e` (boots `serve.py`, runs the kit validator) · `-m eval` (real-data gates; needs `data/`).
* Manual check: `.venv/bin/python serve.py --port 8000`, then `.venv/bin/python -m monsoon_r1.schema_validator http://localhost:8000`.
* The kit's source (scoring, contract, repo_scan, validator, template server) is inside the wheel. To read it: `unzip -o kit/monsoon_r1_kit-1.0.0-py3-none-any.whl -d /tmp/kit && ls /tmp/kit/monsoon_r1`. **`scoring.py` and `repo_scan.py` are the ground truth for everything below.**

## 4. Hard-won facts about the grader (verified in the kit source)

Full detail is in `docs/SCORING.md`.

* **Stage 1 = 100 points**: RMSE skill 30, heavy-rain CSI 15, anti-blur 10, causality 15, repo scan 15, brief 15.
* **RMSE skill** per window is `1 − RMSE/min(RMSE_persistence, RMSE_climatology)`, per channel, lat-weighted, at leads 1, 4 and 8. The **better reference is picked with hindsight per window**, which is a tough bar. Full marks need mean skill ≥ 0.12. The kit's `rmse_lat` probably pools squared error over the 3 leads before the square root ("pooled"), but per-lead averaging is possible. **Optimise for both.**
* **Measured** on the 2020–21 holdout (200 random windows), for a tuned damped-anomaly statistical model: pooled skill 0.066 (16.6/30 points), per-lead skill −0.004 (0/30), CSI skill about 0 (0/15). **The neural model must roughly double baseline skill, and needs a heavy-rain head.**
* **Anti-blur** uses full fields at day 8. Variance ratio must be ≥ 0.4. Climatology rain in June–September only reaches **0.36**, so rain is the risk channel.
* **Causality**. Energy is `Σ_c (Δ_c/std_c)²` with `stats.json` std.
  * ≥ 60% of day-1 energy within 3 cells of the shock box;
  * outside energy on days 4–8 must grow (> 1.5× day 1 and > 2% of the peak);
  * less than 5% of energy beyond `3 + 8(k+1)` cells on day k (no teleport);
  * max |Δ|/std ≤ 5 (**about 38 mm/day of rain difference at one cell fails it**);
  * the null shock must be identical within 1e-3·std.
* **Official shocks** (implemented bit-exactly in `strata/engine/shocks.py`):
  * `warm_ocean`: +3 K t2m and +15% tcwv, Bay of Bengal box lat 8–20, lon 82–94 (144 cells);
  * `monsoon_stall`: −40% u10 and v10, Arabian Sea box lat 8–20, lon 65–75 (120 cells).
* **Hidden test windows** are 2023–24 extremes: monsoon onset, heavy rain, heatwave, cyclone, winter western disturbance. **Never use post-2021 data** (integrity).

## 5. Repo-scan traps (the most dangerous part; enforced by `tests/test_repo_compliance.py`)

* Any `.py` file containing the string `/simulate` becomes an "inference seed". It and all its local imports are scanned for date literals (`2019-05-03`, `20190503`), `date(20…`/`datetime(20…`, weather-API or dataset names, and plotting libraries (`plotly`, `matplotlib.pyplot`, `streamlit`, `dash(`). **This includes comments and docstrings.**
* `.nc/.zarr/.grib` files in the repo cost 2 points each. `.npy/.npz` with first dim > 400 and trailing `(32, 36)` is a critical "archive" flag.
* A checkpoint file > 1 KB (`.pt` etc.) is required, otherwise there is a critical flag. **The only current scan flag is "no model checkpoint", and it clears once `artifacts/core.pt` exists in Phase 2.** Code health is already 6.5/7.
* **The kit scanner does not follow `..` relative imports**, so it under-scans. Our test computes a stricter "true closure" and checks the union. Keep using it.
* `.gitignore` must anchor the dataset dir as `/data/`. An unanchored `data/` would also hide the `strata/data/` code package; this bug was caught before the first push and is now tested.
* Event windows for evaluation must be found by **data-driven criteria**, never typed date tables.
* Weights go in **plain git (no LFS)**. An organiser clone without `git lfs pull` would ship pointer files. The loader already detects LFS pointers and falls back to the statistical twin.

## 6. Key architecture decisions (rationale in `docs/DECISIONS.md`)

1. **Custom model trained from scratch.** Pretrained weather models (GraphCast, Pangu, …) need global upper-air 6-hourly data, and the rules require weights built during the hackathon.
2. **Strata-Core**: a 1.25M-parameter **Bounded U-Net** (ConvNeXt blocks, one downsample, FiLM conditioning on the day-of-year angle).
   * Its per-step receptive field is capped at 16 cells (network 11, plus advection ≤ 4, plus 1 for interpolation; measured reach 15). **Causality holds by construction**, with no spectral or global attention mixing.
   * Residual heads for t2m, u10, v10, msl and tcwv; an absolute softplus head for rain; a heavy-rain probability head.
   * Physics input features: semi-Lagrangian advection with a learned steering-wind scale, moisture-flux convergence in mm/day, vorticity, divergence, pressure gradient.
   * Climatology input from the shipped harmonic climatology.
3. **Metric-aligned loss**: weight per channel and lead = `1/min(MSE_persist, MSE_clim)`. Multi-step rollout fine-tuning follows a K = 2→4→6→10 curriculum.
4. **`/simulate` is deterministic.** Rain is post-processed with **CSI-aware threshold calibration** (if P(rain > 10) ≥ τ, push the value just over 10). Ensembles and the adjoint are only for the `/v1` dashboard API.
5. **Splits**: train 2005–2018, val 2019, test 2020–2021. The final model is refit on 2005–2021.
6. **Fallback chain**: neural, then the statistical twin, then an emergency twin. The server always comes up "ready" with valid output.
7. **One FastAPI app** serves the contract plus `/v1/*`. The dashboard (`dashboard/`, React + TypeScript + Vite + WebGL + d3-geo, offline) is separate. The scan requires the server to contain no UI code.

## 7. Planned "wow" features (the differentiators; specs in `docs/STUDIO.md`, `docs/API.md`, `docs/IMPACT.md`)

* The user's ideas: **inverse shock mode** (adjoint sensitivity by backprop through the rollout), a **3-panel multiverse diff UI with paint-to-shock**, and **live uncertainty** (batched ensemble fan).
* Our additions:
  * a live **Causality Certificate** (the grader's own checks on the judge's shock, plus light-cone rings);
  * a backward-in-time **influence cone** animation;
  * 4D-Var-lite "nudge the twin with an observation";
  * balanced (B-matrix) shocks and a cyclone vortex seed;
  * the **Impact Lens**: heat-health exposure, kharif water stress, wind-energy loss, flood risk, diffed between universes;
  * a Hindcast Arena (forecast against truth and baselines);
  * a blur-o-meter (power spectra);
  * Story Mode for the 5-minute demo (`docs/DEMO.md`);
  * stretch: bilingual (EN/HI) template bulletins.
* Priority order: **qualify, then score, then wow**. P0/P1/P2/P3 labels are in `TODO.md`.

## 8. What to do next

1. ~~Finish the refit~~ (done) (if `runs/core_v1_refit/export/core.pt` exists, it finished; otherwise re-run
   `.venv/bin/python scripts/train.py --config configs/core_v1_refit.json > runs/core_v1_refit.out 2>&1`, about 75 min).
2. ~~For the refit export~~ (done): copy the **dev-tuned** `calibration.json` (tuned out-of-sample on 2019; tuning on 2019–21 would be in-sample for the refit), then
   `scripts/fit_ensemble.py --artifacts runs/core_v1_refit/export --eof-years 2005 2021 --val-years 2019 2021` (γ capped at 3),
   and `scripts/evaluate.py --artifacts runs/core_v1_refit/export --name core_v1_refit_eval` (2020–21 is now in-sample: a sanity check only, the honest held-out numbers are the dev model's G1).
3. ~~Copy `core.pt`~~ (done):, `core.json`, `calibration.json`, `bmatrix.npz` into `artifacts/`, re-run `make_model_card.py`, `pytest`, `-m e2e`, `-m eval`. Commit.
4. Phase 6: 2-page brief (numbers from the G1 report, figures from the Studio via headless Chrome, see §11), clean-machine offline test (fresh venv with only the sandbox libraries, `serve.py`, kit validator, scan), freeze.
5. Optional: Phase 4/5 polish (vortex preset, rain variance restoration for the 0.39 blur ratio), ablations (short-schedule plan in TODO).

## 9. Open questions to ask the user

1. The hackathon **deadline** and **team split** (model / engine / dashboard). This decides how deep P2/P3 go.
2. Is a GPU available on the new machine or in the cloud?
3. Who writes the 2-page brief PDF, and when?

## 10. How this user likes to work

* Architecture and docs before code. **Test-driven development** (failing test first).
* Ambitious, standout features. "Dominate and win" is the explicit goal. Prefer ideas judges have not seen from other teams.
* Is happy for Claude to proceed autonomously through phases, with concise progress updates.
* The user works directly on `main`, and asks for pushes at the end of each phase and before switching machines.
* Commit messages: plain conventional messages, with **no `Co-Authored-By` trailers** (user preference).
* The user may stop long jobs to switch machines. Keep work resumable (checkpoints, logs in `runs/keep/`) and keep this file current.

## 11. Small gotchas

* `pytest` defaults exclude the `e2e` and `eval` markers (see `pyproject.toml`). Run them explicitly.
* The `TestClient` warning about httpx deprecation is harmless.
* `fastapi`'s TestClient needs `httpx`. Neither is needed at runtime in the sandbox: runtime libraries are only numpy, scipy, torch, fastapi/starlette/pydantic, uvicorn.
* The `/simulate` hot path deliberately avoids Pydantic and `jsonable_encoder` (too slow on 69k floats). Responses are `json.dumps(..., allow_nan=False)` with 4-decimal rounding.
* `doy_sincos` is for the **last input day**. Forecast step k uses angle `θ0 + 2πk/365` (`strata/core/calendar.py`).
* Fitted statistical-twin retention r[k] for leads 1/4/8 (t2m, tp, u10, v10, msl, tcwv): `[0.84 0.62 0.79 0.73 0.76 0.85]`, `[0.40 0.09 0.26 0.14 0.23 0.33]`, `[0.23 0.01 0.07 0.04 0.07 0.12]`.
* **Safety net (ADR-014):** `TwinRuntime.simulate` runs base and branch when a perturbation is non-zero and returns `base + 4σ·tanh(Δ/4σ)`. It fixed 5/20 unstable official-shock tests (raw responses up to 9.1σ). `limit_response` binds its default limit at definition time: patch the function, not the constant, in experiments.
* **Training on 16 GB:** K=10 backprop swaps without gradient checkpointing (44 s/iter); `grad_ckpt_min_k=8` brings it to 3.3 s/iter. Raw weights beat the EMA during short rollout stages, so the trainer validates both.
* **Ensemble γ:** the spread-skill optimum needs γ≈8, which makes 12σ initial perturbations. γ is capped at 3 (perturbation rms ≈ one day of change) and the ensemble is documented as initial-state uncertainty only (day-4 spread/skill 0.43).
* **Studio checks without a browser tool:** run the twin on port 8000 and `npx vite` in `dashboard/`, then
  `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --window-size=1680,1020 --virtual-time-budget=20000 --screenshot=out.png "http://localhost:5173/?api=http://localhost:8000&mode=adjoint&target=19,73&tday=5&design=2"`.
* **Scenario pack honesty:** all 25 scenarios are inside the training years, so the Hindcast view shows behaviour, not held-out skill (the caption says so).
* `pytest -q` stacks with the config's own `-q` and hides the summary line: use plain `pytest`.
