# HANDOFF: start here (context for a new Claude session)

This file carries everything the previous session knew that is **not** obvious from the code. Read it fully, then `CLAUDE.md` (rules), `ARCHITECTURE.md` (design), and `TODO.md` (plan and status). Last updated at the end of Phase 0.

---

## 1. The project in one paragraph

**Strata** is our team's entry for the Yugaantar DevForge hackathon, **Track 2 "Multiverse of Monsoon"**. It is a physics-aware Climate Digital Twin of India: from 3 days of state (6 channels on a 32×36 grid of 1° cells, daily), it rolls the weather forward day by day (`/simulate`) and branches "alternate universes" when a localised shock is applied. An organiser grader calls our `serve.py` offline (CPU only, 4 cores, 6 GB, 5 s per 10-step call). Then human judges review a live demo, where they apply a shock on the spot, look at the impact extension, and ask about the model. **The team's goal is to win, not just qualify.** Competitors also use Claude, so we need standout features beyond the spec (see §7) and a very impressive dashboard.

GitHub: `https://github.com/AshwinSaklecha/Strata` (branch `main`). Collaborators include `Vikramaditya144`.

## 2. Status

* **Phase 0 (Foundation): DONE and pushed.** Docs, the contract server, the statistical fallback twin, compliance tests. 128 tests pass, 1 is skipped until neural weights exist, and 2 e2e tests pass. The kit's schema validator reports "all checks passed" against our server, at about 0.02 s per call.
* **Next: Phase 1** (data and evaluation harness), then **Phase 2** (the Strata-Core neural model). Detailed plan in §8 and `TODO.md`.
* `/health` currently reports `model_name: "strata-statistical-v1"` (the fallback twin). The neural core does not exist yet.

## 3. Setting up the new machine

```bash
git clone https://github.com/AshwinSaklecha/Strata.git && cd Strata
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # includes ./kit/monsoon_r1_kit-1.0.0-py3-none-any.whl
.venv/bin/python -m pip install --resume-retries 60 --timeout 60 torch   # big download, the network was flaky before
```

* **The dataset is NOT in git, on purpose** (the grader penalises `.nc` files in the repo). Get `india_climate_train.nc` (about 123 MB) from the organiser kit's Releases page or from a teammate. Put it at **`data/india_climate_train.nc`**. Verify with `shasum -a 256` against `kit/SHA256SUMS.txt` (`f37bdbd0…`).
* With data present: `.venv/bin/python scripts/build_artifacts.py` rebuilds `artifacts/` (it is already committed, so this is only needed if you change the fit).
* Tests: `.venv/bin/python -m pytest` (fast) · `-m e2e` (boots `serve.py`, runs the kit validator) · `-m eval` (later: needs data and weights).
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
2. **Strata-Core**: a ~2M-parameter **Bounded U-Net** (ConvNeXt blocks, one downsample, FiLM conditioning on the day-of-year angle).
   * Its per-step receptive field is capped at ≤ ~12 cells, which caps the physical speed at about 900 km/day. **Causality holds by construction**, with no spectral or global attention mixing.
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

## 8. What to do next (concrete)

**Phase 1: evaluation harness** (TDD, training side, may import the kit):
1. `strata/data/dataset.py`: year splits, a window sampler (3 history days + K future days), and an extremeness score for event-aware sampling.
2. `strata/data/events.py`: a data-driven event finder for any year range:
   * onset: the first sustained jump in Kerala-box rain after mid-May;
   * heavy rain: maximum area with rain > 64.5 mm in June–September;
   * heatwave: maximum north-India t2m anomaly in April–June;
   * cyclone: minimum msl anomaly over the Bay or Arabian Sea;
   * western disturbance: maximum north-west-India rain in December–February.
3. `strata/eval/grader.py`: the local grader replica. It calls the twin in-process (**never put the string `/simulate` in eval code**) and scores with `monsoon_r1.scoring`, using the kit's `stats.climatology` as the climatology reference. It reports pooled and per-lead skill, CSI skill, blur, causality for both shocks, null, validity, and bootstrap CI.
4. `scripts/evaluate.py`, plus a baseline report (expect about 16.6/30 pooled RMSE points for the statistical twin).

**Phase 2: Strata-Core** (needs torch):
* `strata/physics/ops.py` (sphere gradient, divergence, vorticity, semi-Lagrangian advection, all tested against analytic fields);
* `strata/model/` (blocks, `receptive_field(config)`, a Jacobian-support test);
* `strata/train/` (losses, trainer with Stage A one-step then Stage B rollout, EMA);
* `scripts/train.py`, `configs/core_v1.yaml`;
* `strata/engine/neural.py` exposing `load_neural_core(core_pt, core_json, artifacts)`. `twin.py` already lazy-imports it.
* Export `artifacts/core.pt` and `core.json`; the scan should then reach 15/15.
* Latency target: < 1 s for 10 steps on CPU with 4 threads.
* Training hardware: Apple M4 Pro, 24 GB (MPS) on the old laptop. **Check what the new laptop has** (CUDA? MPS?) and adapt the device selection.

## 9. Open questions to ask the user

1. The hackathon **deadline** and **team split** (model / engine / dashboard). This decides how deep P2/P3 go.
2. Is a GPU available on the new machine or in the cloud?
3. Who writes the 2-page brief PDF, and when?

## 10. How this user likes to work

* Architecture and docs before code. **Test-driven development** (failing test first).
* Ambitious, standout features. "Dominate and win" is the explicit goal. Prefer ideas judges have not seen from other teams.
* Is happy for Claude to proceed autonomously through phases, with concise progress updates.
* The first push to `main` was explicitly requested. For later commits and pushes, follow the user's instructions; they have so far worked directly on `main`.
* End commit messages with the `Co-Authored-By` line the harness specifies.

## 11. Small gotchas

* `pytest` defaults exclude the `e2e` and `eval` markers (see `pyproject.toml`). Run them explicitly.
* The `TestClient` warning about httpx deprecation is harmless.
* `fastapi`'s TestClient needs `httpx`. Neither is needed at runtime in the sandbox: runtime libraries are only numpy, scipy, torch, fastapi/starlette/pydantic, uvicorn.
* The `/simulate` hot path deliberately avoids Pydantic and `jsonable_encoder` (too slow on 69k floats). Responses are `json.dumps(..., allow_nan=False)` with 4-decimal rounding.
* `doy_sincos` is for the **last input day**. Forecast step k uses angle `θ0 + 2πk/365` (`strata/core/calendar.py`).
* Fitted statistical-twin retention r[k] for leads 1/4/8 (t2m, tp, u10, v10, msl, tcwv): `[0.84 0.62 0.79 0.73 0.76 0.85]`, `[0.40 0.09 0.26 0.14 0.23 0.33]`, `[0.23 0.01 0.07 0.04 0.07 0.12]`.
