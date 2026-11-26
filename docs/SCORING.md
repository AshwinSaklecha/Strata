# Scoring Playbook

This is a line-by-line reading of the organiser kit (`monsoon_r1` 1.0.0: `scoring.py`, `contract.py`, `client.py`, `repo_scan.py`), our measured baselines, and the resulting targets. All numbers come from code we read or ran ourselves. The kit source is unpacked from `kit/monsoon_r1_kit-1.0.0-py3-none-any.whl`.

---

## 1. Stage 1 breakdown (100 pts)

| Part | Pts | Exact rule (from kit code) | Our target |
|---|---|---|---|
| RMSE skill | 30 | `30 · clip(mean_ss / 0.12, 0, 1)`. Per window: `ss_c = 1 − RMSE_c / min(RMSE_persist,c , RMSE_clim,c)`, lat-weighted (cos φ / mean), leads 1, 4, 8, all 6 channels, 5 windows. A failed window counts as 0, not skipped. | mean SS ≥ 0.15 (pooled) |
| Heavy-rain CSI | 15 | `15 · clip(mean_csi_skill / 0.10, 0, 1)`, with `csi_skill = (CSI − ref)/(1 − ref)`, `ref = max(CSI_persist, CSI_clim)`, threshold `tp > 10 mm/day` | CSI skill ≥ 0.12 |
| Anti-blur | 10 | Per channel, day-8 spatial variance ratio r = var(pred)/var(true) averaged over windows. Points ∝ `clip(r/0.4, 0, 1) · (r ≤ 2.5)`, averaged over 6 channels. | r ∈ [0.45, 2.0] for every channel |
| Causality | 15 | 2 shocks × 7.5. Quarter credit each for non-zero, localised, propagates, stable, but localised gates the last two. A failed null shock halves the total. | 15/15 |
| Repo scan | 15 | Anti-cheat 8 (a critical flag wipes all 8, a warning costs 2) plus code health 7 (training 3, server free of UI 2, frontend 1, README 0.5, checkpoint 0.5) | 15/15 |
| Brief | 15 | Human | Two pages, tight, quantitative |

**Hard gate** (to qualify): valid outputs on all 8 calls, beat persistence at day 4, and a non-zero localised response to at least one shock.

---

## 2. Subtleties that change strategy

1. **The reference is chosen with hindsight, per window, per channel.** `min(RMSE_persist, RMSE_clim)` uses the truth, so a single extreme window can make either reference look good. This is a tougher bar than either reference alone.
2. **Skill aggregation over leads is ambiguous.** `rmse_lat` averages squared error over all leading dimensions, then takes a square root. If the grader passes `[3 leads, 6, 32, 36]` at once (the natural reading), RMSE is **pooled over leads 1, 4, 8**, and day-4 and day-8 errors dominate both model and reference. If it scores each lead separately and averages, the bar is much harder. The local replica reports **both**, and we optimise for both.
3. **CSI is probably pooled over the three leads** in the same way. A NaN CSI (no events and no forecasts) drops that window from the mean.
4. **Anti-blur uses full fields, not anomalies.** The climatological spatial pattern (north-south t2m gradient, orography, the tcwv gradient) dominates the variance, so smooth channels pass easily. **Rain is the risk**: even climatology only reaches r ≈ 0.36 in JJAS.
5. **Causality energy** is `Σ_c (Δ_c / std_c)²` per cell, with `std` taken from `stats.json`.
   * *near* = box dilated 3 times with a 4-neighbour cross, so a diamond of radius 3 around the box.
   * *localised*: ≥ 60% of day-1 energy inside *near*.
   * *propagates*: mean energy outside *near* over days 4–8 > 1.5 × day-1 outside energy, and > 2% of the peak total energy, and *no teleport*: at every day k, < 5% of that day's energy lies farther than `3 + 8(k+1)` cells (Euclidean from the nearest box cell).
   * *stable*: max |Δ|/std ≤ 5 everywhere (all days, all channels). Watch rain: 5 × 7.55 ≈ 38 mm/day of difference at one cell fails it.
   * *non-zero*: max |Δ|/std ≥ 1e-3.
   * *null*: max |Δ|/std ≤ 1e-3 between the `null` call and the zero-perturbation call.
6. **Official shocks** (they must match bit for bit in our presets):
   * `warm_ocean`: t2m +3.0 K and tcwv +15% of the current value, over the Bay of Bengal box lat 8–20, lon 82–94. On cell centres that is 12 × 12 = 144 cells.
   * `monsoon_stall`: u10 and v10 −40% of current, over the Arabian Sea box lat 8–20, lon 65–75 (12 × 10 cells).
   * Both are applied to `init_states[-1]` only, so the model sees a jump on the last day.

---

## 3. Measured baselines (holdout 2020–2021, climatology fitted on 2005–2019)

Lat-weighted RMSE over all days (n = 721):

| Channel | Persist d1 / d4 / d8 | Clim | Damped-anomaly d1 / d4 / d8 | Fitted damping r (d1/d4/d8) |
|---|---|---|---|---|
| t2m (K) | 1.03 / 1.92 / 2.25 | 1.76 | 0.98 / 1.59 / 1.69 | 0.82 / 0.36 / 0.21 |
| tp (mm/d) | 6.33 / 9.25 / 9.36 | 6.78 | 5.60 / 6.76 / 6.77 | 0.58 / 0.06 / 0.01 |
| u10 (m/s) | 1.09 / 2.02 / 2.23 | 1.66 | 1.03 / 1.60 / 1.65 | 0.76 / 0.22 / 0.06 |
| v10 (m/s) | 1.11 / 1.95 / 1.99 | 1.46 | 1.03 / 1.45 / 1.45 | 0.71 / 0.11 / 0.03 |
| msl (Pa) | 198 / 342 / 379 | 282 | 186 / 272 / 280 | 0.75 / 0.20 / 0.06 |
| tcwv (kg/m²) | 3.75 / 7.51 / 8.35 | 6.47 | 3.58 / 6.10 / 6.37 | 0.83 / 0.29 / 0.10 |

Heavy-rain CSI (10 mm/day), all days: persistence 0.43 / 0.22 / 0.20, climatology 0.27 at every lead. JJAS: persistence 0.47 / 0.26 / 0.24, climatology 0.33.

Day-8 variance ratio of climatology: all days `[1.02, 0.55, 0.73, 0.74, 0.90, 0.88]`. **JJAS rain: 0.36** (below the 0.40 bar). MAM u10: 0.60.

**Per-window projected points for the damped-anomaly baseline** (200 random 2020–21 windows, kit scoring):

| Aggregation | Mean SS | RMSE pts | CSI skill | CSI pts |
|---|---|---|---|---|
| Pooled over leads | 0.066 | 16.6 / 30 | −0.005 | 0.0 / 15 |
| Averaged per lead | −0.004 | 0.0 / 30 | | |

**Takeaways**

* A good statistical model reaches about half the RMSE points under the lenient reading and nothing under the strict one. **The neural core must roughly double the baseline's skill**, mostly at day 1 against persistence and day 4 against climatology.
* Heavy-rain skill is zero for smooth statistical forecasts. **We need the probability head plus CSI-aware calibration.**
* Rain persistence beats climatology for CSI at day 1, and climatology wins from day 4. A blended, calibrated rain field should beat both.

---

## 4. Repo-scan traps (each one verified in `repo_scan.py`)

| Trap | Consequence | Our guard |
|---|---|---|
| Any `.py` containing `/simulate` (or `'simulate'`) becomes an inference seed, and so does everything it imports | Its date literals, weather-API names, and plotting imports get scanned | R1/R4 import boundary test |
| ≥ 3 date literals (`2019-05-03`, `20190503`) in a closure file | warn (−2); ≥ 5 is critical (−8) | Regex test over the closure |
| `date(20…`, `datetime(20…`, `Timestamp('20…` in the closure | warn or critical | Same |
| `weatherbench2`, `cdsapi`, `imdlib`, `open-meteo`, `gcp-public-data-arco-era5`, … anywhere in closure text (even comments) | critical | Same |
| `streamlit`, `gradio`, `dash(`, `plotly`, `matplotlib.pyplot` in closure files | −2 (server not separate from UI) | Same |
| `.nc`, `.grib`, `.zarr` files in the repo | −2 each | `data/` gitignored, test asserts none |
| `.npy/.npz` with shape `(n > 400, …, 32, 36)` | critical (archive) | Test over `artifacts/` and `dashboard/` |
| No weights file > 1 KB with a known extension, and no HF link | critical | Test that `artifacts/core.pt` exists and is > 1 KB |
| No file with `.backward(` / `optimizer.step` / `.fit(` outside the closure | −3 | `strata/train/trainer.py` |
| No `index.html` / `package.json` / … | −1 | `dashboard/` |

| The kit resolver does **not** follow multi-level relative imports (`from ..core.contract import x`) | Its closure misses most of `strata/core`, so a human reviewer could still find a problem the scanner missed | Our compliance test computes a stricter "true closure" (follows every relative and absolute import, including package `__init__`s) and checks the union |

`tests/test_repo_compliance.py` runs the kit's `scan()` on a submission-like copy (gitignored paths removed). It asserts zero anti-cheat flags now, and `points == 15` once `artifacts/core.pt` exists (Phase 2). Measured at the end of Phase 0: the only flag is "no model checkpoint" (expected). Code health is already 6.5 of 7, with only the checkpoint's 0.5 missing.

---

## 5. Local grader replica (`strata.eval.grader`)

* **Windows**: chosen by data-driven criteria in the test years (2020–21 for dev models), one or more per hidden category:
  * *monsoon onset*: first sustained jump in Kerala-box rain after mid-May;
  * *heavy rain*: maximum area with rain > 64.5 mm/day in JJAS;
  * *heatwave*: maximum north-India t2m anomaly in April–June;
  * *cyclone*: minimum msl anomaly over the Bay or Arabian Sea;
  * *western disturbance*: maximum north-west-India rain in December–February.

  The replica also runs a random 100-window stress suite.
* **Calls**: the `Twin` in-process with the exact payload semantics (3 days in, `doy_sincos` of the last day, 10 steps), plus shocks via the kit's `make_shock` on one onset window and one heavy-rain window.
* **Scoring**: imports `monsoon_r1.scoring` (dev dependency), so it reproduces the kit exactly. The climatology reference is the kit's `stats.climatology` over the training archive, as the organisers build it.
* **Report**: projected points per part under both skill aggregations, bootstrap 90% CI, per-channel and per-lead tables, causality numbers (near fraction, far fraction, max z), and latency. Saved as `runs/<name>/grader_report.json` and printed as a table.

---

### 5.1 Replica results for the statistical twin (Phase 1)

`python scripts/evaluate.py --artifacts runs/dev_artifacts --name baseline` (artifacts fitted on 2005–2018, test 2020–21, climatology reference 2005–2019). The full report is in `runs/keep/baseline/grader_report.json`.

Event windows found by the data-driven finder (no date tables):

| Category | 2020 | 2021 |
|---|---|---|
| Western disturbance | peak 13 Jan | 5 Jan |
| Monsoon onset | 29 May (IMD: 1 Jun) | 3 Jun (IMD: 3 Jun) |
| Cyclone | 19 May (Amphan, landfall 20 May) | 25 May (Yaas, landfall 26 May) |
| Heatwave | 25 May (Churu 50 °C, 26 May) | 30 Jun (late-June north-India heat) |
| Heavy rain | 4 Aug (Mumbai extreme rain) | 10 Sep |

| Suite | SS pooled (pts) | SS per-lead (pts) | CSI skill (pts) | Blur | Causality | Auto total, pooled / per-lead |
|---|---|---|---|---|---|---|
| Events (10, all shocks) | 0.059 (14.8) | −0.036 (0) | 0.016 (2.5) | 9.8 | 11.25 | **38.2 / 23.5** of 70 |
| Stress (100 random) | 0.065 (16.2) | −0.006 (0) | 0.002 (0.3) | 10.0 | n/a | 26.5 / 10.3 (no shocks) |

* **Causality.** The diffusion-only spread is non-zero, localised (near fraction 1.00) and stable (max z ≤ 1.35), but it never "propagates": outside energy at days 4–8 does not grow enough. The neural core needs genuine advective transport.
* **Rain blur in event windows.** The day-8 variance ratio for rain is 0.34, below 0.40.
* **Onset detector.** Tuned against IMD Kerala onset dates 2005–2021: mean absolute error 3.1 days, no misses. The validation dates live only in a scratch script, never in the repo.

## 6. Score-risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Strict per-lead aggregation makes 30/30 unreachable | Medium | −10 to −20 | Maximise day-1 skill (the strict reading rewards beating persistence at day 1); per-lead calibration |
| Rain stability over 5σ under `monsoon_stall` near the Western Ghats | Medium | −1.9 | Measure on many windows; smooth rain head; calibration only nudges values near the threshold |
| Weak or short-lived shock response fails "propagates" (2% of peak) | Medium | −1.9 per shock | Advection features; check response e-folding in the replica; WSNA or larger R if needed |
| Rain blur ratio under 0.40 at day 8 | High in JJAS | about −0.2 | CSI calibration adds variance; conditional variance restoration |
| LFS pointer or missing weights in the sandbox | Low | Catastrophic | Plain-git weights plus fallback twin |
| Sandbox CPU much slower than an M4 | Medium | Timeout means 0 per window | Budget < 0.8 s on M4 with 4 threads gives more than 6× headroom; latency test |
