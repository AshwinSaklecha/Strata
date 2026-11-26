# Testing Strategy (TDD)

**Rule: no production code without a failing test first.** Write the test, watch it fail for the right reason, write the minimum code to pass, then refactor. Commit with tests green.

---

## 1. Pyramid and markers

| Layer | Marker | Speed | Examples |
|---|---|---|---|
| Unit | (none) | < 1 s each | grid and box masks, calendar maths, normalisation round-trip, harmonic fit, shock parity, physics operators against analytic fields, safety net |
| Contract | (none) | fast | request parsing (lists, b64, bad shapes give 422), `/health`, `/simulate` shapes and units, null equals zeros, steps 1/10/14/60 |
| Model | `model` | seconds | output constraints, receptive-field bound (Jacobian support), determinism, 60-step stability with a random-init model, gradient flow for the adjoint |
| Compliance | (none) | seconds | kit `repo_scan` gives 15/15 with zero flags; import-boundary rules R1–R6; allowed third-party libraries in the closure |
| End to end | `e2e` | ~30 s | boot `serve.py` in a subprocess, run the kit's `schema_validator`, measure latency |
| Evaluation | `eval` | minutes | local grader replica on real windows: hard gate, projected score, causality on real shocks (needs `data/` and trained weights) |

Default `pytest` runs unit, contract, model, and compliance tests (fast, no dataset needed). Use `pytest -m e2e` and `pytest -m eval` explicitly. Tests that need `data/india_climate_train.nc` or trained weights **skip** cleanly when they are absent.

---

## 2. Fixtures (`tests/conftest.py`)

* `stats`: the organiser `stats.json`.
* `synthetic_state(seed)`: a plausible `[3, 6, 32, 36]` physical state, like the kit validator's.
* `tiny_artifacts(tmp_path)`: a complete artifact directory (stats, harmonic climatology, damping, static) built from synthetic data, so engine and API tests never depend on the dataset.
* `client`: a FastAPI `TestClient` on `create_app` with `tiny_artifacts`.
* `real_data` (session, skips if missing): the opened dataset.

---

## 3. Oracle tests (kit parity)

The kit is a dev-only dependency (`pip install kit/monsoon_r1_kit-1.0.0-py3-none-any.whl`). The tests are:

* `strata.core.grid` constants and `box_mask` and `lat_weights` equal `monsoon_r1.contract`'s.
* `strata.engine.shocks.official_shock(name, state)` equals `monsoon_r1.scoring.make_shock(name, state, std)` bit for bit.
* `strata.engine.diagnostics.causality_checks` and `validity` equal the kit's on random and structured responses.
* `monsoon_r1.repo_scan.scan(repo_root)` reports 15.0 points and no flags.

---

## 4. Quality gates

| Gate | When | Criteria |
|---|---|---|
| G0 Foundation | After phase 0 | All unit, contract, and compliance tests green; the baseline server passes the kit validator; scan 15/15 |
| G1 Qualify | Before any submission | Local replica: beats persistence at day 4 on all windows, validity on all, non-zero localised response to both shocks, null identical |
| G2 Competitive | Before freezing the model | Projected RMSE pts ≥ 27 (pooled), CSI pts ≥ 12, blur 10/10, causality 15/15, latency < 1 s on M4 |
| G3 Demo | Before desk review | Studio smoke e2e green; every `/v1` endpoint within its latency budget; story mode runs end to end offline |
| G4 Freeze | Deadline − 2 h | Clean clone into a fresh venv with only the sandbox libraries, `docker run --network none`, kit validator, scan, README steps verified |

---

## 5. Commands

```bash
.venv/bin/python -m pytest              # fast suite
.venv/bin/python -m pytest -m e2e       # boots the server and runs the kit validator
.venv/bin/python -m pytest -m eval      # needs data/ and trained weights
```
