# Strata API

One FastAPI app (`strata.api.app:create_app`), started by `python serve.py --port 8000` on `0.0.0.0`. The contract endpoints are frozen by the organisers. The `/v1/*` endpoints power Multiverse Studio and run on the same `Twin` instance.

Units are **always physical** on the wire: t2m K, tp mm/day, u10/v10 m/s, msl Pa, tcwv kg/m². Channel order is `[t2m, tp, u10, v10, msl, tcwv]`. The grid is 32 lat (6.5…37.5, south to north) × 36 lon (65.5…100.5, west to east).

---

## 1. Contract endpoints (grader)

### `POST /health`

`200 {"status": "ready", "model_name": "strata-core-v1"}` once weights are loaded and the warm-up rollout has run. If the neural core failed to load, the response reports `"model_name": "strata-statistical-fallback"` (still ready, still valid).

### `POST /simulate`

Request:
```json
{"init_states": [3][6][32][36], "doy_sincos": [sin, cos], "steps": 10, "perturbation": null | [6][32][36]}
```
Response:
```json
{"rollout": [steps][6][32][36], "inference_ms": 142.5}
```

* `init_states` are 3 consecutive days, oldest first. `doy_sincos` refers to the **last** input day. `rollout[k]` is day k+1.
* `perturbation` is a physical delta added to `init_states[-1]` before simulating. `null` and all-zeros produce identical output (tested).
* **Branch safety net (ADR-014):** with a non-zero perturbation the twin also runs the unperturbed base and returns `base + 4σ·tanh((branch − base)/4σ)` per cell and channel, so no shock response can exceed 4σ (near-identity below 1σ).
* Arrays may also arrive as `{"b64": ..., "shape": [...]}` (little-endian float32). We accept them, but always answer with lists.
* `steps` ∈ [1, 60]. Anything else returns `422`.

Errors: malformed JSON, wrong shapes, or a missing key returns `422 {"error": "..."}`. The server never crashes on bad input, and never emits NaN or Inf (`allow_nan=False`, plus the safety net).

Hot-path implementation notes:
* Parse with `await request.json()` and `np.asarray(..., dtype=float32)`. No Pydantic model for the 69k-float arrays.
* Respond with `Response(json.dumps(payload, allow_nan=False), media_type="application/json")`, bypassing `jsonable_encoder`.
* Values are rounded to 4 decimals, which keeps the payload at about 1 MB.

---

## 2. Engine API (`/v1/*`, Studio)

All `/v1` endpoints accept JSON and support `"format": "list" | "b64" | "b64f16"` for large arrays. The default is `b64` (float32). `b64f16` halves the payload for rendering.

### `GET /v1/meta`
Grid (`lat`, `lon`), channel metadata (name, unit, std, colormap hint), static fields, model card (name, params, receptive field, training span), available shock presets, and the impact lens catalogue.

### `POST /v1/climatology`
`{"doy_sincos": [s, c], "steps": 10}` returns the climatology for the last input day and each forecast day (used for anomaly views).

### `POST /v1/simulate`
The same semantics as `/simulate`, plus options:
```json
{"init_states": ..., "doy_sincos": ..., "steps": 10,
 "shock": <ShockSpec> | null, "perturbation": <array> | null,
 "return": ["rollout", "p_heavy", "diagnostics", "impact"], "format": "b64f16"}
```

### `POST /v1/multiverse`
A base plus N branches in **one batched rollout**:
```json
{"init_states": ..., "doy_sincos": ..., "steps": 10,
 "branches": [{"id": "judge-1", "shock": <ShockSpec>}, {"id": "stall", "shock": {"preset": "monsoon_stall"}}],
 "return": ["rollout", "diff", "causality", "impact"], "format": "b64f16"}
```
Response: `base` rollout, and per branch the rollout, `diff`, `causality` (the certificate, §4) and `impact` deltas.

### `POST /v1/ensemble` (implemented)
Implemented request: `{"init_states", "doy_sincos", "steps", "members": 1..64, "seed", "shock" | "perturbation", "format"}`.
Response: `mean`, `std`, `p10`, `p50`, `p90` (`[steps, 6, 32, 36]`), `p_heavy_rain` (`[steps, 32, 36]`, P(tp > 10)), `members`, `gamma`.
Members start from `x0 + γ·σ·Σ z_k √λ_k e_k` (B-matrix EOFs of 1-day errors, `artifacts/bmatrix.npz`), γ = 3 (initial-state uncertainty only).
409 if no B-matrix is shipped. The original design sketch follows.
```json
{"init_states": ..., "doy_sincos": ..., "steps": 10, "members": 32, "seed": 7, "shock": null,
 "stats": ["mean", "std", "quantiles", "exceedance"], "thresholds": {"tp": [10, 64.5, 115.6]}, "spaghetti": 8}
```
Returns summary fields only (not all members) to keep the payload small, plus a `spread_skill` note from calibration.

### `POST /v1/sensitivity`
```json
{"init_states": ..., "doy_sincos": ..., "target": {"channel": "tp", "day": 5, "region": {"type": "circle", "lat": 19.0, "lon": 72.8, "radius_deg": 1.5}, "reduce": "mean"},
 "wrt": "init", "cone": true}
```
Returns `S[c] = σ_c · ∂J/∂x₀[c]` (`[6,32,36]`), J itself, and, if `cone`, the sensitivities with respect to each intermediate day (backward influence cone).

### `POST /v1/inverse`
```json
{"init_states": ..., "doy_sincos": ..., "target": <TargetSpec>, "goal": {"type": "relative", "value": 2.0},
 "control": {"region": <RegionSpec>, "channels": ["t2m", "tcwv"], "smooth_deg": 2.0, "max_sigma": 3.0},
 "iterations": 30}
```
Returns the designed perturbation `[6,32,36]`, the achieved J, the norm in σ, and the iteration trace. A streaming variant, `POST /v1/inverse/stream` (Server-Sent Events), emits progress for the live optimiser animation.

### `POST /v1/diagnostics`
`{"base": <rollout>, "branch": <rollout>, "shock_region": <RegionSpec or mask>}` returns the causality certificate, variance ratios (if `truth` is supplied), and power spectra per lead.

### `POST /v1/impact`
`{"rollout": ..., "doy_sincos": ..., "lenses": ["heat", "kharif", "wind", "flood"]}` returns per-lens maps and regional aggregates (states, wind clusters, basins).

---

## 3. Shock Spec language

A shock is a list of components, summed into one `[6,32,36]` delta added to the last input day.

```json
{"preset": "warm_ocean"}                                        // official: warm_ocean | monsoon_stall | null
{"components": [
  {"shape": "box",      "box": [8, 20, 82, 94],                 // lat_min, lat_max, lon_min, lon_max (deg)
   "channel": "t2m",    "op": "add",   "amount": 3.0},
  {"shape": "gaussian", "lat": 15.0, "lon": 88.0, "radius_deg": 3.0,
   "channel": "tcwv",   "op": "scale", "amount": 0.15},         // +15 % of the current field
  {"shape": "mask",     "mask": [32][36] in [0,1],              // painted in the Studio
   "channel": "u10",    "op": "scale", "amount": -0.4},
  {"shape": "vortex",   "lat": 14.0, "lon": 88.0, "radius_deg": 2.0,
   "amount": 15.0}                                              // max tangential wind (m/s, <= 60); radius in [0.5, 6]; adds the
                                                                // gradient-wind balanced msl low and +10% tcwv in the core; zero beyond 4 radii
 ],
 "balanced": false}                                             // true: add B-matrix-consistent increments in the other channels
```

* `op: "add"` means a physical delta in channel units. `op: "scale"` means `amount × current field` (−0.4 is a 40% reduction).
* Box membership uses cell centres, exactly like the grader's `box_mask`.
* After applying the shock, the state is clamped to physical bounds (tp ≥ 0, tcwv ≥ 0).

---

## 4. Causality Certificate (response object)

```json
{"nonzero": true, "localized": true, "propagates": true, "stable": true, "no_teleport": true,
 "near_frac_day1": 0.83, "far_frac_max": 0.004, "max_abs_z": 1.9,
 "outside_energy": [..per day..], "total_energy": [..per day..],
 "front_radius_cells": [..per day..], "speed_km_per_day": 410.0,
 "points": 7.5}
```

It mirrors `monsoon_r1.scoring.causality_checks` (parity-tested), plus extra physics readouts: the response-front radius per day and the implied propagation speed.

---

## 5. Implemented engine responses (summary)

| Endpoint | Status codes | Notes |
|---|---|---|
| `/v1/multiverse` | 200, 422 | ≤ 8 branches; each branch has `rollout`, `diff`, `causality`, `impact`, `impact_delta`, `p_heavy`, `perturbation_max_sigma`, `raw_response_max_sigma` (before the safety net) |
| `/v1/impact` | 200, 422 | From a `rollout` or from `init_states` (+ shock); lenses ⊆ heat, kharif, wind, flood |
| `/v1/sensitivity` | 200, 409, 422 | 409 when the statistical fallback is live (no adjoint) |
| `/v1/inverse` | 200, 409, 422 | Goal `relative`, `absolute` or `delta`; control region + channels, `max_sigma` ≤ 5 |
| `/v1/ensemble` | 200, 409, 422 | 409 without `artifacts/bmatrix.npz` |

Studio deep links: `?scenario=<id>&mode=multiverse|adjoint|hindcast&view=t2m|tp|wind|msl|tcwv&day=1..10&shock=<preset>&probe=lat,lon&target=lat,lon&tday=1..10&design=<factor>&api=http://host:port`.
