# Multiverse Studio: Dashboard Design

The Studio is where Stage 2 and the finals are won. Judges will apply a new shock on the spot. The Studio should make that a five-second, delightful act, and it should immediately prove that the twin is skilful, causal, physical, and useful.

---

## 1. Experience goals

1. **Instant agency.** Paint a shock, release, and the branch universe appears in under 300 ms. No forms, no waiting.
2. **Visible physics.** Wind particles flow, rain bands move, and a shock's ripple expands inside visible light-cone rings.
3. **Proof on screen.** The grader's own causality criteria, skill against baselines, and blur and drift meters are live, not claimed.
4. **Consequences for people.** Every universe is translated into heat exposure, crop stress, lost wind generation, and flood risk.
5. **Presenter-grade.** Large type, a story mode for the 5-minute demo, and keyboard shortcuts. It works fully offline.

---

## 2. Layout ("Mission Control")

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STRATA ▸ Scenario: [Cyclone · Bay of Bengal ▾]  doy 140   Twin ● ready 38 ms   ⌘K     │
│ Mode: [Multiverse] Adjoint  Ensemble  Impact  Hindcast        Var: t2m tp wind msl tcwv│
├──────────────────────────┬──────────────────────────┬────────────────────────────────┤
│   TIMELINE PRIME         │   BRANCH  "judge-1"      │   Δ  BRANCH − PRIME             │
│   (map + wind particles) │   (map + shock outline)  │   (diverging, symmetric scale)  │
│                          │                          │   light-cone rings day k        │
├──────────────────────────┴──────────────────────────┴────────────────────────────────┤
│ ◀ ▶ ▶▶  Day 1 ━━━━━━●━━━━━━━━━━━ Day 10     [brush: gaussian r=3° +3 K t2m]  presets ▾  │
├───────────────────────────────────────────┬──────────────────────────────────────────┤
│ CAUSALITY CERTIFICATE                     │ IMPACT LENS (Branch vs Prime)             │
│ ✓ non-zero  ✓ local 83%  ✓ spreads        │ 🌡 +2.1 M people-days heat stress          │
│ ✓ no teleport 0.4%  ✓ stable 1.9σ  7.5/7.5│ 🌾 Marathwada water stress ↑ 18%           │
│ front: 410 km/day ▁▂▃▅▆▇                  │ 💨 Gujarat wind −11% (−0.9 GWh/day)        │
└───────────────────────────────────────────┴──────────────────────────────────────────┘
```

* **Linked crosshair**: hovering any panel shows the value at that cell in all three panels, plus a mini time series (Prime, Branch, ensemble band).
* **Swipe mode**: an alternative to the three panels, with one map and a before/after slider between Prime and Branch.

---

## 3. Modes

| Mode | What the judge does | What they see |
|---|---|---|
| **Multiverse** (default) | Paint or pick a shock | Three panels, diff, certificate, impact deltas |
| **Ensemble** | Click a cell or draw a region | Fan chart (p05–p95), exceedance-probability maps, spaghetti |
| **Adjoint Lab** | Click a target region and choose an outcome and day | Sensitivity heatmap, a backward influence cone animated along the monsoon flow, and a "Design shock" button that runs the inverse optimiser live (SSE trace) and drops the result into Branch |
| **Impact** | Pick a lens | Lens maps per universe and regional tables (states, wind clusters, basins) |
| **Hindcast** | Pick a historical scenario | Forecast against truth, persistence, and climatology per lead; RMSE and CSI bars; blur-o-meter (power spectra); drift meter |
| **Story** | Press `S` | A scripted 5-beat walkthrough (see DEMO.md) that drives the other modes |

**Shock tools**: a brush (Gaussian or box) with channel, amount (add or scale), and radius; a lasso mask; a vortex stamp (cyclone seed); official presets (`warm_ocean`, `monsoon_stall`); extra presets (Bay of Bengal marine heatwave, north-India heat dome, Arabian Sea moisture surge, dry intrusion); and an optional "balanced" toggle (B-matrix completion). An **OOD meter** shows the shock size in σ against the training range.

---

## 4. Rendering

* **Map**: d3-geo projection (Mercator clipped to the domain) on Canvas2D for outlines and labels. India boundaries come from bundled Natural Earth `admin_0` and `admin_1` **India point-of-view** GeoJSON (public domain), simplified to under 300 KB.
* **Fields**: a WebGL2 texture (32×36 float), bicubic-interpolated in a fragment shader with a colormap LUT texture. It renders at 60 fps, with an optional contour overlay (d3-contour) for msl isobars.
* **Wind particles**: a GPU particle advection layer (about 8k particles) driven by u10 and v10, in the style of earth.nullschool. Visually it is the "living atmosphere".
* **Colormaps** (perceptually uniform, colour-blind safe): t2m on a sequential thermal map (or diverging around climatology for anomalies), tp on white → teal → indigo, log-scaled with IMD category ticks, diffs on a diverging map centred at 0 with a symmetric robust scale (p99 of |Δ|), msl on a sequential map with isobars.
* **Time**: day scrubber, play and loop, with interpolation between days for smooth animation (clearly labelled as interpolation).

---

## 5. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Build | Vite + React 18 + TypeScript | Fast dev loop, typed API client |
| State | Zustand | Tiny, no boilerplate |
| Styling | Tailwind CSS + CSS variables (dark "mission control" theme) | Speed and consistency |
| Map / geo | d3-geo, d3-contour, d3-scale | Offline, no tiles |
| Fields / particles | Raw WebGL2 (small custom layer) | 32×36 grid, full control, 60 fps |
| Charts | uPlot (time series, fan) or lightweight SVG | Fast, small |
| Motion | Framer Motion | Panel transitions, certificate ticks |
| API | Typed client generated from `docs/API.md` types; binary decode (`Float32Array` / float16) | Low latency |
| Tests | Vitest (units: decoders, colour scales, shock-spec builder), Playwright smoke (loads, paints, gets a branch) | |

**Scenario pack**: `dashboard/public/scenarios/` holds a small, curated set (≤ 40) of historical initial conditions from the **training period 2005–2021**, each with 3 input days and up to 10 truth days, for the Hindcast overlay. It is generated by `scripts/export_scenarios.py` from the local dataset. It is demo-only data that `serve.py` never reads, and it is stored in a format that does not trip the archive scanner (`float16` binary plus JSON index). The README states this explicitly.

---

## 6. Performance contract

| Interaction | Budget |
|---|---|
| Brush release to branch rendered | < 300 ms (one `/v1/multiverse` call with 2 universes, b64f16) |
| Time scrub | 60 fps (all days already on the client) |
| Ensemble 32 members | < 1.5 s, with a progress shimmer |
| Adjoint sensitivity | < 600 ms |
| Inverse design | Streamed; first frame < 500 ms |

---

## 7. Visual identity

Dark, quiet chrome; the data is the colour. Monsoon-inspired accents (deep indigo, teal rain, saffron heat), a technical mono font for numbers, and a humanist sans for labels. There are no generic dashboard-template looks: we use the frontend-design skill during the build for a distinctive direction.
