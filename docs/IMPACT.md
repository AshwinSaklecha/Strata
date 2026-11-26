# Impact Lens

The PS asks for "a scientific or social-impact extension of your choice", driven live by our own simulation. We build one deep module with four lenses. Every lens is computed from any universe's rollout, so the Studio can show **impact deltas between universes**. That makes the twin a decision tool rather than a weather map.

All lenses live in `strata/impact/` (inference side, pure numpy, unit-tested with hand-computed cases). The inputs they need beyond the rollout are geography, never weather: population grid, state masks, wind-cluster locations, kharif area weights, and basin masks. These are bundled in `artifacts/geo/` and built once by `scripts/build_geo.py` from public-domain sources.

---

## 1. Heat-health lens

* **Signal**: daily-mean t2m and its anomaly against the harmonic climatology.
* **Humidity proxy**: near-surface specific humidity is estimated from tcwv with an empirical scale-height relation fitted on the training data. That gives a heat index or wet-bulb proxy (Stull 2011 approximation). The UI labels it as a proxy.
* **Heat-stress day** (adapting IMD's departure criterion to daily means): t2m anomaly ≥ +4.5 K **and** daily-mean t2m ≥ 32 °C, or a wet-bulb proxy ≥ 28 °C.
* **Outputs**: heat-stress maps per day, population-weighted **people-days exposed**, and the most-affected states.
* **Data**: a population grid at 1°, aggregated from a public dataset during the build.

## 2. Kharif water-stress lens (agriculture)

* **Signal**: cumulative rain over the rollout against climatological rain for the same days (harmonic climatology), plus evaporative demand estimated from t2m (temperature-based reference ET, Hargreaves-style, with a daily-mean adaptation).
* **Index**: `WSI = clip((ET_demand − P) / ET_demand, 0, 1)` accumulated over the window, crop-area-weighted (rice, soybean, cotton, pulses kharif area by state).
* **Outputs**: state-level water-stress change between universes ("a monsoon stall raises Marathwada water stress by 18%") and a district-scale map at 1°.
* **Story**: monsoon stall leads to a rain deficit over the Western Ghats and Deccan, which leads to sowing-window stress.

## 3. Wind-energy lens (grid)

* **Signal**: 10 m wind speed extrapolated to 100 m hub height with a power law (α = 1/7, adjustable), then a generic IEC Class II power curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s).
* **Clusters**: installed-capacity-weighted wind clusters (Gujarat, Tamil Nadu, Karnataka, Maharashtra, Rajasthan, Andhra Pradesh, Madhya Pradesh), with locations and capacities from public figures, mapped to grid cells.
* **Outputs**: capacity factor per cluster per day, MW and GWh per day, and the delta between universes. The monsoon season is India's peak wind season, so a weaker monsoon wind is a direct grid-planning risk.
* **Caveat**: daily-mean winds underestimate generation, because the power curve is convex. We apply a calibrated Rayleigh-distribution correction for sub-daily variability.

## 4. Flood and extreme-rain lens

* **Signal**: daily and 3-day accumulated tp in IMD categories (heavy ≥ 64.5, very heavy ≥ 115.6, extremely heavy ≥ 204.5 mm/day).
* **Risk index**: 3-day accumulation exceedance × orographic slope factor (from the orography gradient) × basin aggregation (Ganga, Brahmaputra, Godavari, Krishna, Mahanadi, Narmada, Cauvery, west-coast rivers), using coarse 1° basin masks.
* **With the ensemble**: `P(3-day > 150 mm)` maps from Strata-Ens, a probabilistic flood watch.

---

## 5. Bulletins (stretch)

Deterministic, template-based bulletins (no LLM) in **English and Hindi**, in IMD terminology: "Day 3: heavy to very heavy rain likely over coastal Karnataka. Monsoon winds weaken over the Arabian Sea." They are generated per universe, so the Studio can show "Bulletin in the warm-ocean universe".

## 6. Honesty box (for the brief and Q&A)

* Daily means, 1° resolution, and proxies (humidity, ET) mean the indices are **relative risk indicators for comparing universes**, not operational warnings.
* Impact deltas are most meaningful as Branch − Prime differences, where shared model biases cancel.
