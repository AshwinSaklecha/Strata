# Strata-Core: Model Design

This doc specifies the neural dynamical core, its training recipe, its post-processing, and the ensemble and adjoint extensions. For system context, see [ARCHITECTURE.md](../ARCHITECTURE.md). For the scoring targets, see [SCORING.md](SCORING.md).

---

## 1. Problem framing

We learn a one-day transition operator

```
x_{t+1} = F_θ(x_{t-2}, x_{t-1}, x_t ; θ_{t+1}, static)
```

and apply it autoregressively for 1–60 steps. Here x is the 6-channel state `[t2m, tp, u10, v10, msl, tcwv]` on the 32×36 grid, `θ` is the day-of-year angle, and `static` is the land-sea mask plus orography. Autoregression is a deliberate choice over direct multi-lead prediction:

* It **is** the Digital Twin: the model simulates day by day and branches from any day.
* It bounds causality per step: with a receptive field R per step, a signal at day k has travelled at most k·R cells. Direct lead-k models would need lead-dependent receptive fields.
* One network serves every lead, which uses data more efficiently on 17 years.

---

## 2. Inputs (per step, about 73 channels at 32×36)

| Group | Content | Channels |
|---|---|---|
| State history | `x_{t-2}, x_{t-1}, x_t`, z-scored with `stats.json` | 18 |
| Rain transform | `log1p(tp)` for the 3 days, scaled | 3 |
| Anomaly | `(x_t − clim(θ_t)) / σ` | 6 |
| Climatology | `clim(θ_{t+1})` z-scored, and `clim(θ_{t+1}) − clim(θ_t)` scaled | 12 |
| Physics features | semi-Lagrangian-advected `t2m`, `tcwv`, `tp` (3); moisture-flux convergence in mm/day; relative vorticity; divergence; `∂msl/∂x`, `∂msl/∂y`; wind speed | 9 |
| Static | land-sea mask, orography (scaled), sin lat, cos lat, lon (scaled), orography gradient x/y | 7 |
| Calendar | `sin θ_{t+1}`, `cos θ_{t+1}` broadcast (also used for FiLM) | 2 |
| Learned | per-cell embedding `E ∈ R^{16×32×36}` (location-specific biases, boundary inflow statistics) | 16 |

### Physics feature definitions (`strata.physics`)

All operators work on the sphere: `dx = R⊕ cos φ Δλ`, `dy = R⊕ Δφ`, with `Δ = 1°`. They use central differences in the interior and one-sided differences at the edges. Every operator is differentiable, so it works inside the adjoint.

* **Semi-Lagrangian advection**: the departure point is `(φ − α v Δt / R⊕, λ − α u Δt / (R⊕ cos φ))`, sampled with bilinear `grid_sample` and border padding. `α` is a **learned steering-wind scale** per advected channel, initialised at 1.0. Surface wind underestimates the steering flow, and the network learns by how much. The displacement is **capped at 4 cells per day**, which is part of the receptive-field budget.
* **Moisture-flux convergence**: `MFC = −∇·(tcwv · v₁₀) × 86400` in mm/day. It is directly comparable to rainfall, a physically meaningful rain predictor.
* **Vorticity and divergence**: `ζ = ∂v/∂x − ∂u/∂y`, `δ = ∂u/∂x + ∂v/∂y`, which flag cyclones and monsoon-trough convergence.
* **Pressure gradient**: `∇msl`, the geostrophic and frictional wind driver.

---

## 3. Backbone: Bounded U-Net with ConvNeXt blocks

```
stem: Conv3×3(73→C0) → GELU
A (32×36):  ConvNeXtBlock(C0, dw k=5) ×2          + FiLM(θ)
down:       Conv2×2 stride 2 (C0→C1)
B (16×18):  ConvNeXtBlock(C1, dw k=3) ×2..4        + FiLM(θ)
up:         nearest ×2 → Conv3×3 (C1→C0), concat skip → Conv1×1 (2C0→C0)
C (32×36):  ConvNeXtBlock(C0, dw k=5) ×2          + FiLM(θ)
heads:      Conv1×1 → {Δ smooth (5), tp (1), heavy-rain logit (1)}
ConvNeXtBlock: dwconv → LayerNorm(channels) → Linear(4C) → GELU → Linear(C) → layer-scale → +residual
padding: replicate (no artificial zero boundary); default C0=96, C1=192, A=B=C=2 blocks, k=3 → 1.25M params; measured 58 ms for 10 steps on 4 CPU threads
```

* **Receptive field budget.** The theoretical radius R is computed by `strata.model.core.receptive_field(config)`: network 11 + advection ≤ 4 + interpolation 1 = **16 cells** for the default config. Normalisation is per-pixel LayerNorm only, because Group, Instance or BatchNorm would mix information across the whole domain. An empirical Jacobian test checks that perturbing one cell changes nothing beyond R cells after one step. Most energy stays far inside R (effective RF ≪ theoretical), which is what the near-field (≥ 60% within 3 cells at day 1) and teleport (< 5% beyond 3 + 8(k+1) cells) checks need.
* **Why not U-Net depth > 1, FNO/AFNO/SFNO, or global attention?** They mix information globally inside one step, so a Bay of Bengal shock could move Delhi on day 1. That is unphysical and is penalised by the grader (ADR-002).
* **Optional v2 block: Wind-Steered Neighbourhood Attention (WSNA).** Local attention within radius r, with a relative-position bias centred on the upstream departure point `−α·v·Δt`. It is an experiment, adopted only if it wins on the local grader.

### Output heads and constraints

* **Smooth channels** `(t2m, u10, v10, msl, tcwv)`: `x_{t+1} = x_t + σ_Δ ⊙ Δ̂`, where `σ_Δ` is the per-channel std of daily differences.
* **Rain**: `tp_{t+1} = s_tp · softplus(ĥ)`, absolute rather than residual, because rain decorrelates in about a day and residuals would inject yesterday's noise.
* **Heavy-rain head**: `p̂ = σ(ĝ) ≈ P(tp_{t+1} > 10 mm/day)`.
* **Constraints inside the step**: tcwv via softplus floor; soft clamps (`tanh` squash) toward physical bounds for t2m, msl, and winds. These keep gradients alive for the adjoint, unlike hard clips.
* **Hard constraints after the rollout** are in the engine safety net, not the model.

---

## 4. Losses

```
L = Σ_k λ_k Σ_c w_{c,k} · LatMSE_c(x̂_k, x_k)        # metric-aligned skill term
  + β Σ_k BCE_w(p̂_k, 1[tp_k > 10])                   # heavy-rain probability head
  + γ Σ_k AMSE_amp(x̂_k, x_k)          (optional)      # amplitude term against blur
```

* **LatMSE**: cos-latitude-weighted MSE in physical units divided by σ_c², the same weighting the grader uses.
* **Metric-aligned weights** `w_{c,k} = 1 / min(MSE_persist(c,k), MSE_clim(c,k))`, computed on train. The grader's score is a mean over channels of `1 − RMSE/RMSE_ref`, so the gradient of mean skill is ∝ Σ_c (1/RMSE_ref,c) ∂RMSE_c. Dividing each channel-lead MSE by its reference error spends model capacity where the score is earned. Rain stops dominating merely because it has the largest variance (ADR-008).
* **Lead weights** `λ_k`: uniform over 1..K, with ×2 at the graded leads k ∈ {1, 4, 8}.
* **BCE_w**: class-balanced, with positive weight ≈ climatological odds.
* **AMSE amplitude term** (only if day-8 blur ratio < 0.45 for any channel): penalises the mismatch between predicted and true spatial spectral amplitude, separately from phase error. It is off by default, because sharpness costs RMSE under the double penalty.

---

## 5. Training recipe (`strata.train`)

| Stage | What | Details |
|---|---|---|
| A: one-step | Teacher-forced 1-day transitions | AdamW (lr 1e-3, wd 0.05), cosine schedule, 30–60 epochs, batch 32, grad clip 1.0, EMA 0.999 |
| B: rollout fine-tune | Backprop through time over K steps | Curriculum K = 2 → 4 → 6 → 10, lr 2e-4 → 2e-5, same loss over all steps |
| C: final refit | Same recipe on 2005–2021 | Fixed epoch counts from the dev run, no early stopping |

* **Regularisation for 17 years of data**: weight decay, EMA, input noise (σ ≈ 0.02 in z-units on the history channels during Stage B, which also improves rollout robustness), and a small stochastic depth.
* **Event-aware sampling**: hidden windows are extremes (onset, heavy rain, heatwave, cyclone, western disturbance). Windows in the top decile of an extremeness score (domain rain area > 64.5 mm, |t2m anomaly| over north India, minimum msl anomaly over the seas) are oversampled ×2.
* **Hardware**: Apple M4 Pro (MPS). The grid is tiny, so Stage A takes minutes and Stage B under 2 h. Seeds are fixed, and runs are logged to `runs/<name>/` (metrics JSON, config, git hash).
* **Exports**: `artifacts/core.pt` (EMA `state_dict`, fp32), `artifacts/core.json` (architecture config, normalisation, σ_Δ, steering init, version), and a model card.

---

## 6. Calibration layer (post-training, fitted on val 2019)

These are deterministic, per-lead-bucket transforms applied in the engine. Parameters live in `artifacts/calibration.json`.

1. **CSI-aware rain thresholding.** The MSE-optimal mean under-forecasts heavy rain (its conditional mean is often 6–9 mm where P(>10) is about 0.4). For lead bucket b:
   * if `p̂ ≥ τ_b` and `tp̂ < 10`, set `tp̂ ← 10 + ε_b`;
   * if `p̂ < τ'_b` and `tp̂ > 10`, set `tp̂ ← 10 − ε_b`.

   `τ, τ', ε` are tuned to maximise the **projected score** (CSI points minus RMSE points lost, computed with the kit's scoring on val windows). This is classic threat-score optimisation of a deterministic forecast. It moves values only near the threshold, so it adds negligible RMSE and keeps responses smooth for the stability check.
2. **Variance restoration (conditional)**: only if a channel's day-8 variance ratio on val < 0.45. Scale anomalies about climatology by `β_k ≥ 1` until the ratio reaches 0.45. It is off unless needed.
3. **Bias correction**: per-channel, per-lead domain-mean bias removal, used only if val shows systematic drift.

---

## 7. Strata-Ens and Strata-Gen (uncertainty)

### Strata-Ens v1 (initial-condition ensemble)

* **B-matrix**: EOFs (top 32 modes, multivariate across the 6 channels) of the model's 1-day forecast errors on train. They are spatially coherent and dynamically consistent. Shipped as `artifacts/bmatrix.npz` (`[32, 6, 32, 36]`, scan-legal).
* **Members**: `x₀ + γ Σ_m z_m √λ_m e_m`, `z ~ N(0,1)`, perturbing all 3 history days coherently. `γ` is calibrated on val so that spread ≈ RMSE of the ensemble mean at day 4.
* **Outputs**: mean, std, p05/p25/p50/p75/p95, `P(tp > {10, 64.5, 115.6})`, `P(t2m anomaly > 4.5 K)`, and up to 8 spaghetti members.
* **Seeded**: same request, same ensemble. Never used by `/simulate`.

### Strata-Gen v2 (stretch)

The same backbone, with a 32-d noise vector injected via conditional LayerNorm (FGN-style) and trained with fair-CRPS on 2 members per sample. It gives sharper members and better calibrated spread. It is adopted for `/v1/ensemble` only if CRPS beats Strata-Ens on val.

---

## 8. Adjoint Lab mathematics

* **Target functionals**: `J = Σ_{(i,j)∈Ω} w_ij · x_k[c, i, j]` (regional mean), plus exceedance-smooth variants (`softplus((x − thr)/s)`) and impact functionals (for example heat-stress people-days).
* **Sensitivity map**: `S_c = σ_c · ∂J/∂x₀[c]`, the change in J per 1σ perturbation, shown per channel. Intermediate-state sensitivities `∂J/∂x_j` for j < k give the backward influence cone.
* **Inverse design**: δ = M ⊙ (G ∗ w), with M the user's region and channel mask and G a Gaussian smoother. Solve `min_w (J(x₀+δ) − J*)²/s² + λ‖w‖²` with Adam (lr warm-start from the sensitivity direction), about 30 iterations, early stop at |J − J*| < tol. Each iteration is one forward plus one backward pass of k steps.
* **4D-Var-lite**: `min_δ ½ δᵀB⁻¹δ + ½ Σ (H(M(x₀+δ)) − y)²/σ_o²`, with δ parameterised in B-EOF space (`δ = Σ a_m √λ_m e_m`), so B⁻¹ is the identity in `a`.

---

## 9. Ablation ladder (feeds the brief)

| # | Model | Purpose |
|---|---|---|
| 0a | Persistence | Grader reference |
| 0b | Climatology (kit 15-day smoothed) | Grader reference |
| 0c | Damped anomaly (per lead, per channel) | Strong statistical baseline, also the fallback twin |
| 1 | Strata-Core, no physics features, one-step only | Neural baseline |
| 2 | + physics features (advection, MFC, ζ, δ, ∇p) | Value of physics awareness |
| 3 | + rollout fine-tune (K = 10) | Value of multi-step training |
| 4 | + metric-aligned weights | Value of loss alignment |
| 5 | + CSI calibration | Heavy-rain gain |
| 6 | Receptive-field sweep R ∈ {6, 9, 12, 16} | Skill vs causality trade-off |
| 7 | (optional) WSNA block, Strata-Gen | Research upside |

Each row reports projected Stage-1 points (both aggregations), per-channel skill at days 1/4/8, CSI, the blur ratio, causality checks, and latency.

---

## 10. Known limits (brief page 1, Q&A)

* **No upper-air information**: 10 m winds are a proxy for the steering flow, so the learned α only partly compensates.
* **Regional domain**: inflow from outside (western disturbances, Pacific typhoon remnants) is unknowable, so the edges revert to climatology fastest.
* **Daily means**: they smooth diurnal convection, cyclone cores are under-resolved at 1°, and peak intensities are biased low.
* **Climate shift**: 2023–24 is warmer than the 2005–2021 climatology. Anomaly persistence carries the current offset, but long leads relax toward a colder attractor.
* **Shock realism**: a t2m-only ocean shock has no SST memory in the data. The model's ocean persistence comes from training statistics, not coupled ocean physics.
* **Out-of-distribution shocks** (more than 4σ) are flagged by the Studio's OOD meter, so their responses should be read qualitatively.
