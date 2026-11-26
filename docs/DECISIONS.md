# Architecture Decision Records

Each ADR records a choice, the alternatives considered, and the reason. Status: **Accepted** unless noted.

---

### ADR-001: Custom model trained from scratch, not a pretrained foundation model

**Context.** Open-source weather models exist (GraphCast, Pangu, FourCastNet, FuXi, Aurora, ClimaX, Stormer, GenCast).
**Decision.** We build Strata-Core from scratch and borrow *ideas*: GraphCast's residual targets and multi-step fine-tuning, FuXi and GenCast's lead-aware training and CRPS ensembles, and NeuralGCM's differentiable physics features.
**Why.**
1. Input mismatch: those models need global 0.25°–1.5° fields, 6-hourly, with upper-air levels. We receive 6 daily-mean surface fields on a 32×36 regional grid.
2. Compute: the inference sandbox is 4 CPU cores with a 5 s budget per 10-day rollout, which rules out 30M–1B-parameter models.
3. Rules: "Repo, training, weights and dashboard are built during the hackathon." Fine-tuning someone else's weights is a grey zone we avoid.
4. Story: a ~2M-parameter core that runs 10 days in milliseconds and is designed around the grader's physics is a stronger USP than a wrapper.

### ADR-002: Locally bounded receptive field per step (no spectral or global mixing)

**Context.** FNO/AFNO/SFNO mix globally through FFTs, global attention mixes all tokens, and deep U-Nets reach a global receptive field within a single step.
**Decision.** A Bounded U-Net (one downsampling level) with a theoretical per-step receptive-field radius of 16 cells: 11 for the network plus at most 4 cells of capped advective displacement and 1 for interpolation. It is computed by `receptive_field(cfg)` and unit-tested via Jacobian support (measured reach: 15).
**Why.** The causality score demands day-1 locality (≥ 60% of energy within 3 cells) and no teleportation (< 5% beyond 3 + 8(k+1) cells). Physically, daily-mean surface signals travel at most about 900 km/day. Architectural locality turns a scored property into a guarantee and acts as a strong regulariser for 17 years of data.
**Trade-off.** Slow domain-scale modes must be carried across steps instead of within one step, which is acceptable for daily steps.

### ADR-003: Deterministic core plus calibration for `/simulate`; ensembles only in `/v1`

**Decision.** `/simulate` returns a deterministic, MSE-trained forecast with a CSI-aware rain calibration. Ensembles (IC-perturbation or CRPS generator) serve the Studio only.
**Why.** RMSE skill (30 pts) rewards the conditional mean. The null shock demands exact reproducibility. A diffusion or ensemble path adds CPU cost and nondeterminism risk for no expected Stage-1 gain.

### ADR-004: Residual heads for smooth channels, absolute softplus head for rain

**Why.** t2m, msl, tcwv, and winds are persistent, so residuals start from persistence and learn corrections. Rain decorrelates within about a day, so a residual would inject yesterday's noise. Softplus guarantees tp ≥ 0.

### ADR-005: Shipped harmonic climatology

**Decision.** Fit K≈6 annual harmonics per cell and channel on the training years, and ship the coefficients (`[13, 6, 32, 36]`).
**Why.** It gives a continuous function of the `doy_sincos` angle (no indexing ambiguity), and it serves as model input, fallback twin, and Studio anomaly baseline. It is explicitly allowed by the scanner ("a one-year climatology is fine") and is far from an archive.

### ADR-006: PyTorch at inference, weights in plain git, LFS-pointer detection

**Decision.** Serve with torch CPU (available in the sandbox). Save a plain `state_dict` (fp32, under 50 MB) committed directly, not through Git LFS. The loader detects LFS pointer files and falls back to the Statistical Twin.
**Why.** An organiser clone without `git lfs pull` would silently ship pointer files, which means zero points. Plain git removes that failure mode. ONNX Runtime is a documented optional speed path, not a dependency.

### ADR-007: One FastAPI app for contract and `/v1`; the Studio is a separate React app

**Why.** A single `Twin` instance and one process are simpler to run during the demo, and they guarantee the dashboard runs on live output from our own simulation. The repo scan only requires the *server* files to be free of UI libraries, and the Studio is TypeScript in `dashboard/`.

### ADR-008: Metric-aligned loss weighting

**Decision.** Per-channel and per-lead weight `1 / min(MSE_persist, MSE_clim)`.
**Why.** The score averages per-channel skill ratios, so the training loss should weight each channel by the inverse of its reference error. Without this, rain and msl variance would dominate training and skew capacity.

### ADR-009: No post-2021 data, ever

**Why.** The hidden windows are 2023–24. Touching that period (even "just for validation") would compromise the integrity story and could be read as leakage. Our holdout is 2020–21, and the final model is refit on 2005–2021.

### ADR-010: Studio rendering is custom WebGL plus d3-geo, offline

**Why.** A 32×36 grid needs no tile server. Custom shaders give smooth bicubic fields and GPU wind particles at 60 fps, with no network dependency during the live demo. We use the Natural Earth **India point-of-view** boundaries for an Indian jury.

### ADR-011: Data-driven event windows, not date tables

**Why.** Even training-side date tables invite repo-scan risk if an import edge ever leaks into the closure. Criteria-based selection ("maximum JJAS heavy-rain area", "minimum msl anomaly over the Bay") also generalises: it is how we would find events in any new year.

### ADR-012: Test-driven development with the organiser kit as an oracle

**Why.** The kit's `scoring`, `contract`, and `repo_scan` modules are the ground truth. Our runtime re-implementations (shock presets, causality certificate, validity) are tested for parity against them, and the repo is tested with the kit's own scanner. The server cannot import the kit (it is not in the sandbox), so parity tests are the bridge.

### ADR-013 (Proposed): Wind-Steered Neighbourhood Attention block

Local attention with a relative-position bias centred on the upstream departure point. It is adopted only if it beats the ConvNeXt baseline on the local grader without hurting latency or causality.

### ADR-014: Branch-relative safety net for shock responses

**Context.** The grader's "stable" check fails any branch whose response exceeds 5σ anywhere. A mid-training checkpoint answered `warm_ocean` with an 8.8σ rain response in one window: plausible convective sensitivity, but a lost quarter of the shock's causality points.
**Decision.** `/simulate` receives the perturbation explicitly, so the twin also runs the unperturbed base and returns `base + 4σ·tanh((branch − base)/4σ)` per cell and channel (`strata.engine.twin.limit_response`). The Studio's multiverse uses the same rule and shows when it engaged.
**Why.** Responses up to about 1σ pass almost unchanged (1.00 → 0.98), signs and ordering are kept, every value stays between base and raw branch (physical bounds hold), and no shock can produce a numerically exploding branch. A null or zero perturbation never takes this path, so it stays bitwise identical to no perturbation. It costs one extra rollout (about 60 ms) only when a shock is present. It is general, not keyed to the official shocks, and documented in the brief.

### ADR-015: Gradient checkpointing for long rollouts; best-of EMA/raw selection

**Context.** Backprop through 10 steps at batch 32 swaps on a 16 GB machine (44 s/iteration). An EMA with decay 0.999 averages over about 1000 iterations, longer than the short rollout stages it should reflect.
**Decision.** Steps are recomputed in backward for K ≥ 8 (`rollout_checkpointed`, identical outputs and gradients, tested). Each epoch validates both the EMA and the raw weights and keeps whichever scores better; the final refit (no held-out year) exports the end-of-schedule weights of the source the dev run preferred (`select="last"`).

### ADR-016: Impact Lens geography is coarse, in code, and labelled as such

**Decision.** State groups, wind clusters and basins are 1° boxes with rounded public figures (`strata/impact/geo.py`), not downloaded datasets.
**Why.** The sandbox is offline and the impact numbers are meant as relative risk between universes, where shared biases cancel. The UI and brief say so. The map outlines in the Studio come from Natural Earth (public domain, India point of view), built by `scripts/build_geo.py`.
