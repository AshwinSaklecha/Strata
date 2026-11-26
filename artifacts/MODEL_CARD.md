# Model card: strata-core-core_v1_refit

Strata-Core: a bounded-receptive-field neural dynamical core (ConvNeXt blocks in a one-level U-Net, FiLM day-of-year conditioning) with physics features (semi-Lagrangian advection with a learned steering-wind scale, moisture-flux convergence, vorticity, divergence, pressure gradient) and a climatology anchor. Residual heads for t2m/u10/v10/msl/tcwv, an absolute softplus rain head and a heavy-rain probability head.

| Item | Value |
|---|---|
| Parameters | 1.25 M |
| Widths / blocks | c0=96, c1=192; A=2, B=2, C=2 |
| Receptive field per step | network 11 cells + advection <= 4 (+1 interpolation) = 16 cells |
| Training years | 2005-2021 (validation 2021-2021) |
| Training iterations | 5790 |
| Best validation skill (pooled, vs min(persistence, climatology)) | 0.268 |
| Validation skill day 1 / 4 / 8 | 0.449 / 0.236 / 0.060 |

## Local Stage-1 replica (organiser scoring code, unseen test years)

| Part | Pooled | Per-lead |
|---|---|---|
| RMSE skill | 0.175 (30.0/30) | 0.103 (25.7/30) |
| Heavy-rain CSI skill | 0.110 (15.0/15) | |
| Anti-blur | 9.9/10 | |
| Causality | 13.88/15 (min 9.38) | |
| Projected auto points | 68.8/70 | 64.5/70 |
| Hard gate | valid=True, beats persistence d4=True, shock ok=True | |
| Latency (in-process, 10 steps) | 162 ms mean | |

Limits: see docs/MODEL.md section 10.

Note: this is the final refit on 2005-2021 (same recipe as the development model, end-of-schedule EMA weights). The replica
table above is the development model's (trained 2005-2018), for which 2020-21 is unseen; on the refit those years are in-sample
(sanity replica: runs/keep/core_v1_refit_eval). Rain calibration was tuned out-of-sample on 2019 with the development model;
the ensemble B-matrix was refit on 2005-2021 (gamma 3, day-4 spread/skill 0.51).
