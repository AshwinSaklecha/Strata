"""Fit Strata-Ens (training side): B-matrix EOFs of 1-day forecast errors, then gamma by spread-skill on validation.

  errors   z-scored 1-day errors of the shipped twin on training windows, centred
  EOFs     leading right-singular vectors (orthonormal patterns over all 6 channels x 32 x 36 cells)
  gamma    the amplitude for which day-4 ensemble spread matches the error of the ensemble mean
           (spread corrected for finite ensemble size: E[err^2] = (M + 1) / M * spread^2)
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..engine.ensemble import BMatrix, Ensemble


def fit_bmatrix(errors_z: np.ndarray, k: int = 32) -> BMatrix:
    n = errors_z.shape[0]
    a = errors_z.reshape(n, -1).astype("f8")
    a = a - a.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    k = min(k, len(s))
    return BMatrix(modes=vt[:k].reshape((k,) + errors_z.shape[1:]).astype("f4"),
                   sqrt_lambda=(s[:k] / np.sqrt(max(n - 1, 1))).astype("f4"), gamma=1.0)


def one_day_errors(twin, windows, std) -> np.ndarray:
    std = np.asarray(std, "f4")[:, None, None]
    return np.stack([(twin.simulate(w.init, w.doy_sincos, 1, None)[0] - w.truth[0]) / std for w in windows])


def spread_skill_ratio(members: np.ndarray, truth: np.ndarray) -> float:
    """members [W, M, ...], truth [W, ...] in comparable units -> sqrt((M+1)/M) * mean spread / RMSE of the mean."""
    m = members.shape[1]
    spread = np.sqrt(members.var(axis=1, ddof=1).mean())
    rmse = np.sqrt(((members.mean(axis=1) - truth) ** 2).mean())
    return float(np.sqrt((m + 1) / m) * spread / max(rmse, 1e-12))


def calibrate_gamma(twin, bmatrix: BMatrix, windows, std, gammas: Sequence[float] = (1.0, 2.0, 3.0, 4.5, 6.0, 8.0),
                    members: int = 12, lead: int = 4, seed: int = 0) -> tuple[float, list]:
    std = np.asarray(std, "f4")[:, None, None]
    trace = []
    for g in gammas:
        bmatrix.gamma = float(g)
        ens = Ensemble(twin, bmatrix)
        mem, tru = [], []
        for i, w in enumerate(windows):
            d = ens.perturbations(members, seed + i)
            outs = np.stack([twin.simulate(w.init + d[m][None], w.doy_sincos, lead, None)[lead - 1] for m in range(members)])
            mem.append(outs / std)
            tru.append(w.truth[lead - 1] / std)
        trace.append({"gamma": float(g), "ratio": spread_skill_ratio(np.stack(mem), np.stack(tru))})
    best = min(trace, key=lambda t: abs(np.log(max(t["ratio"], 1e-6))))
    bmatrix.gamma = best["gamma"]
    return best["gamma"], trace
