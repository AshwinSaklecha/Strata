"""Strata-Ens: a seeded initial-condition ensemble for the Studio (inference side; never used by /simulate).

Perturbations come from the B-matrix: EOFs of the model's own 1-day forecast errors in standardised units
(artifacts/bmatrix.npz, fitted by scripts/fit_ensemble.py). Member m starts from
    x0 + gamma * std * sum_k z_mk sqrt(lambda_k) e_k ,   z ~ N(0, 1) from a fixed seed,
added coherently to all three history days, so perturbations are spatially coherent and multivariate rather
than white noise. gamma is calibrated on validation years so that day-4 spread matches the error of the
ensemble mean. All members run through the same core as /simulate, in one batched pass when it supports that.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.calendar import angle_from_sincos
from ..core.constraints import clamp_input
from .shocks import apply_perturbation

MAX_MEMBERS = 64
HEAVY_RAIN = 10.0


@dataclass
class BMatrix:
    modes: np.ndarray        # [K, 6, 32, 36] orthonormal EOFs of standardised 1-day errors
    sqrt_lambda: np.ndarray  # [K] standard deviation carried by each mode
    gamma: float = 1.0       # amplitude calibration (spread-skill)

    def save(self, path) -> None:
        np.savez(Path(path), modes=self.modes.astype("f4"), sqrt_lambda=self.sqrt_lambda.astype("f4"),
                 gamma=np.float32(self.gamma))

    @classmethod
    def load(cls, path) -> Optional["BMatrix"]:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                modes, sl, g = z["modes"].astype("f4"), z["sqrt_lambda"].astype("f4"), float(z["gamma"])
        except Exception:
            return None
        if modes.ndim != 4 or modes.shape[1:] != (6, 32, 36) or sl.shape != (modes.shape[0],) or not np.isfinite(g):
            return None
        return cls(modes, sl, g)


class Ensemble:
    def __init__(self, twin, bmatrix: BMatrix):
        self.twin, self.b = twin, bmatrix
        self.std = np.asarray(twin.artifacts.stats.std, "f4")[:, None, None]

    def perturbations(self, members: int, seed: int) -> np.ndarray:
        """[members, 6, 32, 36] physical-unit increments (member 0 is the unperturbed control)."""
        rng = np.random.default_rng(int(seed))
        z = rng.standard_normal((members, len(self.b.sqrt_lambda))).astype("f4")
        z[0] = 0.0
        coef = z * self.b.sqrt_lambda[None]
        return (self.b.gamma * np.tensordot(coef, self.b.modes, axes=(1, 0)) * self.std[None]).astype("f4")

    def run(self, init_states: np.ndarray, doy_sincos, steps: int, members: int = 16, seed: int = 0,
            perturbation: Optional[np.ndarray] = None) -> dict:
        members = int(np.clip(members, 1, MAX_MEMBERS))
        tw = self.twin
        theta0 = angle_from_sincos(doy_sincos)
        x0 = apply_perturbation(tw._sanitize_init(init_states, theta0), perturbation)
        d = self.perturbations(members, seed)
        xs = np.stack([clamp_input(x0 + d[m][None]) for m in range(members)])
        batch = getattr(tw.core, "forecast_batch", None)
        if batch is not None:
            outs, ps = batch(xs, theta0, int(steps))
        else:
            res = [tw._forecast(x, theta0, int(steps)) for x in xs]
            outs, ps = np.stack([r[0] for r in res]), (None if res[0][1] is None else np.stack([r[1] for r in res]))
        outs = np.stack([tw._finish(outs[m], None if ps is None else ps[m], xs[m]) for m in range(members)])
        q10, q50, q90 = np.quantile(outs, [0.1, 0.5, 0.9], axis=0)
        return {"members": members, "mean": outs.mean(axis=0).astype("f4"), "std": outs.std(axis=0).astype("f4"),
                "p10": q10.astype("f4"), "p50": q50.astype("f4"), "p90": q90.astype("f4"),
                "p_heavy_rain": (outs[:, :, 1] > HEAVY_RAIN).mean(axis=0).astype("f4"), "gamma": float(self.b.gamma)}
