"""Statistical Twin: harmonic climatology + per-lead damped anomaly + a causal diffusion step.

It is the fallback when neural weights are unavailable, and baseline 0c of the ablation ladder. Each step spreads
an anomaly by at most one cell (5-point diffusion stencil), so shocks are local by construction and never teleport.
"""
from __future__ import annotations

import numpy as np

from ..core.calendar import lead_angles
from ..core.climatology import HarmonicClimatology


def diffuse(a: np.ndarray, kappa: float) -> np.ndarray:
    """One explicit 5-point diffusion step on [..., H, W] with replicate edges (stable for kappa <= 0.25)."""
    p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
    lap = p[..., :-2, 1:-1] + p[..., 2:, 1:-1] + p[..., 1:-1, :-2] + p[..., 1:-1, 2:] - 4.0 * a
    return a + kappa * lap


class StatisticalCore:
    """forecast(init_states, theta0, steps) -> [steps, 6, 32, 36], physical units (before the safety net)."""

    def __init__(self, clim: HarmonicClimatology, damping: dict, name: str = "strata-statistical-v1"):
        self.clim = clim
        self.kappa = float(np.clip(damping.get("kappa", 0.1), 0.0, 0.25))
        r = np.asarray(damping["r"], dtype="f8")  # [L, 6] anomaly retention at lead k
        self.r = np.clip(r, 0.0, 1.0)
        self.name = name

    def _retention(self, k: int) -> np.ndarray:
        """Retention at lead k (1-based); beyond the fitted range, decay geometrically from the last ratio."""
        n = len(self.r)
        if k <= n:
            return self.r[k - 1]
        rate = np.clip(self.r[-1] / np.maximum(self.r[-2], 1e-6), 0.0, 1.0) if n >= 2 else np.full(6, 0.8)
        return self.r[-1] * rate ** (k - n)

    def forecast(self, init_states: np.ndarray, theta0: float, steps: int) -> np.ndarray:
        a0 = init_states[-1].astype("f8") - self.clim(theta0)
        thetas = lead_angles(theta0, steps)
        clim_k = self.clim(thetas).astype("f8")
        out = np.empty((steps,) + a0.shape, dtype="f8")
        spread = a0
        for k in range(1, steps + 1):
            spread = diffuse(spread, self.kappa)
            out[k - 1] = clim_k[k - 1] + self._retention(k)[:, None, None] * spread
        return out.astype(np.float32)
