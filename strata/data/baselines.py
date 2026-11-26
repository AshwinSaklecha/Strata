"""Fitting for the statistical baselines (training side)."""
from __future__ import annotations

import numpy as np

from ..core.grid import lat_weights
from ..engine.baseline import diffuse


def fit_damping(anom: np.ndarray, kappa: float, max_lead: int) -> list[list[float]]:
    """Per-lead, per-channel retention r[k, c] = <D^k a_0, a_k> / <D^k a_0, D^k a_0>, lat-weighted least squares.

    anom: [N, 6, 32, 36] anomalies on consecutive days. D is the statistical twin's diffusion step, so the fitted
    retention is optimal for exactly the operator used at inference.
    """
    w = lat_weights()[:, None]
    r = []
    spread = anom.copy()
    for k in range(1, max_lead + 1):
        spread = diffuse(spread, kappa)
        s, a = spread[:-k], anom[k:]
        num = (s * a * w).sum(axis=(0, 2, 3))
        den = (s * s * w).sum(axis=(0, 2, 3))
        r.append([float(x) for x in np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)])
    return r
