"""Training statistics: tendency scale sigma_delta and metric-aligned loss weights (training side).

The grader scores mean over channels of 1 - RMSE/RMSE_ref with RMSE_ref = min(persistence, climatology), so a loss
that divides each (lead, channel) MSE by its reference MSE spends capacity where points are earned (ADR-008).
"""
from __future__ import annotations

import numpy as np

from ..core.climatology import HarmonicClimatology
from ..core.grid import lat_weights
from .loader import Archive


def _lat_mse(err: np.ndarray) -> np.ndarray:
    """[N, 6, 32, 36] errors -> [6] lat-weighted MSE."""
    w = lat_weights()[:, None]
    return (err.astype("f8") ** 2 * w).mean(axis=(0, 2, 3))


def tendency_sigma(data: np.ndarray) -> np.ndarray:
    d = np.diff(data.astype("f8"), axis=0)
    return d.std(axis=(0, 2, 3))


def reference_mse(data: np.ndarray, clim_values: np.ndarray, max_lead: int) -> dict:
    """Lat-weighted MSE of persistence and climatology for leads 1..max_lead. clim_values: climatology on each day."""
    persist, climo = [], []
    for k in range(1, max_lead + 1):
        persist.append(_lat_mse(data[k:] - data[:-k]).tolist())
        climo.append(_lat_mse(data[k:] - clim_values[k:]).tolist())
    return {"persist": persist, "clim": climo}


def loss_weights(ref: dict) -> np.ndarray:
    return 1.0 / np.minimum(np.asarray(ref["persist"]), np.asarray(ref["clim"]))


def compute_train_stats(arc: Archive, years, clim: HarmonicClimatology, max_lead: int = 10) -> dict:
    sel = arc.select_years(years[0], years[1])
    data = arc.data[sel]
    ref = reference_mse(data, clim(arc.thetas[sel]), max_lead)
    return {
        "years": [int(years[0]), int(years[1])],
        "sigma_delta": tendency_sigma(data).tolist(),
        "mse_ref": ref,
        "loss_weights": loss_weights(ref).tolist(),
    }
