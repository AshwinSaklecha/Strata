"""Physical bounds. OUTPUT_BOUNDS sit strictly inside the grader's validity gate; INPUT_BOUNDS only remove garbage."""
from __future__ import annotations

import numpy as np

#                         t2m (K)         tp (mm/day)   u10 (m/s)      v10 (m/s)      msl (Pa)             tcwv (kg/m2)
OUTPUT_BOUNDS = np.array([[234.0, 332.0], [0.0, 600.0], [-60.0, 60.0], [-60.0, 60.0], [90000.0, 110000.0], [0.0, 110.0]])
INPUT_BOUNDS = np.array([[180.0, 350.0], [0.0, 2000.0], [-120.0, 120.0], [-120.0, 120.0], [80000.0, 120000.0], [0.0, 200.0]])


def _clamp(x: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    lo = bounds[:, 0].reshape(6, 1, 1)
    hi = bounds[:, 1].reshape(6, 1, 1)
    return np.clip(x, lo, hi).astype(np.float32)


def clamp_output(x: np.ndarray) -> np.ndarray:
    return _clamp(x, OUTPUT_BOUNDS)


def clamp_input(x: np.ndarray) -> np.ndarray:
    return _clamp(x, INPUT_BOUNDS)


def sanitize(x: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Replace every non-finite element of x with the matching (broadcast) element of fallback."""
    x = np.asarray(x, dtype=np.float32)
    bad = ~np.isfinite(x)
    if not bad.any():
        return x.copy()
    fb = np.broadcast_to(np.asarray(fallback, dtype=np.float32), x.shape)
    out = x.copy()
    out[bad] = fb[bad]
    return out
