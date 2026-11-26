"""Harmonic climatology: a least-squares fit of K annual harmonics per cell and channel.

A continuous function of the day-of-year angle, so the API's doy_sincos maps straight onto it (no calendar
indexing). Shipped as coefficients [2K+1, 6, 32, 36]: a smooth seasonal cycle, not an archive of past weather.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NONNEG_CHANNELS = (1, 5)  # tp, tcwv


def harmonic_design(thetas: np.ndarray, n_harmonics: int) -> np.ndarray:
    """[N] angles -> [N, 2K+1] columns [1, cos t, sin t, cos 2t, sin 2t, ...]."""
    t = np.asarray(thetas, dtype="f8").reshape(-1)
    cols = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        cols += [np.cos(k * t), np.sin(k * t)]
    return np.stack(cols, axis=1)


class HarmonicClimatology:
    def __init__(self, coeffs: np.ndarray):
        # quantise to float32 once, so save -> load round-trips bit-exactly
        coeffs = np.asarray(coeffs, dtype="f4").astype("f8")
        if coeffs.ndim != 4 or coeffs.shape[0] % 2 != 1:
            raise ValueError(f"coeffs must be [2K+1, C, H, W], got {coeffs.shape}")
        self.coeffs = coeffs

    @property
    def n_harmonics(self) -> int:
        return (self.coeffs.shape[0] - 1) // 2

    @classmethod
    def fit(cls, data: np.ndarray, thetas: np.ndarray, n_harmonics: int = 6) -> "HarmonicClimatology":
        """data [N, C, H, W] (physical units), thetas [N] day-of-year angles."""
        n = data.shape[0]
        a = harmonic_design(thetas, n_harmonics)
        y = np.asarray(data, dtype="f8").reshape(n, -1)
        coef, *_ = np.linalg.lstsq(a, y, rcond=None)
        return cls(coef.reshape((a.shape[1],) + data.shape[1:]))

    def __call__(self, theta) -> np.ndarray:
        scalar = np.ndim(theta) == 0
        a = harmonic_design(np.atleast_1d(theta), self.n_harmonics)
        out = np.tensordot(a, self.coeffs, axes=(1, 0))
        for c in NONNEG_CHANNELS:
            if c < out.shape[1]:
                out[:, c] = np.maximum(out[:, c], 0.0)
        out = out.astype(np.float32)
        return out[0] if scalar else out

    def save(self, path) -> None:
        np.save(Path(path), self.coeffs.astype(np.float32))

    @classmethod
    def load(cls, path) -> "HarmonicClimatology":
        return cls(np.load(Path(path)))

    @classmethod
    def constant(cls, mean: np.ndarray, shape=(32, 36)) -> "HarmonicClimatology":
        """Season-less fallback from per-channel means (used only if artifacts are missing)."""
        c = np.broadcast_to(np.asarray(mean, "f8")[:, None, None], (len(mean),) + tuple(shape))
        return cls(c[None].copy())
