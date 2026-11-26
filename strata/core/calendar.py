"""Day-of-year angle maths. The API only ever sends [sin, cos] of the LAST input day; calendar years never exist here."""
from __future__ import annotations

import math

import numpy as np

YEAR_DAYS = 365.0
TWO_PI = 2.0 * math.pi


def angle_from_sincos(sincos) -> float:
    """[sin, cos] (any positive scale) -> angle in [0, 2*pi). Raises ValueError on degenerate input."""
    s, c = float(sincos[0]), float(sincos[1])
    if not (math.isfinite(s) and math.isfinite(c)) or math.hypot(s, c) < 1e-6:
        raise ValueError("doy_sincos must be two finite numbers, not both zero")
    return math.atan2(s, c) % TWO_PI


def doy_to_angle(doy):
    return np.mod(TWO_PI * np.asarray(doy, dtype="f8") / YEAR_DAYS, TWO_PI)


def angle_to_doy(theta):
    return np.mod(np.asarray(theta, dtype="f8") * YEAR_DAYS / TWO_PI, YEAR_DAYS)


def lead_angles(theta0: float, steps: int) -> np.ndarray:
    """Angles of forecast days 1..steps after the day with angle theta0."""
    return np.mod(theta0 + TWO_PI * np.arange(1, steps + 1) / YEAR_DAYS, TWO_PI)


def sincos(theta) -> np.ndarray:
    t = np.asarray(theta, dtype="f8")
    return np.stack([np.sin(t), np.cos(t)], axis=-1)
