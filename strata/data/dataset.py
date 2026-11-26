"""Year splits, forecast windows, a weighted window sampler and the extremeness score (training side).

A window is 3 history days (the API's init_states) plus `horizon` truth days. t0 is the last input day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core.climatology import HarmonicClimatology
from .loader import Archive
from .regions import daily_indices

SPLITS = {"train": (2005, 2018), "val": (2019, 2019), "test": (2020, 2021), "all": (2005, 2021)}
HISTORY, HORIZON = 3, 10


@dataclass
class Window:
    start: int
    t0: int
    init: np.ndarray          # [history, 6, 32, 36]
    truth: np.ndarray         # [horizon, 6, 32, 36]
    theta_last: float
    doy_sincos: list
    target_dates: np.ndarray  # [horizon] yyyymmdd
    date: int                 # yyyymmdd of t0
    name: str = ""
    category: str = ""
    meta: dict = field(default_factory=dict)


def window_starts(arc: Archive, first: int, last: int, history: int = HISTORY, horizon: int = HORIZON) -> np.ndarray:
    """Start indices whose whole window (history + horizon days) lies inside the year range."""
    n = history + horizon
    ok = ((arc.years >= first) & (arc.years <= last)).astype(int)
    if len(ok) < n:
        return np.zeros(0, int)
    full = np.convolve(ok, np.ones(n, int), mode="valid")
    return np.flatnonzero(full == n)


def make_window(arc: Archive, start: int, history: int = HISTORY, horizon: int = HORIZON, name: str = "",
                category: str = "") -> Window:
    t0 = start + history - 1
    th = float(arc.thetas[t0])
    return Window(start=start, t0=t0, init=arc.data[start:t0 + 1].copy(), truth=arc.data[t0 + 1:t0 + 1 + horizon].copy(),
                  theta_last=th, doy_sincos=[float(np.sin(th)), float(np.cos(th))],
                  target_dates=arc.dates[t0 + 1:t0 + 1 + horizon].copy(), date=int(arc.dates[t0]), name=name, category=category)


def extremeness_score(arc: Archive, clim: HarmonicClimatology) -> np.ndarray:
    """Per-day score: the largest standardised index among heavy-rain area, north-India heat, sea-level lows and
    north-west rain. Used to oversample the kind of days the hidden suite contains."""
    idx = daily_indices(arc, clim)
    parts = []
    for key in ("heavy_area", "north_heat", "sea_low", "nw_rain"):
        v = idx[key]
        parts.append((v - np.median(v)) / max(v.std(), 1e-9))
    return np.max(np.stack(parts), axis=0)


class WindowSampler:
    """Draws window start indices (optionally boosting the most extreme windows) and materialises batches."""

    def __init__(self, arc: Archive, years, history: int = HISTORY, horizon: int = HORIZON,
                 day_scores: Optional[np.ndarray] = None, top_frac: float = 0.1, boost: float = 2.0):
        self.arc, self.history, self.horizon = arc, history, horizon
        self.starts = window_starts(arc, years[0], years[1], history, horizon)
        w = np.ones(len(self.starts))
        if day_scores is not None and len(self.starts):
            t0 = self.starts + history - 1
            ws = np.array([day_scores[t:t + horizon + 1].max() for t in t0])
            w[ws >= np.quantile(ws, 1.0 - top_frac)] *= boost
        self.weights = w / w.sum() if len(w) else w

    def sample(self, batch: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.starts, size=batch, p=self.weights)

    def arrays(self, starts: np.ndarray):
        d, h, k = self.arc.data, self.history, self.horizon
        x = np.stack([d[s:s + h] for s in starts])
        y = np.stack([d[s + h:s + h + k] for s in starts])
        th = self.arc.thetas[np.asarray(starts) + h - 1]
        return x, y, th
