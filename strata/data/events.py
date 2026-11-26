"""Data-driven event finder: locates the kinds of windows the hidden suite uses, in any year range, by criteria.

No dates are typed anywhere. Each category picks its strongest day per year inside a day-of-year season, then places
the window so the event falls early in the forecast (t0 = peak - offset).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.climatology import HarmonicClimatology
from .dataset import HISTORY, HORIZON, window_starts
from .loader import Archive
from .regions import AMJ, JJAS, ONSET_SEASON, daily_indices, in_djf, in_doy

CATEGORIES = ("monsoon_onset", "heavy_rain", "heatwave", "cyclone", "western_disturbance")
ONSET_MM = 11.0  # Kerala box-mean rain (mm/day) marking a sustained onset (tuned, see regions.ONSET_SEASON)


@dataclass
class Event:
    category: str
    peak: int      # archive index of the event day
    t0: int        # archive index of the last input day
    score: float
    date: int      # yyyymmdd of the event day (reporting only)

    @property
    def name(self) -> str:
        return f"{self.category}@{self.date}"


def _onset_candidates(rain: np.ndarray, days: np.ndarray) -> list[tuple[int, float]]:
    """First day after mid-May with a rainy day, a rainy following pentad and a dry preceding pentad; else the
    biggest pentad jump in the season."""
    out = []
    for d in days:
        if d < 5 or d + 5 > len(rain):
            continue
        fwd, back = rain[d:d + 5].mean(), rain[d - 5:d].mean()
        out.append((int(d), float(fwd - back), bool(rain[d] >= ONSET_MM and fwd >= ONSET_MM and back < ONSET_MM)))
    hits = [(d, s) for d, s, ok in out if ok]
    if hits:
        return [hits[0]] + sorted(((d, s) for d, s, _ in out), key=lambda x: -x[1])
    return sorted(((d, s) for d, s, _ in out), key=lambda x: -x[1])


def find_events(arc: Archive, clim: HarmonicClimatology, years, offset: int = 2, horizon: int = HORIZON,
                history: int = HISTORY) -> list[Event]:
    idx = daily_indices(arc, clim)
    valid_t0 = set((window_starts(arc, years[0], years[1], history, horizon) + history - 1).tolist())
    events: list[Event] = []
    for y in range(years[0], years[1] + 1):
        in_y = arc.years == y
        doy = arc.doy
        cands = {
            "monsoon_onset": _onset_candidates(idx["kerala_rain"], np.flatnonzero(in_y & in_doy(doy, *ONSET_SEASON))),
            "heavy_rain": _ranked(idx["heavy_area"], in_y & in_doy(doy, *JJAS)),
            "heatwave": _ranked(idx["north_heat"], in_y & in_doy(doy, *AMJ)),
            "cyclone": _ranked(idx["sea_low"], in_y),
            "western_disturbance": _ranked(idx["nw_rain"], in_y & in_djf(doy)),
        }
        for cat in CATEGORIES:
            for peak, score in cands[cat]:
                if peak - offset in valid_t0:
                    events.append(Event(cat, peak, peak - offset, score, int(arc.dates[peak])))
                    break
    return sorted(events, key=lambda e: e.peak)


def _ranked(series: np.ndarray, mask: np.ndarray) -> list[tuple[int, float]]:
    days = np.flatnonzero(mask)
    order = days[np.argsort(-series[days])]
    return [(int(d), float(series[d])) for d in order]


def random_t0s(arc: Archive, years, n: int, seed: int = 0, horizon: int = HORIZON, history: int = HISTORY) -> np.ndarray:
    t0s = window_starts(arc, years[0], years[1], history, horizon) + history - 1
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(t0s, size=min(n, len(t0s)), replace=False))
