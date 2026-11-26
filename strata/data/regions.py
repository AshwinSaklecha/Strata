"""Named regions and daily regional indices used by the event finder and the extremeness score (training side).

Boxes are (lat_min, lat_max, lon_min, lon_max) in degrees, matched on cell centres like the grader's box_mask.
Seasons are day-of-year ranges, so no calendar dates are ever typed.
"""
from __future__ import annotations

import numpy as np

from ..core.climatology import HarmonicClimatology
from ..core.grid import box_mask, lat_weights
from .loader import Archive

KERALA = (8.0, 13.0, 74.0, 78.0)
NORTH_INDIA = (20.0, 32.0, 70.0, 88.0)
BAY = (8.0, 22.0, 80.0, 95.0)
ARABIAN = (8.0, 22.0, 62.0, 75.0)
NW_INDIA = (28.0, 37.5, 70.0, 80.0)

# day-of-year windows
ONSET_SEASON = (140, 190)  # tuned against IMD Kerala onsets 2005-2021: mean abs error 3.1 days
JJAS = (152, 273)
AMJ = (91, 181)
DJF_START, DJF_END = 335, 59
HEAVY_RAIN_MM = 64.5  # IMD "heavy rain" threshold, mm/day


def in_doy(doy: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (doy >= lo) & (doy <= hi)


def in_djf(doy: np.ndarray) -> np.ndarray:
    return (doy >= DJF_START) | (doy <= DJF_END)


def masked_mean(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Lat-weighted mean over `mask` of [N, 32, 36] -> [N]."""
    w = np.broadcast_to(lat_weights()[:, None], mask.shape) * mask
    return (field * w).sum(axis=(-2, -1)) / max(w.sum(), 1e-12)


def daily_indices(arc: Archive, clim: HarmonicClimatology) -> dict[str, np.ndarray]:
    """One value per archive day for each event family."""
    lsm = arc.static[0]
    land, sea = lsm >= 0.5, lsm < 0.5
    c = clim(arc.thetas)
    t2m_anom = arc.data[:, 0] - c[:, 0]
    msl_anom = arc.data[:, 4] - c[:, 4]
    del c
    seas = (box_mask(BAY) | box_mask(ARABIAN)) & sea
    tp = arc.data[:, 1]
    return {
        "kerala_rain": masked_mean(tp, box_mask(KERALA)),
        "heavy_area": (tp > HEAVY_RAIN_MM).sum(axis=(1, 2)).astype("f8"),
        "north_heat": masked_mean(t2m_anom, box_mask(NORTH_INDIA) & land),
        "sea_low": -msl_anom[:, seas].min(axis=1).astype("f8"),
        "nw_rain": masked_mean(tp, box_mask(NW_INDIA)),
    }
