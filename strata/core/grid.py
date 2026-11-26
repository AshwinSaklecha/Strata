"""Grid, channels and geometry shared by every part of Strata (mirrors the organiser contract exactly).

32 x 36 cells of 1 degree; centres lat 6.5..37.5 (south -> north), lon 65.5..100.5 (west -> east).
Channel order (axis -3 of every state array), physical units on the wire:
  0 t2m K | 1 tp mm/day | 2 u10 m/s | 3 v10 m/s | 4 msl Pa | 5 tcwv kg/m2
"""
from __future__ import annotations

import numpy as np

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
CH = {name: i for i, name in enumerate(CHANNELS)}
UNITS = ("K", "mm/day", "m/s", "m/s", "Pa", "kg/m2")
NC, NLAT, NLON = 6, 32, 36
T_IN = 3
STATE_SHAPE = (NC, NLAT, NLON)
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)
STATIC_CHANNELS = ("land_sea_mask", "orography_m")

# official shock boxes as (lat_min, lat_max, lon_min, lon_max) in degrees
BOX_BAY_OF_BENGAL = (8.0, 20.0, 82.0, 94.0)
BOX_ARABIAN_SEA = (8.0, 20.0, 65.0, 75.0)

EARTH_RADIUS_M = 6.371e6
DEG = np.pi / 180.0


def box_mask(box) -> np.ndarray:
    """Boolean [32, 36] mask of cells whose centre lies inside the box (inclusive), as the grader defines it."""
    la0, la1, lo0, lo1 = box
    return ((LAT >= la0) & (LAT <= la1))[:, None] & ((LON >= lo0) & (LON <= lo1))[None, :]


def lat_weights() -> np.ndarray:
    """cos(latitude) weights normalised to mean 1 (the grader's RMSE weighting)."""
    w = np.cos(np.deg2rad(LAT))
    return w / w.mean()


def nearest_cell(lat: float, lon: float) -> tuple[int, int]:
    """Index (i, j) of the cell whose centre is closest to (lat, lon), clipped to the domain."""
    i = int(np.clip(np.rint(lat - LAT[0]), 0, NLAT - 1))
    j = int(np.clip(np.rint(lon - LON[0]), 0, NLON - 1))
    return i, j


def distance_deg(lat: float, lon: float) -> np.ndarray:
    """[32, 36] local-flat distance in degrees from (lat, lon), longitude scaled by cos(lat)."""
    dlat = LAT[:, None] - lat
    dlon = (LON[None, :] - lon) * np.cos(np.deg2rad(lat))
    return np.sqrt(dlat ** 2 + dlon ** 2)
