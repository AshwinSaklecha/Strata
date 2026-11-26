"""Training-side access to the organiser archive (india_climate_train.nc). Never imported by the server."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.calendar import doy_to_angle

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "india_climate_train.nc"


@dataclass
class Archive:
    data: np.ndarray      # [N, 6, 32, 36] float32, physical units, consecutive days
    years: np.ndarray     # [N] int
    doy: np.ndarray       # [N] int, 1-based day of year (the API's convention for doy_sincos)
    thetas: np.ndarray    # [N] float64 day-of-year angle
    static: np.ndarray    # [2, 32, 36] land-sea mask, orography (m)
    dates: np.ndarray     # [N] int yyyymmdd (training side only: reporting and the kit climatology reference)

    def select_years(self, first: int, last: int) -> np.ndarray:
        return (self.years >= first) & (self.years <= last)


def load_archive(path=DEFAULT_PATH) -> Archive:
    import pandas as pd
    import xarray as xr

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: put the organiser's india_climate_train.nc in data/")
    with xr.open_dataset(path) as ds:
        data = ds["data"].values.astype(np.float32)
        static = ds["static"].values.astype(np.float32)
        t = pd.DatetimeIndex(ds["time"].values)
    gaps = np.diff(t.values).astype("timedelta64[D]").astype(int)
    if len(gaps) and not np.all(gaps == 1):
        raise ValueError("archive days are not consecutive")
    doy = np.asarray(t.dayofyear, dtype=int)
    dates = np.asarray(t.year * 10000 + t.month * 100 + t.day, dtype=int)
    return Archive(data=data, years=np.asarray(t.year, dtype=int), doy=doy, thetas=np.asarray(doy_to_angle(doy)),
                   static=static, dates=dates)
