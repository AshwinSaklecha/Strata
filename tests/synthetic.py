"""Synthetic archives with planted, known events (training-side tests only; never imported by the server)."""
from __future__ import annotations

import datetime as dt

import numpy as np

from strata.core import grid as G
from strata.data.loader import Archive

# planted events, all in the middle year: (category, day of year)
PLANTED = {"western_disturbance": 20, "heatwave": 140, "monsoon_onset": 150, "heavy_rain": 200, "cyclone": 300}


def _days(years):
    out = []
    for y in years:
        d = dt.date(y, 1, 1)
        while d.year == y:
            out.append(d)
            d += dt.timedelta(days=1)
    return out


def synthetic_archive(years=(2001, 2002, 2003), seed: int = 0, plant: bool = True) -> Archive:
    days = _days(years)
    n = len(days)
    doy = np.array([d.timetuple().tm_yday for d in days])
    thetas = 2 * np.pi * doy / 365.0
    rng = np.random.default_rng(seed)
    base = np.array([295.0, 2.0, 2.0, 1.0, 100800.0, 35.0])[None, :, None, None]
    amp = np.array([6.0, 1.0, 1.5, 1.0, 300.0, 10.0])[None, :, None, None]
    season = np.sin(thetas)[:, None, None, None]
    noise = np.array([0.8, 0.5, 0.6, 0.6, 60.0, 1.5])[None, :, None, None]
    data = (base + amp * season + rng.normal(0, 1, (n, 6, 32, 36)) * noise).astype("f4")
    # AR(1)-like persistence so persistence beats climatology at day 1
    for t in range(1, n):
        data[t] = 0.6 * data[t - 1] + 0.4 * data[t]
    data[:, 1] = np.abs(data[:, 1])

    lat, lon = G.LAT[:, None], G.LON[None, :]
    lsm = np.ones((32, 36), "f4")
    lsm[(lat < 22) & (lon >= 80)] = 0.0  # Bay of Bengal
    lsm[(lat < 22) & (lon < 73)] = 0.0   # Arabian Sea
    static = np.stack([lsm, np.zeros((32, 36), "f4")])

    years_arr = np.array([d.year for d in days])
    if plant:
        mid = years[len(years) // 2]

        def idx(day_of_year):
            return int(np.where((years_arr == mid) & (doy == day_of_year))[0][0])

        kerala = G.box_mask((8.0, 13.0, 74.0, 78.0))
        i0 = idx(PLANTED["monsoon_onset"])
        for t in range(i0, i0 + 20):
            data[t, 1][kerala] = 25.0
        data[idx(PLANTED["heavy_rain"]), 1, 15:20, 5:11] = 100.0
        north = G.box_mask((20.0, 32.0, 70.0, 88.0)) & (lsm > 0.5)
        data[idx(PLANTED["heatwave"]), 0][north] += 12.0
        data[idx(PLANTED["cyclone"]), 4, 8:12, 25:29] -= 3000.0
        nw = G.box_mask((28.0, 37.5, 70.0, 80.0))
        data[idx(PLANTED["western_disturbance"]), 1][nw] = 40.0

    dates = np.array([d.year * 10000 + d.month * 100 + d.day for d in days])
    return Archive(data=data, years=years_arr, doy=doy, thetas=thetas, static=static, dates=dates)
