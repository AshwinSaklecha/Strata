"""The four Impact Lenses (inference side, pure numpy). Each takes a rollout [steps, 6, H, W] in physical units.

heat     heat-stress days: daily-mean t2m anomaly >= 4.5 K with t2m >= 32 C (IMD-style departure, adapted to daily
         means), or a wet-bulb proxy >= 28 C (Stull 2011, with humidity estimated from column water vapour)
kharif   water stress: WSI = clip((ET0 - P) / ET0, 0, 1) over the window, ET0 from Hargreaves with FAO-56
         extraterrestrial radiation and an assumed diurnal range; crop-area weighted
wind     capacity factor at 100 m hub height (power law, alpha = 1/7) through a generic power curve, averaged over a
         Rayleigh distribution of sub-daily speeds around the daily mean
flood    IMD rain categories and a risk index: 3-day accumulation / 150 mm, amplified by orographic slope
"""
from __future__ import annotations

import math

import numpy as np

from ..core.grid import LAT, nearest_cell
from .geo import BASINS, WIND_CLUSTERS, Geography

T0 = 273.15
SCALE_HEIGHT_M, RHO_AIR = 2500.0, 1.15        # tcwv -> near-surface specific humidity proxy
HEAT_ANOM_K, HEAT_ABS_C, HEAT_WETBULB_C = 4.5, 32.0, 28.0
DIURNAL_RANGE_K = 10.0
HUB_FACTOR = (100.0 / 10.0) ** (1.0 / 7.0)
CUT_IN, RATED, CUT_OUT = 3.0, 12.0, 25.0
IMD_HEAVY, IMD_VERY_HEAVY, IMD_EXTREME = 64.5, 115.6, 204.5
FLOOD_REF_MM = 150.0
SLOPE_REF = 0.005                              # m of rise per m: full orographic amplification at ~550 m per cell
_V = np.linspace(0.0, 40.0, 321)               # quadrature nodes for the Rayleigh average


def relative_humidity(t2m_k: np.ndarray, tcwv: np.ndarray, msl: np.ndarray) -> np.ndarray:
    q = np.clip(tcwv, 0.0, None) / (SCALE_HEIGHT_M * RHO_AIR)
    e = q * msl / (0.622 + 0.378 * q)
    tc = t2m_k - T0
    es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    return np.clip(100.0 * e / es, 5.0, 99.0)


def wet_bulb_stull(tc: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Stull (2011) empirical wet-bulb temperature (C) from air temperature (C) and relative humidity (%)."""
    return (tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(tc + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def power_curve(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, "f8")
    ramp = (v ** 3 - CUT_IN ** 3) / (RATED ** 3 - CUT_IN ** 3)
    return np.where(v < CUT_IN, 0.0, np.where(v < RATED, ramp, np.where(v <= CUT_OUT, 1.0, 0.0)))


def _rayleigh_cf(v_mean: np.ndarray) -> np.ndarray:
    v_mean = np.asarray(v_mean, "f8")
    sigma = np.maximum(v_mean, 1e-3)[..., None] * math.sqrt(2.0 / math.pi)
    pdf = _V / sigma ** 2 * np.exp(-0.5 * (_V / sigma) ** 2)
    w = pdf / np.maximum(pdf.sum(axis=-1, keepdims=True), 1e-12)
    return (w * power_curve(_V)).sum(axis=-1)


_CF_V = np.linspace(0.0, 40.0, 801)
_CF_TABLE = _rayleigh_cf(_CF_V)  # smooth in the mean speed, so a 0.05 m/s table is exact to ~1e-4


def capacity_factor(v_mean: np.ndarray) -> np.ndarray:
    """Expected power-curve output when sub-daily hub speeds follow a Rayleigh distribution with this mean."""
    return np.interp(np.asarray(v_mean, "f8"), _CF_V, _CF_TABLE)


def extraterrestrial_radiation(theta: float) -> np.ndarray:
    """FAO-56 daily extraterrestrial radiation Ra (MJ m-2 day-1) for each grid latitude at day-of-year angle theta."""
    phi = np.deg2rad(LAT)
    dr = 1.0 + 0.033 * np.cos(theta)
    delta = 0.409 * np.sin(theta - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (24.0 * 60.0 / math.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta)
                                                     + np.cos(phi) * np.cos(delta) * np.sin(ws))


def _top(items: list[dict], key: str, n: int = 5) -> list[dict]:
    return [r for r in sorted(items, key=lambda r: -r[key]) if r[key] > 0][:n]


def heat_lens(roll: np.ndarray, clim: np.ndarray, geo: Geography) -> dict:
    tc = roll[:, 0] - T0
    anom = roll[:, 0] - clim[:, 0]
    tw = wet_bulb_stull(tc, relative_humidity(roll[:, 0], roll[:, 5], roll[:, 4]))
    stress = (((anom >= HEAT_ANOM_K) & (tc >= HEAT_ABS_C)) | (tw >= HEAT_WETBULB_C)) & geo.land
    daily = (stress * geo.population).sum(axis=(1, 2))
    regions = [{"id": r.id, "label": r.label, "people_days": float((stress[:, r.mask] * geo.population[r.mask]).sum())}
               for r in geo.regions]
    return {"people_days": float(daily.sum()), "daily_people": daily.tolist(),
            "max_wet_bulb_c": float(tw[:, geo.land].max()) if geo.land.any() else float("nan"),
            "top_regions": _top(regions, "people_days"), "map": stress.sum(axis=0).astype("f4")}


def kharif_lens(roll: np.ndarray, clim: np.ndarray, theta0: float, geo: Geography) -> dict:
    steps = roll.shape[0]
    p, pc = roll[:, 1].sum(axis=0), clim[:, 1].sum(axis=0)
    et = np.zeros_like(p, dtype="f8")
    for k in range(steps):
        ra = extraterrestrial_radiation(theta0 + 2.0 * math.pi * (k + 1) / 365.0)[:, None]
        tc = roll[k, 0] - T0
        et += np.clip(0.0023 * (tc + 17.8) * math.sqrt(DIURNAL_RANGE_K) * ra * 0.408, 0.0, None)
    wsi = np.where(geo.land, np.clip((et - p) / np.maximum(et, 1e-6), 0.0, 1.0), 0.0)
    w = geo.kharif

    def anomaly(mask) -> float:
        tot_c = (pc * w)[mask].sum()
        return float(100.0 * ((p * w)[mask].sum() - tot_c) / tot_c) if tot_c > 0 else 0.0

    regions = [{"id": r.id, "label": r.label, "wsi": float(wsi[r.mask].mean()), "rain_anomaly_pct": anomaly(r.mask)}
               for r in geo.regions]
    land = geo.land
    return {"index": float((wsi * w).sum() / max(w.sum(), 1e-12)), "rain_anomaly_pct": anomaly(land),
            "rain_mm": float((p * w).sum() / max(w.sum(), 1e-12)), "et_mm": float((et * w).sum() / max(w.sum(), 1e-12)),
            "regions": regions, "map": wsi.astype("f4")}


def wind_lens(roll: np.ndarray, geo: Geography) -> dict:
    cf = capacity_factor(np.hypot(roll[:, 2], roll[:, 3]) * HUB_FACTOR)      # [steps, H, W]
    clusters, daily = [], np.zeros(roll.shape[0])
    for c in WIND_CLUSTERS:
        i, j = nearest_cell(c.lat, c.lon)
        gwh = cf[:, i, j] * c.capacity_mw * 24.0 / 1000.0
        daily += gwh
        clusters.append({"id": c.id, "label": c.label, "lat": c.lat, "lon": c.lon, "capacity_mw": c.capacity_mw,
                         "cf_mean": float(cf[:, i, j].mean()), "gwh": float(gwh.sum())})
    return {"gwh_total": float(daily.sum()), "daily_gwh": daily.tolist(), "clusters": clusters,
            "map": cf.mean(axis=0).astype("f4")}


def flood_lens(roll: np.ndarray, static: np.ndarray, geo: Geography) -> dict:
    tp = roll[:, 1].astype("f8")
    c = np.cumsum(np.concatenate([np.zeros((1,) + tp.shape[1:]), tp]), axis=0)
    acc3 = c[3:] - c[:-3] if tp.shape[0] >= 3 else c[-1:]
    max3 = acc3.max(axis=0)
    oro = np.asarray(static[1], "f8")
    gy, gx = np.gradient(oro, 111e3, 111e3 * np.cos(np.deg2rad(LAT))[:, None].mean())
    slope = np.clip(np.hypot(gx, gy) / SLOPE_REF, 0.0, 1.0)
    risk = np.clip(max3 / FLOOD_REF_MM, 0.0, 3.0) * (1.0 + slope)
    basins = []
    for b in BASINS:
        m = geo.basin_mask(b)
        basins.append({"id": b.id, "label": b.label, "risk": float(risk[m].mean()) if m.any() else 0.0,
                       "max_3day_mm": float(max3[m].max()) if m.any() else 0.0,
                       "cells_over_ref": int((max3[m] > FLOOD_REF_MM).sum())})
    return {"max_3day_mm": float(max3.max()),
            "heavy_cell_days": int(((tp >= IMD_HEAVY) & (tp < IMD_VERY_HEAVY)).sum()),
            "very_heavy_cell_days": int(((tp >= IMD_VERY_HEAVY) & (tp < IMD_EXTREME)).sum()),
            "extreme_cell_days": int((tp >= IMD_EXTREME).sum()),
            "basins": basins, "map": risk.astype("f4")}
