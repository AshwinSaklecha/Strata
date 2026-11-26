"""Dynamics diagnostics: a pure-numpy re-implementation of the grader's checks (parity-tested against the kit),
plus physics readouts for the Studio's live Causality Certificate.

Energy of a response = sum over channels of (delta / std)^2 per cell.
near = shock region dilated 3 times with a 4-neighbour cross; teleport radius on day k = 3 + 8 (k + 1) cells.
"""
from __future__ import annotations

import numpy as np

from ..core.grid import NC, NLAT, NLON, box_mask

LOCAL_MIN_FRAC = 0.60
DILATE = 3
MAX_SPEED_CELLS_PER_DAY = 8.0
STABLE_MAX_STD = 5.0
NONZERO_MIN = 1e-3
NULL_TOL = 1e-3
BLUR_MIN_RATIO, BLUR_MAX_RATIO = 0.40, 2.5
CELL_KM = 111.2


def validity(out: np.ndarray, steps: int) -> list[str]:
    bad = []
    if out.shape != (steps, NC, NLAT, NLON):
        return [f"shape {out.shape}"]
    if not np.isfinite(out).all():
        bad.append("NaN/Inf")
    else:
        if out[:, 1].min() < -1e-6:
            bad.append("negative rain")
        t = out[:, 0]
        if t.min() < 233.15 or t.max() > 333.15:
            bad.append("t2m outside [-40, +60] C")
    return bad


def variance_ratio(pred_day: np.ndarray, true_day: np.ndarray) -> np.ndarray:
    vp = pred_day.reshape(NC, -1).var(axis=1)
    vt = true_day.reshape(NC, -1).var(axis=1)
    return np.where(vt > 0, vp / np.maximum(vt, 1e-30), np.nan)


def _region(region) -> np.ndarray:
    if isinstance(region, np.ndarray) and region.shape == (NLAT, NLON):
        return region.astype(bool)
    return box_mask(region)


def near_mask(region, dilate: int = DILATE) -> np.ndarray:
    m = _region(region)
    out = m.copy()
    for _ in range(dilate):
        o = out.copy()
        o[1:] |= out[:-1]
        o[:-1] |= out[1:]
        o[:, 1:] |= out[:, :-1]
        o[:, :-1] |= out[:, 1:]
        out = o
    return out


def _distance_to_region(m: np.ndarray) -> np.ndarray:
    ii, jj = np.indices((NLAT, NLON))
    bi, bj = np.where(m)
    if len(bi) == 0:
        return np.full((NLAT, NLON), np.inf)
    return np.sqrt((ii[..., None] - bi) ** 2 + (jj[..., None] - bj) ** 2).min(axis=-1)


def causality_certificate(base: np.ndarray, shock: np.ndarray, region, std: np.ndarray) -> dict:
    """The grader's four checks for one shock (plus extras). base/shock: rollouts [steps, 6, 32, 36]; region: box or mask."""
    std = np.asarray(std, "f8")
    d = np.asarray(shock, "f8") - np.asarray(base, "f8")
    res: dict = {"finite": bool(np.isfinite(d).all())}
    if not res["finite"]:
        return {**res, "nonzero": False, "localized": False, "propagates": False, "stable": False, "no_teleport": False,
                "near_frac_day1": 0.0, "far_frac_max": 1.0, "max_abs_z": float("inf"), "points": 0.0,
                "total_energy": [], "outside_energy": [], "front_radius_cells": []}
    z = np.abs(d / std[None, :, None, None])
    res["max_abs_z"] = float(z.max())
    res["nonzero"] = bool(z.max() >= NONZERO_MIN)
    res["stable"] = bool(z.max() <= STABLE_MAX_STD)
    e = ((d / std[None, :, None, None]) ** 2).sum(axis=1)
    steps = e.shape[0]
    m = _region(region)
    near = near_mask(m)
    tot1 = e[0].sum()
    res["near_frac_day1"] = float(e[0][near].sum() / tot1) if tot1 > 0 else 0.0
    res["localized"] = bool(tot1 > 0 and res["near_frac_day1"] >= LOCAL_MIN_FRAC)
    out_e = np.array([e[k][~near].sum() for k in range(steps)])
    late = out_e[3:8].mean() if steps >= 8 else out_e[-1]
    grows = bool(late > 1.5 * out_e[0] + 1e-12 and late > 0.02 * max(e.sum(axis=(1, 2)).max(), 1e-12))
    dist = _distance_to_region(m)
    tele = 0.0
    for k in range(steps):
        far = dist > (DILATE + MAX_SPEED_CELLS_PER_DAY * (k + 1))
        tele = max(tele, float(e[k][far].sum() / max(e[k].sum(), 1e-12)))
    res["far_frac_max"] = tele
    res["no_teleport"] = bool(tele < 0.05)
    res["propagates"] = bool(grows and res["no_teleport"])
    # extras for the Studio: energy budget and response-front radius (95 % of energy) per day
    res["total_energy"] = [float(x) for x in e.sum(axis=(1, 2))]
    res["outside_energy"] = [float(x) for x in out_e]
    fronts = []
    for k in range(steps):
        ek = e[k].ravel()
        if ek.sum() <= 0:
            fronts.append(0.0)
            continue
        order = np.argsort(dist.ravel())
        cum = np.cumsum(ek[order]) / ek.sum()
        fronts.append(float(dist.ravel()[order][min(np.searchsorted(cum, 0.95), len(cum) - 1)]))
    res["front_radius_cells"] = fronts
    res["speed_km_per_day"] = float(max(np.diff([0.0] + fronts).max(initial=0.0), 0.0) * CELL_KM)
    res["points"] = causality_points([res], null_ok=True, max_pts=7.5)
    return res


def causality_points(shock_results: list[dict], null_ok: bool, max_pts: float = 15.0) -> float:
    per = max_pts / max(len(shock_results), 1)
    got = 0.0
    for r in shock_results:
        c = 0
        if r["nonzero"]:
            c += 1
            if r["localized"]:
                c += 1 + int(bool(r["propagates"])) + int(bool(r["stable"]))
        got += per * c / 4.0
    return float(got * (1.0 if null_ok else 0.5))


def null_consistent(a: np.ndarray, b: np.ndarray, std: np.ndarray) -> bool:
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or a.shape != b.shape:
        return False
    return bool((np.abs(a - b) / np.asarray(std)[None, :, None, None]).max() <= NULL_TOL)
