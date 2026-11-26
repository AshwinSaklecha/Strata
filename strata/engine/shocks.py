"""Shock Spec builder. A shock is a physical delta [6, 32, 36] added to init_states[-1] before simulating.

Official presets reproduce the grader's definitions bit for bit. Spec language (see docs/API.md):
  {"preset": "warm_ocean" | "monsoon_stall" | "null"}
  {"components": [{"shape": "box"|"gaussian"|"mask", "channel": "t2m", "op": "add"|"scale", "amount": 3.0, ...}]}
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..core.constraints import clamp_input
from ..core.grid import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, CH, NC, NLAT, NLON, box_mask, distance_deg

PRESETS = ("warm_ocean", "monsoon_stall", "null")
GAUSS_TRUNCATE = 3.0  # Gaussian weights are exactly zero beyond 3 radii: shocks stay local by construction


def official_shock(name: str, last_state: np.ndarray) -> np.ndarray:
    """The organiser's shocks, identical arithmetic: +3 K and +15 % tcwv over the Bay of Bengal; -40 % wind over the Arabian Sea."""
    d = np.zeros((NC, NLAT, NLON), "f4")
    if name == "warm_ocean":
        m = box_mask(BOX_BAY_OF_BENGAL)
        d[0][m] = 3.0
        d[5][m] = 0.15 * last_state[5][m]
    elif name == "monsoon_stall":
        m = box_mask(BOX_ARABIAN_SEA)
        d[2][m] = -0.4 * last_state[2][m]
        d[3][m] = -0.4 * last_state[3][m]
    elif name != "null":
        raise ValueError(f"unknown preset '{name}'")
    return d


def _finite(v: Any, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number") from None
    if not math.isfinite(f):
        raise ValueError(f"{what} must be finite")
    return f


def region_weights(comp: dict) -> np.ndarray:
    """[32, 36] weights in [0, 1] for one component's shape."""
    shape = comp.get("shape")
    if shape == "box":
        box = comp.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("box needs [lat_min, lat_max, lon_min, lon_max]")
        return box_mask(tuple(_finite(b, "box") for b in box)).astype("f8")
    if shape == "gaussian":
        lat, lon = _finite(comp.get("lat"), "lat"), _finite(comp.get("lon"), "lon")
        r = _finite(comp.get("radius_deg", 2.0), "radius_deg")
        if r <= 0:
            raise ValueError("radius_deg must be > 0")
        dist = distance_deg(lat, lon)
        w = np.exp(-0.5 * (dist / r) ** 2)
        w[dist > GAUSS_TRUNCATE * r] = 0.0
        return w / max(w.max(), 1e-12)
    if shape == "mask":
        try:
            m = np.asarray(comp.get("mask"), dtype="f8")
        except (TypeError, ValueError):
            raise ValueError("mask must be a [32][36] array") from None
        if m.shape != (NLAT, NLON) or not np.isfinite(m).all():
            raise ValueError("mask must be a finite [32][36] array")
        return np.clip(m, 0.0, 1.0)
    raise ValueError(f"unknown shape '{shape}'")


def build_shock(spec: dict, last_state: np.ndarray) -> np.ndarray:
    if not isinstance(spec, dict) or not ({"preset", "components"} & spec.keys()):
        raise ValueError("shock spec needs 'preset' or 'components'")
    if "preset" in spec:
        return official_shock(spec["preset"], last_state)
    comps = spec["components"]
    if not isinstance(comps, list) or not comps:
        raise ValueError("'components' must be a non-empty list")
    d = np.zeros((NC, NLAT, NLON), "f8")
    for comp in comps:
        if not isinstance(comp, dict):
            raise ValueError("each component must be an object")
        ch = comp.get("channel")
        if ch not in CH:
            raise ValueError(f"unknown channel '{ch}'")
        op = comp.get("op", "add")
        if op not in ("add", "scale"):
            raise ValueError(f"unknown op '{op}'")
        amount = _finite(comp.get("amount"), "amount")
        w = region_weights(comp)
        c = CH[ch]
        d[c] += amount * w if op == "add" else amount * w * np.asarray(last_state[c], "f8")
    return d.astype(np.float32)


def apply_perturbation(init_states: np.ndarray, perturbation: Optional[np.ndarray]) -> np.ndarray:
    """Return a copy with the delta added to the last day, clamped to physical bounds.

    None and an all-zero delta take the identical code path, so the null shock is bitwise identical to no shock.
    """
    out = np.array(init_states, dtype=np.float32, copy=True)
    pert = np.zeros(out.shape[1:], np.float32) if perturbation is None else np.asarray(perturbation, np.float32)
    pert = np.where(np.isfinite(pert), pert, np.float32(0.0)).astype(np.float32)
    out[-1] = clamp_input(out[-1] + pert)
    return out
