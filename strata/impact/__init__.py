"""Impact Lens: what a universe means for people, crops, the grid and rivers (see docs/IMPACT.md)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .geo import Geography
from .lenses import flood_lens, heat_lens, kharif_lens, wind_lens

LENSES = ("heat", "kharif", "wind", "flood")


def compute_impacts(roll: np.ndarray, clim: np.ndarray, theta0: float, static: np.ndarray,
                    lenses: Optional[Sequence[str]] = None, geo: Optional[Geography] = None) -> dict:
    """roll, clim: [steps, 6, H, W] (clim = climatology on each forecast day). -> {"summary": {...}, "maps": {...}}."""
    lenses = tuple(lenses or LENSES)
    bad = set(lenses) - set(LENSES)
    if bad:
        raise ValueError(f"unknown lens {sorted(bad)}")
    geo = geo or Geography(static)
    roll = np.asarray(roll, "f8")
    clim = np.asarray(clim, "f8")
    run = {"heat": lambda: heat_lens(roll, clim, geo), "kharif": lambda: kharif_lens(roll, clim, theta0, geo),
           "wind": lambda: wind_lens(roll, geo), "flood": lambda: flood_lens(roll, static, geo)}
    summary, maps = {}, {}
    for name in lenses:
        res = run[name]()
        maps[name] = res.pop("map")
        summary[name] = res
    return {"summary": summary, "maps": maps}


def _delta(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return b - a
    if isinstance(a, dict) and isinstance(b, dict):
        out = {k: _delta(a[k], b[k]) for k in a if k in b and k not in ("id", "label", "lat", "lon", "capacity_mw")}
        out = {k: v for k, v in out.items() if v is not None}
        for k in ("id", "label"):
            if k in a:
                out[k] = a[k]
        return out
    if isinstance(a, list) and isinstance(b, list) and a and isinstance(a[0], dict) and "id" in a[0]:
        bi = {x["id"]: x for x in b}
        return [_delta(x, bi[x["id"]]) for x in a if x["id"] in bi]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(isinstance(x, (int, float)) for x in a + b):
        return [y - x for x, y in zip(a, b)]
    return None


def impact_delta(base: dict, branch: dict) -> dict:
    """Branch - base for every numeric field of each lens summary (lists keyed by id are matched by id)."""
    return {lens: _delta(base[lens], branch[lens]) for lens in base if lens in branch}


__all__ = ["compute_impacts", "impact_delta", "Geography", "LENSES"]
