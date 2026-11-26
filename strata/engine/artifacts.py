"""Shipped model artifacts: one directory, plain files, loaded once at server start.

  stats.json            organiser normalisation stats
  clim_harmonics.npy    [2K+1, 6, 32, 36] harmonic climatology coefficients
  static.npy            [2, 32, 36] land-sea mask, orography (m)
  damping.json          {"kappa": float, "r": [[6 floats] per lead 1..L]} for the statistical twin
  core.pt + core.json   neural weights and architecture config (Phase 2)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.climatology import HarmonicClimatology
from ..core.normalize import Stats


@dataclass
class Artifacts:
    root: Path
    stats: Stats
    clim: HarmonicClimatology
    static: np.ndarray
    damping: dict
    complete: bool = True
    missing: list = field(default_factory=list)


def write_artifacts(root, *, stats: Stats, clim: HarmonicClimatology, static: np.ndarray, damping: dict) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "stats.json").write_text(json.dumps(stats.to_dict(), indent=1))
    clim.save(root / "clim_harmonics.npy")
    np.save(root / "static.npy", np.asarray(static, np.float32))
    (root / "damping.json").write_text(json.dumps(damping, indent=1))


def _default_damping(n: int = 60) -> dict:
    return {"kappa": 0.1, "r": [[float(0.75 ** k)] * 6 for k in range(1, n + 1)]}


def load_artifacts(root) -> Artifacts:
    """Never raises: anything missing is replaced by a conservative default and reported in `missing`."""
    root = Path(root)
    missing: list[str] = []

    def opt(name, loader):
        p = root / name
        try:
            return loader(p) if p.is_file() else None
        except Exception:
            return None

    stats: Optional[Stats] = opt("stats.json", Stats.from_json)
    if stats is None:
        missing.append("stats.json")
        stats = Stats.default()
    clim = opt("clim_harmonics.npy", HarmonicClimatology.load)
    if clim is None:
        missing.append("clim_harmonics.npy")
        clim = HarmonicClimatology.constant(stats.mean)
    static = opt("static.npy", np.load)
    if static is None or np.shape(static) != (2, 32, 36):
        missing.append("static.npy")
        static = np.zeros((2, 32, 36), np.float32)
    damping = opt("damping.json", lambda p: json.loads(p.read_text()))
    if not damping or "r" not in damping:
        missing.append("damping.json")
        damping = _default_damping()
    return Artifacts(root=root, stats=stats, clim=clim, static=np.asarray(static, np.float32), damping=damping,
                     complete=not missing, missing=missing)
