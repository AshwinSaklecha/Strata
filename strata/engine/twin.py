"""The Twin runtime: the single entry point every product surface uses (grader, Studio, impact).

simulate(): sanitize -> apply perturbation -> core.forecast -> safety net. Deterministic by construction.
load_twin(): neural core if usable, else the Statistical Twin, else an emergency persistence-relaxation twin.
It never raises, so the server always comes up ready with valid outputs.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from ..core.calendar import YEAR_DAYS, angle_from_sincos
from ..core.climatology import HarmonicClimatology
from ..core.constraints import clamp_input, clamp_output, sanitize
from .artifacts import Artifacts, load_artifacts
from .baseline import StatisticalCore
from .shocks import apply_perturbation

log = logging.getLogger("strata.twin")
LFS_MAGIC = b"version https://git-lfs"


class Core(Protocol):
    name: str

    def forecast(self, init_states: np.ndarray, theta0: float, steps: int) -> np.ndarray: ...


def is_lfs_pointer(path) -> bool:
    """True if `path` is a Git-LFS pointer file instead of real content (a clone without `git lfs pull`)."""
    p = Path(path)
    try:
        with open(p, "rb") as f:
            return f.read(len(LFS_MAGIC)) == LFS_MAGIC
    except OSError:
        return False


class TwinRuntime:
    def __init__(self, core: Core, artifacts: Artifacts):
        self.core = core
        self.artifacts = artifacts
        self.name = core.name
        self.last_ms = 0.0

    def climatology(self, theta) -> np.ndarray:
        return self.artifacts.clim(theta)

    def _sanitize_init(self, init_states: np.ndarray, theta0: float) -> np.ndarray:
        x = np.asarray(init_states, np.float32)
        if not np.isfinite(x).all():
            day = 2.0 * np.pi / YEAR_DAYS
            fb = np.stack([self.climatology(theta0 - day * (len(x) - 1 - i)) for i in range(len(x))])
            x = sanitize(x, fb)
        return clamp_input(x)

    def simulate(self, init_states: np.ndarray, doy_sincos, steps: int, perturbation: Optional[np.ndarray] = None) -> np.ndarray:
        t0 = time.perf_counter()
        theta0 = angle_from_sincos(doy_sincos)
        x = apply_perturbation(self._sanitize_init(init_states, theta0), perturbation)
        out = self.core.forecast(x, theta0, int(steps))
        out = sanitize(out, np.broadcast_to(x[-1], out.shape))  # any non-finite cell falls back to persistence
        out = clamp_output(out)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out


def load_twin(artifact_dir) -> TwinRuntime:
    art = load_artifacts(artifact_dir)
    core_pt, core_json = Path(artifact_dir) / "core.pt", Path(artifact_dir) / "core.json"
    if core_pt.is_file() and core_json.is_file():
        if is_lfs_pointer(core_pt):
            log.error("artifacts/core.pt is a Git-LFS pointer, not weights: falling back to the statistical twin")
        else:
            try:
                from .neural import load_neural_core  # Phase 2

                return TwinRuntime(load_neural_core(core_pt, core_json, art), art)
            except Exception as e:  # never fail to serve
                log.error("neural core failed to load (%s): falling back to the statistical twin", type(e).__name__)
    if not art.complete:
        log.warning("artifacts incomplete (%s): emergency twin", ", ".join(art.missing))
        return TwinRuntime(StatisticalCore(art.clim, art.damping, name="strata-emergency-persistence"), art)
    return TwinRuntime(StatisticalCore(art.clim, art.damping), art)


__all__ = ["TwinRuntime", "load_twin", "is_lfs_pointer", "HarmonicClimatology"]
