"""The Twin runtime: the single entry point every product surface uses (grader, Studio, impact).

simulate(): sanitize -> core forecast -> rain calibration (cores with a heavy-rain probability only) -> safety net.
Deterministic by construction.

Branch-relative safety net: when a perturbation is given, the twin also runs the unperturbed base and returns
  base + L * std * tanh((branch - base) / (L * std)),   L = RESPONSE_LIMIT_SIGMA = 4
per cell and channel. Responses up to about 1 std pass almost unchanged (1.00 -> 0.98), the sign and ordering are
kept, every value stays between base and raw branch (so physical bounds hold), and no shock, however wild, can
produce a numerically exploding branch. A null or all-zero perturbation never takes this path, so it is bitwise
identical to no perturbation.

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
from .calibration import RainCalibration
from .shocks import apply_perturbation

log = logging.getLogger("strata.twin")
LFS_MAGIC = b"version https://git-lfs"
RESPONSE_LIMIT_SIGMA = 4.0


def limit_response(base: np.ndarray, branch: np.ndarray, std, limit: float = RESPONSE_LIMIT_SIGMA) -> np.ndarray:
    """Soft-saturate branch - base at `limit` standard deviations per cell and channel ([..., 6, H, W])."""
    s = limit * np.asarray(std, "f8").reshape(6, 1, 1)
    d = np.asarray(branch, "f8") - base
    return (base + s * np.tanh(d / s)).astype(np.float32)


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
    def __init__(self, core: Core, artifacts: Artifacts, calibration: Optional[RainCalibration] = None):
        self.core = core
        self.artifacts = artifacts
        self.calibration = calibration or RainCalibration.identity()
        self.name = core.name
        self.last_ms = 0.0
        self.last_p_heavy: Optional[np.ndarray] = None
        self.last_raw_max_sigma = 0.0  # largest branch response before the safety net (0 for unperturbed runs)
        self.std = np.asarray(artifacts.stats.std, np.float32)

    def climatology(self, theta) -> np.ndarray:
        return self.artifacts.clim(theta)

    def _sanitize_init(self, init_states: np.ndarray, theta0: float) -> np.ndarray:
        x = np.asarray(init_states, np.float32)
        if not np.isfinite(x).all():
            day = 2.0 * np.pi / YEAR_DAYS
            fb = np.stack([self.climatology(theta0 - day * (len(x) - 1 - i)) for i in range(len(x))])
            x = sanitize(x, fb)
        return clamp_input(x)

    def _run(self, x: np.ndarray, theta0: float, steps: int):
        out, p_heavy = self._forecast(x, theta0, steps)
        return self._finish(out, p_heavy, x), p_heavy  # calibration, non-finite cells -> persistence, clamps

    def _limit(self, base: np.ndarray, branch: np.ndarray) -> np.ndarray:
        self.last_raw_max_sigma = float(np.abs((branch - base) / self.std[:, None, None]).max())
        return limit_response(base, branch, self.std)

    def simulate(self, init_states: np.ndarray, doy_sincos, steps: int, perturbation: Optional[np.ndarray] = None) -> np.ndarray:
        t0 = time.perf_counter()
        theta0 = angle_from_sincos(doy_sincos)
        x0 = self._sanitize_init(init_states, theta0)
        x = apply_perturbation(x0, perturbation)
        out, p_heavy = self._run(x0, theta0, int(steps))
        self.last_raw_max_sigma = 0.0
        if not np.array_equal(x, x0):  # a real shock: run the branch and apply the branch-relative safety net
            branch, p_heavy = self._run(x, theta0, int(steps))
            out = self._limit(out, branch)
        self.last_p_heavy = p_heavy
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def _finish(self, out: np.ndarray, p_heavy: Optional[np.ndarray], x: np.ndarray) -> np.ndarray:
        if p_heavy is not None and self.calibration.active:
            out = np.array(out, np.float32, copy=True)
            out[:, 1] = self.calibration.apply(out[:, 1], p_heavy)
        out = sanitize(out, np.broadcast_to(x[-1], out.shape))
        return clamp_output(out)

    def simulate_many(self, init_states: np.ndarray, doy_sincos, steps: int, perturbations: list):
        """Several universes from one initial state (None = no shock) -> (rollouts [B, steps, 6, H, W],
        heavy-rain probabilities [B, steps, H, W] or None). One batched forward pass when the core supports it.
        When the first universe is the unperturbed base, the others get the same branch-relative safety net as
        simulate(); `last_raw_max_sigma` then lists each universe's response before it."""
        t0 = time.perf_counter()
        theta0 = angle_from_sincos(doy_sincos)
        x0 = self._sanitize_init(init_states, theta0)
        xs = np.stack([apply_perturbation(x0, p) for p in perturbations])
        batch = getattr(self.core, "forecast_batch", None)
        if batch is not None:
            outs, ps = batch(xs, theta0, int(steps))
        else:
            res = [self._forecast(x, theta0, int(steps)) for x in xs]
            outs = np.stack([r[0] for r in res])
            ps = None if res[0][1] is None else np.stack([r[1] for r in res])
        outs = np.stack([self._finish(outs[b], None if ps is None else ps[b], xs[b]) for b in range(len(xs))])
        raw = [0.0] * len(xs)
        if perturbations and perturbations[0] is None:
            for b in range(1, len(xs)):
                if not np.array_equal(xs[b], xs[0]):
                    outs[b] = self._limit(outs[0], outs[b])
                    raw[b] = self.last_raw_max_sigma
                else:
                    outs[b] = outs[0]
        self.last_raw_max_sigma = raw
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return outs, (None if ps is None else np.asarray(ps, np.float32))

    def _forecast(self, x: np.ndarray, theta0: float, steps: int):
        """(rollout, heavy-rain probability or None). Cores without a probability head use plain forecast()."""
        full = getattr(self.core, "forecast_full", None)
        if full is not None:
            out, p = full(x, theta0, steps)
            return out, (None if p is None else np.asarray(p, np.float32))
        return self.core.forecast(x, theta0, steps), None


def load_twin(artifact_dir) -> TwinRuntime:
    art = load_artifacts(artifact_dir)
    core_pt, core_json = Path(artifact_dir) / "core.pt", Path(artifact_dir) / "core.json"
    if core_pt.is_file() and core_json.is_file():
        if is_lfs_pointer(core_pt):
            log.error("artifacts/core.pt is a Git-LFS pointer, not weights: falling back to the statistical twin")
        else:
            try:
                from .neural import load_neural_core  # Phase 2

                cal = RainCalibration.load(Path(artifact_dir) / "calibration.json")
                return TwinRuntime(load_neural_core(core_pt, core_json, art), art, calibration=cal)
            except Exception as e:  # never fail to serve
                log.error("neural core failed to load (%s): falling back to the statistical twin", type(e).__name__)
    if not art.complete:
        log.warning("artifacts incomplete (%s): emergency twin", ", ".join(art.missing))
        return TwinRuntime(StatisticalCore(art.clim, art.damping, name="strata-emergency-persistence"), art)
    return TwinRuntime(StatisticalCore(art.clim, art.damping), art)


__all__ = ["TwinRuntime", "load_twin", "is_lfs_pointer", "HarmonicClimatology"]
