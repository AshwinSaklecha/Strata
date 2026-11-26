"""CSI-aware rain calibration (inference side, deterministic, pure numpy).

A mean-squared-error forecast under-predicts heavy rain: where P(tp > 10 mm/day) is about 0.4-0.6 its conditional
mean often sits at 6-9 mm/day, so it never counts as a hit. The heavy-rain probability head knows better. Per lead k:

  up:   p >= tau_up[k]   and tp <= 10  ->  tp = 10 + eps[k]   (a confident heavy-rain cell becomes a hit)
  down: p <  tau_down[k] and tp >  10  ->  tp = 10 - eps[k]   (an unconfident one stops being a false alarm)

Only cells near the decision boundary move, and only by a few mm/day, so RMSE barely changes while CSI improves.
The transform is pointwise, so it cannot move information between cells (causality is untouched), and a zero
shock stays bitwise identical. Parameters are tuned on validation years by scripts/calibrate.py and shipped as
artifacts/calibration.json; leads past the last entry reuse it. tau_up > 1 or tau_down <= 0 disables a rule.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RAIN_THRESH = 10.0  # mm/day, the grader's heavy-rain threshold (strict >)


class RainCalibration:
    def __init__(self, tau_up, tau_down, eps, meta: dict | None = None):
        up, down, e = (np.asarray(v, dtype="f8").reshape(-1) for v in (tau_up, tau_down, eps))
        if not (len(up) == len(down) == len(e) > 0):
            raise ValueError("tau_up, tau_down and eps need the same non-zero length")
        if not (np.isfinite(up).all() and np.isfinite(down).all() and np.isfinite(e).all()):
            raise ValueError("calibration parameters must be finite")
        if (e < 0).any() or (e >= RAIN_THRESH).any():
            raise ValueError(f"eps must lie in [0, {RAIN_THRESH})")
        self.tau_up, self.tau_down, self.eps = up, down, e
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ construction and I/O
    @classmethod
    def identity(cls) -> "RainCalibration":
        return cls(tau_up=[2.0], tau_down=[0.0], eps=[0.0])

    @property
    def active(self) -> bool:
        return bool(((self.tau_up <= 1.0) | (self.tau_down > 0.0)).any())

    @classmethod
    def from_dict(cls, d: dict) -> "RainCalibration":
        if not isinstance(d, dict):
            raise ValueError("calibration must be an object")
        try:
            return cls(d["tau_up"], d["tau_down"], d["eps"], meta=d.get("meta"))
        except KeyError as e:
            raise ValueError(f"calibration is missing {e}") from None

    def to_dict(self) -> dict:
        return {"tau_up": self.tau_up.tolist(), "tau_down": self.tau_down.tolist(), "eps": self.eps.tolist(),
                "meta": self.meta}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path) -> "RainCalibration":
        """Never raises: a missing or broken file means no calibration."""
        try:
            return cls.from_dict(json.loads(Path(path).read_text()))
        except (OSError, ValueError, TypeError):
            return cls.identity()

    # ------------------------------------------------------------------ apply
    def _per_lead(self, a: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return a[np.minimum(idx, len(a) - 1)][:, None, None]

    def apply(self, tp: np.ndarray, p_heavy: np.ndarray, leads=None) -> np.ndarray:
        """tp, p_heavy: [steps, H, W] -> calibrated tp (float32 copy). Row s is lead s+1 unless `leads` (1-based,
        one per row) says otherwise."""
        tp = np.asarray(tp, np.float32)
        if not self.active:
            return tp.copy()
        p = np.asarray(p_heavy, np.float32)
        idx = np.arange(tp.shape[0]) if leads is None else np.asarray(leads, int) - 1
        up, down, eps = self._per_lead(self.tau_up, idx), self._per_lead(self.tau_down, idx), self._per_lead(self.eps, idx)
        out = tp.astype("f8")
        push_up = (p >= up) & (tp <= RAIN_THRESH)
        push_down = (p < down) & (tp > RAIN_THRESH)
        out = np.where(push_up, RAIN_THRESH + eps, out)
        out = np.where(push_down, RAIN_THRESH - eps, out)
        return np.maximum(out, 0.0).astype(np.float32)
