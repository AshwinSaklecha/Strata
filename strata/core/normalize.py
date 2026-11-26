"""Per-channel z-score normalisation (organiser stats.json). Used only inside the model; the wire is physical."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# organiser stats.json values, used only if the artifact file is missing (emergency twin)
DEFAULT_MEAN = (292.3567810058594, 3.618067502975464, 0.8876520991325378, 0.19133219122886658, 101122.078125, 30.033491134643555)
DEFAULT_STD = (13.46363353729248, 7.553342342376709, 2.8989806175231934, 2.4269521236419678, 619.0198364257812, 20.49437141418457)


def _bcast(v: np.ndarray, ndim: int) -> np.ndarray:
    """Shape a per-channel vector so it broadcasts against [..., 6, 32, 36]."""
    return v.reshape((6, 1, 1))


@dataclass(frozen=True)
class Stats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def from_dict(cls, d: dict) -> "Stats":
        return cls(np.asarray(d["mean"], "f4"), np.asarray(d["std"], "f4"))

    @classmethod
    def from_json(cls, path) -> "Stats":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def default(cls) -> "Stats":
        return cls(np.asarray(DEFAULT_MEAN, "f4"), np.asarray(DEFAULT_STD, "f4"))

    def to_dict(self) -> dict:
        return {"channels": ["t2m", "tp", "u10", "v10", "msl", "tcwv"], "mean": [float(x) for x in self.mean],
                "std": [float(x) for x in self.std]}

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - _bcast(self.mean, x.ndim)) / _bcast(self.std, x.ndim)).astype(np.float32)

    def denormalize(self, z: np.ndarray) -> np.ndarray:
        return (z * _bcast(self.std, z.ndim) + _bcast(self.mean, z.ndim)).astype(np.float32)
