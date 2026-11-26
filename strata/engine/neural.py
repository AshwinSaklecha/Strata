"""Neural core loader for the Twin runtime (inference side): Strata-Core weights on CPU, deterministic.

core.pt holds the full state_dict (weights plus the normalisation, climatology and static buffers), so the model
is self-contained. core.json holds the architecture config. Loaded once; one warm-up rollout before serving.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from ..model.core import CoreConfig, StrataCore


def _load_state(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # very old torch without weights_only
        return torch.load(path, map_location="cpu")


class NeuralCore:
    def __init__(self, model: StrataCore, name: str, meta: dict | None = None):
        self.model = model.eval()
        self.name = name
        self.meta = dict(meta or {})
        self.last_p_heavy = None

    def forecast_batch(self, xs: np.ndarray, theta0: float, steps: int):
        """xs [B, 3, 6, H, W] (universes sharing one day of year) -> (rollouts [B, steps, ...], P(heavy) [B, steps, H, W])."""
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(xs, dtype=np.float32))
            th = torch.full((x.shape[0],), float(theta0), dtype=torch.float32)
            out, logits = self.model.rollout(x, th, int(steps))
            return out.numpy(), torch.sigmoid(logits).numpy()

    def forecast_full(self, init_states: np.ndarray, theta0: float, steps: int):
        """-> (rollout [steps, 6, H, W], P(tp > 10 mm/day) [steps, H, W]), both float32 numpy."""
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(init_states, dtype=np.float32))[None]
            out, logits = self.model.rollout(x, torch.tensor([theta0], dtype=torch.float32), int(steps))
            p = torch.sigmoid(logits[0]).numpy()
            self.last_p_heavy = p
            return out[0].numpy(), p

    def forecast(self, init_states: np.ndarray, theta0: float, steps: int) -> np.ndarray:
        return self.forecast_full(init_states, theta0, steps)[0]


def load_neural_core(core_pt, core_json, artifacts=None) -> NeuralCore:
    meta = json.loads(Path(core_json).read_text())
    cfg = CoreConfig.from_dict(meta["model"])
    state = _load_state(Path(core_pt))
    model = StrataCore(cfg, state["mean"].numpy(), state["std"].numpy(), state["sigma_delta"].numpy(),
                       state["clim_coeffs"].numpy(), state["static"].numpy())
    model.load_state_dict(state, strict=True)
    torch.set_num_threads(max(1, min(int(meta.get("threads", 4)), os.cpu_count() or 1)))
    core = NeuralCore(model, str(meta.get("name", "strata-core")), meta=meta)
    core.forecast(np.repeat(np.asarray(state["mean"].numpy())[None, :, None, None], 3, 0)
                  * np.ones((3, 6, 32, 36), np.float32), 1.0, 2)  # warm-up
    return core
