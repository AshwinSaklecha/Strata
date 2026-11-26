"""Adjoint Lab: backpropagation through the neural twin (inference side, used only by the /v1 Studio API).

Target functional  J = sum_ij w_ij * x_day[channel, i, j]  (a weighted regional mean of one channel on one day).
sensitivity()      S[c] = std_c * dJ/dx0[c]: the change in J per one-standard-deviation nudge of the last input day
                   at each cell and variable, from a single backward pass. With cone=True it also returns the
                   influence magnitude on every earlier day (the backward-in-time influence cone).
inverse()          designs the smallest smooth shock delta that moves J to a goal: delta = M * max_sigma * std *
                   tanh(G * w) over a control region M and chosen channels (G = Gaussian smoother), with Adam on w.

Gradients flow through the raw neural rollout (rain calibration is a discontinuous post-process and is skipped).
The model weights are never modified, and /simulate never uses this module.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..core.calendar import angle_from_sincos
from ..core.grid import CH, distance_deg
from .shocks import region_weights

TWO_PI = 2.0 * math.pi
MAX_DAY = 15


class AdjointUnavailable(RuntimeError):
    """The live core is not differentiable (statistical fallback twin)."""


def _region(spec) -> np.ndarray:
    if not isinstance(spec, dict):
        raise ValueError("region must be an object")
    if spec.get("shape") == "circle":
        try:
            lat, lon, r = float(spec["lat"]), float(spec["lon"]), float(spec.get("radius_deg", 1.5))
        except (KeyError, TypeError, ValueError):
            raise ValueError("circle needs lat, lon and radius_deg") from None
        return (distance_deg(lat, lon) <= r).astype("f8")
    return region_weights(spec)


def _gauss_kernel(sigma_cells: float) -> torch.Tensor:
    if sigma_cells <= 0:
        return torch.ones(1, 1, 1, 1)
    r = max(1, int(math.ceil(3 * sigma_cells)))
    ax = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-0.5 * (ax / sigma_cells) ** 2)
    k = g[:, None] * g[None, :]
    return (k / k.sum())[None, None]


class AdjointLab:
    def __init__(self, twin):
        model = getattr(twin.core, "model", None)
        if model is None or not hasattr(model, "step"):
            raise AdjointUnavailable("the adjoint needs the neural core; the statistical twin is live")
        self.twin, self.model = twin, model
        self.std = np.asarray(twin.artifacts.stats.std, "f4")

    # ------------------------------------------------------------------ helpers
    def target_weights(self, target: dict):
        if not isinstance(target, dict):
            raise ValueError("target must be an object")
        ch = target.get("channel")
        if ch not in CH:
            raise ValueError(f"unknown channel '{ch}'")
        try:
            day = int(target.get("day", 1))
        except (TypeError, ValueError):
            raise ValueError("day must be an integer") from None
        if not 1 <= day <= MAX_DAY:
            raise ValueError(f"day must be in [1, {MAX_DAY}]")
        w = _region(target.get("region"))
        if not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("target region is empty")
        return CH[ch], day, (w / w.sum()).astype("f4")

    def _prep(self, init: np.ndarray, doy):
        theta0 = angle_from_sincos(doy)
        return self.twin._sanitize_init(init, theta0), theta0

    def _run(self, x: torch.Tensor, theta0: float, day: int) -> list:
        hist, states = x, []
        th = torch.tensor([theta0], dtype=torch.float32)
        for k in range(1, day + 1):
            nxt, _ = self.model.step(hist, th + TWO_PI * k / 365.0)
            states.append(nxt)
            hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
        return states

    def evaluate(self, init: np.ndarray, doy, target: dict) -> float:
        c, day, w = self.target_weights(target)
        x, theta0 = self._prep(init, doy)
        with torch.inference_mode():
            states = self._run(torch.from_numpy(np.ascontiguousarray(x, "f4"))[None], theta0, day)
            return float((states[-1][0, c] * torch.from_numpy(w)).sum())

    # ------------------------------------------------------------------ sensitivity
    def sensitivity(self, init: np.ndarray, doy, target: dict, cone: bool = False) -> dict:
        c, day, w = self.target_weights(target)
        x, theta0 = self._prep(init, doy)
        with torch.enable_grad():
            xt = torch.tensor(np.ascontiguousarray(x, "f4")[None], requires_grad=True)
            states = self._run(xt, theta0, day)
            j = (states[-1][0, c] * torch.from_numpy(w)).sum()
            wrt = [xt] + (states[:-1] if cone else [])
            grads = torch.autograd.grad(j, wrt, allow_unused=True)
        std = self.std[:, None, None]
        s = grads[0][0, -1].numpy() * std
        res = {"J": float(j.detach()), "channel": target["channel"], "day": day, "sensitivity": s.astype("f4")}
        if cone:
            maps = [np.sqrt((s ** 2).sum(axis=0))]
            for g in grads[1:]:
                gs = np.zeros_like(s) if g is None else g[0].numpy() * std
                maps.append(np.sqrt((gs ** 2).sum(axis=0)))
            res["cone"] = [m.astype("f4") for m in maps]
        return res

    # ------------------------------------------------------------------ inverse design
    def inverse(self, init: np.ndarray, doy, target: dict, goal: dict, control: dict, iterations: int = 30,
                tol: float = 0.02, lr: float = 0.05, reg: float = 1e-3) -> dict:
        c, day, w = self.target_weights(target)
        if not isinstance(control, dict):
            raise ValueError("control must be an object")
        mask = _region(control.get("region"))
        mask = mask / max(float(mask.max()), 1e-12)
        names = control.get("channels") or ["t2m"]
        if not isinstance(names, list) or any(n not in CH for n in names):
            raise ValueError("control channels must be channel names")
        chans = [CH[n] for n in dict.fromkeys(names)]
        smooth = float(control.get("smooth_deg", 1.5))
        max_sigma = float(control.get("max_sigma", 2.0))
        if not (0.0 < max_sigma <= 5.0) or not (0.0 <= smooth <= 10.0):
            raise ValueError("max_sigma must be in (0, 5] and smooth_deg in [0, 10]")
        iterations = int(np.clip(int(iterations), 1, 200))
        j0 = self.evaluate(init, doy, target)
        if not isinstance(goal, dict) or goal.get("type") not in ("relative", "absolute", "delta"):
            raise ValueError("goal must be {type: relative|absolute|delta, value}")
        v = float(goal.get("value"))
        if not math.isfinite(v):
            raise ValueError("goal value must be finite")
        j_star = {"relative": j0 * v, "absolute": v, "delta": j0 + v}[goal["type"]]
        scale = max(abs(j_star - j0), 1e-3 * float(self.std[c]))

        x, theta0 = self._prep(init, doy)
        xt = torch.from_numpy(np.ascontiguousarray(x, "f4"))[None]
        kern = _gauss_kernel(smooth)
        pad = kern.shape[-1] // 2
        m_t = torch.from_numpy(mask.astype("f4"))
        amp = torch.tensor([max_sigma * float(self.std[ch]) for ch in chans])[:, None, None]
        wt = torch.from_numpy(w)
        param = torch.zeros(len(chans), *mask.shape, requires_grad=True)
        opt = torch.optim.Adam([param], lr=lr)

        def delta_of(p: torch.Tensor) -> torch.Tensor:
            sm = F.conv2d(F.pad(p[:, None], (pad, pad, pad, pad), mode="replicate"), kern)[:, 0] if pad else p
            sel = amp * torch.tanh(sm) * m_t
            full = torch.zeros(6, *mask.shape)
            return full.index_copy(0, torch.tensor(chans), sel)

        trace = []
        with torch.enable_grad():
            for it in range(iterations):
                d = delta_of(param)
                x_in = torch.cat([xt[:, :-1], (xt[:, -1] + d)[:, None]], dim=1)
                j = (self._run(x_in, theta0, day)[-1][0, c] * wt).sum()
                norm = float((d.detach() / torch.from_numpy(self.std)[:, None, None]).abs().max())
                trace.append({"iter": it, "J": float(j.detach()), "max_sigma": norm})
                if abs(float(j.detach()) - j_star) <= tol * scale:
                    break
                loss = ((j - j_star) / scale) ** 2 + reg * torch.tanh(param).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            d_final = delta_of(param).numpy().astype("f4")
        x_final = np.array(init, "f4", copy=True)
        x_final[-1] = x_final[-1] + d_final
        j_final = self.evaluate(x_final, doy, target)
        trace.append({"iter": len(trace), "J": j_final,
                      "max_sigma": float(np.abs(d_final / self.std[:, None, None]).max())})
        return {"J0": j0, "J_target": j_star, "J": j_final, "perturbation": d_final,
                "max_sigma": trace[-1]["max_sigma"], "iterations": len(trace) - 1, "trace": trace,
                "reached": abs(j_final - j_star) <= max(tol, 0.05) * scale}
