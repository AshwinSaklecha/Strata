"""Strata-Core: the neural dynamical core of the twin (inference side).

One step maps three days of physical state to the next day:
  x_{t+1} = x_t + sigma_delta * Delta   for t2m, u10, v10, msl, tcwv   (residual dynamics)
  tp_{t+1} = std_tp * softplus(h)                                       (absolute, never negative)
  p_heavy  = sigmoid(g) ~ P(tp_{t+1} > 10 mm/day)
Inputs mix the state history, a climatology anchor, physics features (semi-Lagrangian advection with a learned
steering-wind scale, moisture-flux convergence, vorticity, divergence, pressure gradient), static geography and
a learned per-cell embedding. Every operation is spatially local, so the per-step receptive field is bounded.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.grid import LAT, LON
from ..physics import ops as P
from .blocks import BoundedUNet

TWO_PI = 2.0 * math.pi
YEAR_DAYS = 365.0
SMOOTH = (0, 2, 3, 4, 5)  # residual channels: t2m, u10, v10, msl, tcwv
N_STATIC_FEATS = 7
N_PHYS_FEATS = 9
COND_DIM = 4


@dataclass(frozen=True)
class CoreConfig:
    c0: int = 96
    c1: int = 192
    n_a: int = 2
    n_b: int = 2
    n_c: int = 2
    k_full: int = 3
    k_half: int = 3
    embed_ch: int = 16
    adv_max_cells: float = 4.0
    adv_alpha_init: float = 1.0
    clip_sigma: float = 8.0
    physics: bool = True  # ablation switch: False feeds zeros in place of the physics features (same layout)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CoreConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @property
    def in_channels(self) -> int:
        return 18 + 3 + 6 + 12 + N_PHYS_FEATS + N_STATIC_FEATS + 2 + self.embed_ch


def network_receptive_field(cfg: CoreConfig) -> int:
    """Theoretical radius (full-resolution cells) of the network alone: stem, stage A, the down/B/up path
    (down 2x2 stride 2, B at half resolution, nearest upsample + 3x3 conv) and stage C."""
    kf, kh = cfg.k_full // 2, cfg.k_half // 2
    return 1 + cfg.n_a * kf + (2 + 2 * cfg.n_b * kh) + cfg.n_c * kf


def receptive_field(cfg: CoreConfig) -> int:
    """Total per-step radius: network plus the widest input feature (capped advection plus bilinear sampling)."""
    feature_reach = max(1, int(math.ceil(cfg.adv_max_cells)) + 1)
    return network_receptive_field(cfg) + feature_reach


def soft_clip(z: torch.Tensor, lim: float, beta: float = 2.0) -> torch.Tensor:
    """Identity inside +-lim (to ~1e-3), smoothly saturating outside: keeps long rollouts bounded and differentiable."""
    return z - F.softplus(z - lim, beta=beta) + F.softplus(-z - lim, beta=beta)


class StrataCore(nn.Module):
    def __init__(self, cfg: CoreConfig, mean, std, sigma_delta, clim_coeffs, static):
        super().__init__()
        self.cfg = cfg
        f32 = dict(dtype=torch.float32)
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, "f4"), **f32))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, "f4"), **f32))
        self.register_buffer("sigma_delta", torch.as_tensor(np.asarray(sigma_delta, "f4"), **f32))
        self.register_buffer("clim_coeffs", torch.as_tensor(np.asarray(clim_coeffs, "f4"), **f32))
        self.n_harmonics = (self.clim_coeffs.shape[0] - 1) // 2
        self.grid = P.SphereGrid(LAT, LON)
        static = torch.as_tensor(np.asarray(static, "f4"), **f32)
        self.register_buffer("static", static)
        self.register_buffer("static_feats", self._static_features(static))
        h, w = static.shape[-2:]
        self.embed = nn.Parameter(torch.randn(cfg.embed_ch, h, w) * 0.02)
        self.adv_log_alpha = nn.Parameter(torch.full((3,), math.log(cfg.adv_alpha_init)))
        self.unet = BoundedUNet(cfg.in_channels, cfg.c0, cfg.c1, cfg.n_a, cfg.n_b, cfg.n_c, cfg.k_full, cfg.k_half, COND_DIM)
        self.head = nn.Conv2d(cfg.c0, 7, 1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.zero_()
            mean_tp = float(self.mean[1]) / float(self.std[1])
            self.head.bias[5] = math.log(math.expm1(max(mean_tp, 1e-3)))  # softplus^-1: start at mean rain
            self.head.bias[6] = math.log(0.11 / 0.89)                        # start at climatological P(tp > 10)

    # ------------------------------------------------------------------ helpers
    def _static_features(self, static: torch.Tensor) -> torch.Tensor:
        lsm, oro = static[0], static[1]
        lat = torch.tensor(np.deg2rad(LAT), dtype=torch.float32)[:, None].expand_as(lsm)
        lon = torch.tensor((LON - 83.0) / 18.0, dtype=torch.float32)[None, :].expand_as(lsm)
        g = self.grid
        dox = P.ddx(oro[None], g)[0] * 20.0
        doy = P.ddy(oro[None], g)[0] * 20.0
        return torch.stack([lsm, oro / 1000.0, torch.sin(lat), torch.cos(lat), lon, dox, doy])

    def climatology(self, theta: torch.Tensor) -> torch.Tensor:
        """Harmonic climatology at angles theta [B] -> [B, 6, H, W] (rain and moisture floored at 0)."""
        cols = [torch.ones_like(theta)]
        for k in range(1, self.n_harmonics + 1):
            cols += [torch.cos(k * theta), torch.sin(k * theta)]
        a = torch.stack(cols, dim=-1).to(self.clim_coeffs.dtype)
        c = torch.einsum("bk,kchw->bchw", a, self.clim_coeffs)
        return torch.cat([c[:, :1], c[:, 1:2].clamp_min(0), c[:, 2:5], c[:, 5:6].clamp_min(0)], dim=1)

    def _cond(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.sin(theta), torch.cos(theta), torch.sin(2 * theta), torch.cos(2 * theta)], dim=-1)

    def features(self, hist: torch.Tensor, theta_next: torch.Tensor) -> torch.Tensor:
        b = hist.shape[0]
        mean, std = self.mean[None, :, None, None], self.std[None, :, None, None]
        x_t = hist[:, -1]
        z_hist = ((hist - mean[:, None]) / std[:, None]).flatten(1, 2)                  # 18
        rain = torch.log1p(hist[:, :, 1].clamp_min(0)) / 3.0                             # 3
        theta_t = theta_next - TWO_PI / YEAR_DAYS
        clim_t, clim_n = self.climatology(theta_t), self.climatology(theta_next)
        anom = (x_t - clim_t) / std                                                     # 6
        clim_feats = torch.cat([(clim_n - mean) / std,
                                (clim_n - clim_t) / self.sigma_delta[None, :, None, None]], dim=1)  # 12
        u, v, msl, q = x_t[:, 2], x_t[:, 3], x_t[:, 4], x_t[:, 5]
        g = self.grid
        tracers = torch.stack([(x_t[:, 0] - clim_t[:, 0]) / self.std[0], (q - clim_t[:, 5]) / self.std[5],
                               x_t[:, 1] / self.std[1]], dim=1)
        adv = P.semi_lagrangian(tracers, u, v, g, alpha=self.adv_log_alpha.exp(), max_cells=self.cfg.adv_max_cells)
        phys = torch.cat([adv, torch.stack([
            P.moisture_flux_convergence(q, u, v, g) / 10.0,
            P.vorticity(u, v, g) * 1e5,
            P.divergence(u, v, g) * 1e5,
            P.ddx(msl, g) * 1e3,
            P.ddy(msl, g) * 1e3,
            torch.sqrt(u * u + v * v + 1e-6) / 5.0,
        ], dim=1)], dim=1)                                                              # 9
        if not self.cfg.physics:
            phys = torch.zeros_like(phys)
        cal = self._cond(theta_next)[:, :2, None, None].expand(-1, -1, *x_t.shape[-2:])  # 2
        stat = self.static_feats[None].expand(b, -1, -1, -1).to(x_t.dtype)               # 7
        emb = self.embed[None].expand(b, -1, -1, -1).to(x_t.dtype)                       # embed_ch
        return torch.cat([z_hist, rain, anom, clim_feats, phys, cal, stat, emb], dim=1)

    # ------------------------------------------------------------------ dynamics
    def step(self, hist: torch.Tensor, theta_next: torch.Tensor):
        """hist [B, 3, 6, H, W] physical, theta_next [B] -> (x_next [B, 6, H, W] physical, heavy-rain logit [B, H, W])."""
        x_t = hist[:, -1]
        h = self.head(self.unet(self.features(hist, theta_next), self._cond(theta_next)))
        mean, std = self.mean[None, :, None, None], self.std[None, :, None, None]
        idx = list(SMOOTH)
        smooth = x_t[:, idx] + self.sigma_delta[idx][None, :, None, None] * h[:, :5]
        z = soft_clip((smooth - mean[:, idx]) / std[:, idx], self.cfg.clip_sigma)
        smooth = z * std[:, idx] + mean[:, idx]
        tcwv = F.softplus(smooth[:, 4:5], beta=2.0)
        tp = self.std[1] * F.softplus(h[:, 5:6])
        x_next = torch.cat([smooth[:, 0:1], tp, smooth[:, 1:4], tcwv], dim=1)
        return x_next, h[:, 6]

    def rollout(self, init: torch.Tensor, theta0: torch.Tensor, steps: int):
        """init [B, 3, 6, H, W] physical, theta0 [B] angle of the last input day -> ([B, S, 6, H, W], [B, S, H, W])."""
        hist = init
        outs, logits = [], []
        for k in range(1, steps + 1):
            nxt, lg = self.step(hist, theta0 + TWO_PI * k / YEAR_DAYS)
            outs.append(nxt)
            logits.append(lg)
            hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
        return torch.stack(outs, dim=1), torch.stack(logits, dim=1)
