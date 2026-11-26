"""Differentiable physics operators on the 1-degree latitude-longitude grid (PyTorch, inference side).

All operators work on the sphere (dx = R cos(phi) dlambda, dy = R dphi), with central differences in the interior
and one-sided differences at the domain edges, and stay differentiable so the adjoint can backpropagate through them.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

R_EARTH = 6.371e6
DEG = math.pi / 180.0
DAY_S = 86400.0


class SphereGrid(torch.nn.Module):
    """Geometry buffers for a regular 1-degree grid (lat ascending south -> north, lon ascending west -> east)."""

    def __init__(self, lat_deg, lon_deg):
        super().__init__()
        lat = np.asarray(lat_deg, "f8")
        self.h, self.w = len(lat), len(np.asarray(lon_deg))
        cos = np.cos(np.deg2rad(lat))[:, None]
        self.register_buffer("cos", torch.tensor(cos, dtype=torch.float32))
        self.register_buffer("dx", torch.tensor(R_EARTH * cos * DEG, dtype=torch.float32))  # metres per lon cell
        self.dy = R_EARTH * DEG                                                               # metres per lat cell
        ii, jj = np.meshgrid(np.arange(self.h), np.arange(self.w), indexing="ij")
        self.register_buffer("ii", torch.tensor(ii, dtype=torch.float32))
        self.register_buffer("jj", torch.tensor(jj, dtype=torch.float32))


def _like(buf: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return buf.to(dtype=ref.dtype, device=ref.device)


def diff_x(f: torch.Tensor) -> torch.Tensor:
    """Index-space derivative along longitude (last dim)."""
    inner = (f[..., 2:] - f[..., :-2]) * 0.5
    return torch.cat([f[..., 1:2] - f[..., 0:1], inner, f[..., -1:] - f[..., -2:-1]], dim=-1)


def diff_y(f: torch.Tensor) -> torch.Tensor:
    """Index-space derivative along latitude (second-to-last dim)."""
    inner = (f[..., 2:, :] - f[..., :-2, :]) * 0.5
    return torch.cat([f[..., 1:2, :] - f[..., 0:1, :], inner, f[..., -1:, :] - f[..., -2:-1, :]], dim=-2)


def ddx(f: torch.Tensor, g: SphereGrid) -> torch.Tensor:
    return diff_x(f) / _like(g.dx, f)


def ddy(f: torch.Tensor, g: SphereGrid) -> torch.Tensor:
    return diff_y(f) / g.dy


def divergence(u: torch.Tensor, v: torch.Tensor, g: SphereGrid) -> torch.Tensor:
    cos = _like(g.cos, u)
    return (diff_x(u) + diff_y(v * cos)) / (R_EARTH * cos * DEG)


def vorticity(u: torch.Tensor, v: torch.Tensor, g: SphereGrid) -> torch.Tensor:
    cos = _like(g.cos, u)
    return (diff_x(v) - diff_y(u * cos)) / (R_EARTH * cos * DEG)


def moisture_flux_convergence(q: torch.Tensor, u: torch.Tensor, v: torch.Tensor, g: SphereGrid) -> torch.Tensor:
    """-div(q v) in mm/day (q in kg/m2, winds in m/s): directly comparable to rainfall."""
    return -divergence(q * u, q * v, g) * DAY_S


def semi_lagrangian(field: torch.Tensor, u: torch.Tensor, v: torch.Tensor, g: SphereGrid, alpha: torch.Tensor,
                    max_cells: float = 4.0, dt: float = DAY_S) -> torch.Tensor:
    """Advect field [B, C, H, W] for one day by alpha_c * (u, v) [B, H, W]: sample at the departure point.

    The displacement is capped at `max_cells` grid cells, which bounds how far information can travel per step
    (part of the receptive-field budget that keeps shocks causal).
    """
    b, c, h, w = field.shape
    cos = _like(g.cos, u)
    a = alpha.to(dtype=field.dtype, device=field.device).reshape(1, c, 1, 1)
    di = (a * (v * dt / (R_EARTH * DEG))[:, None]).clamp(-max_cells, max_cells)          # cells moved northward
    dj = (a * (u * dt / (R_EARTH * cos * DEG))[:, None]).clamp(-max_cells, max_cells)    # cells moved eastward
    src_i = _like(g.ii, field)[None, None] - di
    src_j = _like(g.jj, field)[None, None] - dj
    grid = torch.stack([2.0 * src_j / (w - 1) - 1.0, 2.0 * src_i / (h - 1) - 1.0], dim=-1)  # (x=lon, y=lat)
    out = F.grid_sample(field.reshape(b * c, 1, h, w), grid.reshape(b * c, h, w, 2), mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out.reshape(b, c, h, w)
