"""Network blocks for Strata-Core. Every operation is local in space (no global pooling or normalisation over
H x W), so the receptive field stays bounded and computable."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels at each grid cell (per-pixel). Unlike Group/Instance/BatchNorm it never mixes
    information across the domain, which would break causality."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class FiLM(nn.Module):
    """Feature-wise modulation by a global conditioning vector (the day-of-year encoding). Zero-initialised."""

    def __init__(self, cond_dim: int, c: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * c)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, c: int, k: int, cond_dim: int, mlp_ratio: int = 4, ls_init: float = 0.1):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c, padding_mode="replicate")
        self.norm = ChannelLayerNorm(c)
        self.film = FiLM(cond_dim, c)
        self.pw1 = nn.Conv2d(c, mlp_ratio * c, 1)
        self.pw2 = nn.Conv2d(mlp_ratio * c, c, 1)
        self.gamma = nn.Parameter(torch.full((c,), ls_init))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.film(self.norm(self.dw(x)), cond)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.gamma[None, :, None, None] * h


class BoundedUNet(nn.Module):
    """stem -> A (full res) -> down x2 -> B (half res) -> up x2 + skip -> C (full res). One level only."""

    def __init__(self, in_ch: int, c0: int, c1: int, n_a: int, n_b: int, n_c: int, k_full: int, k_half: int,
                 cond_dim: int):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, c0, 3, padding=1, padding_mode="replicate")
        self.a = nn.ModuleList([ConvNeXtBlock(c0, k_full, cond_dim) for _ in range(n_a)])
        self.down = nn.Conv2d(c0, c1, 2, stride=2)
        self.b = nn.ModuleList([ConvNeXtBlock(c1, k_half, cond_dim) for _ in range(n_b)])
        self.up = nn.Conv2d(c1, c0, 3, padding=1, padding_mode="replicate")
        self.fuse = nn.Conv2d(2 * c0, c0, 1)
        self.c = nn.ModuleList([ConvNeXtBlock(c0, k_full, cond_dim) for _ in range(n_c)])
        self.out_norm = ChannelLayerNorm(c0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem(x))
        for blk in self.a:
            h = blk(h, cond)
        skip = h
        h = self.down(h)
        for blk in self.b:
            h = blk(h, cond)
        h = self.up(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.fuse(torch.cat([h, skip], dim=1))
        for blk in self.c:
            h = blk(h, cond)
        return self.out_norm(h)
