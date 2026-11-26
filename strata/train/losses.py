"""Metric-aligned training loss (training side).

skill term: sum_k sum_c lambda_k * w[k, c] * LatMSE_c(lead k) / (sum_k lambda_k * 6), with w = 1/min(MSE_persist,
MSE_clim) in physical units, so a model as good as the better reference scores exactly 1 and every channel counts
like the grader counts it. Plus a BCE term for the heavy-rain probability head.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..core.grid import lat_weights

GRADED_LEADS = (1, 4, 8)
RAIN_THRESH = 10.0


class MetricLoss:
    def __init__(self, loss_weights, lead_boost: float = 2.0, bce_weight: float = 0.1, pos_weight: float | None = None):
        self.w = torch.as_tensor(np.asarray(loss_weights, "f8"), dtype=torch.float32)
        self.lead_boost = float(lead_boost)
        self.bce_weight = float(bce_weight)
        self.pos_weight = pos_weight
        self.latw = torch.as_tensor(lat_weights(), dtype=torch.float32)[:, None]

    def lead_weights(self, k: int) -> torch.Tensor:
        lam = torch.ones(k)
        for lead in GRADED_LEADS:
            if lead <= k:
                lam[lead - 1] = self.lead_boost
        return lam

    def __call__(self, pred: torch.Tensor, logits: torch.Tensor, true: torch.Tensor):
        """pred/true [B, K, 6, H, W] physical, logits [B, K, H, W] -> (loss, parts)."""
        k = pred.shape[1]
        dev, dt = pred.device, pred.dtype
        latw = self.latw.to(dev, dt)
        mse = ((pred - true) ** 2 * latw).mean(dim=(0, 3, 4))           # [K, 6]
        w = self.w[:k].to(dev, dt)
        lam = self.lead_weights(k).to(dev, dt)
        skill = (lam[:, None] * w * mse).sum() / (lam.sum() * mse.shape[1])
        target = (true[:, :, 1] > RAIN_THRESH).to(dt)
        pw = None if self.pos_weight is None else torch.tensor(self.pos_weight, device=dev, dtype=dt)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        loss = skill + self.bce_weight * bce
        return loss, {"skill": float(skill.detach()), "bce": float(bce.detach()),
                      "ratio_by_lead": (w * mse).detach().mean(dim=1).cpu().tolist()}
