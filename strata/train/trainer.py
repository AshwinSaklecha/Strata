"""Strata-Core trainer (training side): Stage A one-step, then a rollout curriculum with backprop through time.

Training never imports anything from the server path except the model definition. All data lives on the device
as one tensor; batches are gathered by index. EMA weights are validated each epoch on held-out years and the
best EMA snapshot is exported.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from ..core.climatology import HarmonicClimatology
from ..core.grid import lat_weights
from ..core.normalize import Stats
from ..data.dataset import WindowSampler, extremeness_score, window_starts
from ..data.loader import Archive
from ..model.core import CoreConfig, StrataCore, network_receptive_field, receptive_field
from .losses import MetricLoss

TWO_PI = 2.0 * math.pi
VAL_LEADS = (1, 4, 8)


@dataclass
class TrainConfig:
    name: str = "core_v1"
    model: dict = field(default_factory=dict)
    train_years: tuple = (2005, 2018)
    val_years: tuple = (2019, 2019)
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_iters: int = 200
    stage_a_epochs: int = 20
    stage_b: list = field(default_factory=lambda: [[2, 2, 3e-4], [4, 3, 2e-4], [6, 3, 1e-4], [10, 4, 5e-5]])
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    input_noise: float = 0.02
    bce_weight: float = 0.1
    lead_boost: float = 2.0
    top_frac: float = 0.1
    boost: float = 2.0
    val_stride: int = 3
    seed: int = 0
    device: str = "auto"
    iters_per_epoch: Optional[int] = None
    max_minutes: Optional[float] = None
    grad_ckpt_min_k: int = 8  # recompute each step in backward for K >= this (BPTT memory); 0 = never
    select: str = "best"       # "best": keep the best validation snapshot; "last": export the final weights (refit)
    final_source: str = "ema"  # for select="last": "ema" or "raw"
    plain_mse: bool = False     # ablation: z-scored MSE with uniform weights instead of metric-aligned ones
    save_stage_a: bool = False # also export the best end-of-Stage-A weights to <out>/stage_a (ablation: one-step only)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = set(cls.__dataclass_fields__)
        d = {k: (tuple(v) if k in ("train_years", "val_years") else v) for k, v in d.items() if k in names}
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def rollout_checkpointed(model: StrataCore, init: torch.Tensor, theta0: torch.Tensor, steps: int):
    """Same result as model.rollout, but each step's activations are recomputed during backward instead of stored.
    Memory for K-step backprop drops from K steps of U-Net activations to about one, for ~30% more compute."""
    hist = init
    outs, logits = [], []
    for k in range(1, steps + 1):
        nxt, lg = checkpoint(model.step, hist, theta0 + TWO_PI * k / 365.0, use_reentrant=False)
        outs.append(nxt)
        logits.append(lg)
        hist = torch.cat([hist[:, 1:], nxt[:, None]], dim=1)
    return torch.stack(outs, dim=1), torch.stack(logits, dim=1)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


class Trainer:
    def __init__(self, cfg: TrainConfig, arc: Archive, clim: HarmonicClimatology, stats: Stats, train_stats: dict,
                 out_dir, log=print):
        self.cfg, self.arc, self.stats, self.train_stats = cfg, arc, stats, train_stats
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.device = pick_device(cfg.device)
        self.core_cfg = CoreConfig.from_dict(cfg.model)
        self.model = StrataCore(self.core_cfg, stats.mean, stats.std, train_stats["sigma_delta"], clim.coeffs,
                                arc.static).to(self.device)
        self.ema = EMA(self.model, cfg.ema_decay)
        self.data = torch.tensor(arc.data, device=self.device)
        self.thetas = torch.tensor(arc.thetas, dtype=torch.float32, device=self.device)
        max_k = max([1] + [int(s[0]) for s in cfg.stage_b])
        self.max_k = max(max_k, 10)
        scores = extremeness_score(arc, clim)
        self.sampler = WindowSampler(arc, cfg.train_years, history=3, horizon=self.max_k, day_scores=scores,
                                     top_frac=cfg.top_frac, boost=cfg.boost)
        self.val_starts = window_starts(arc, cfg.val_years[0], cfg.val_years[1], 3, 10)[::cfg.val_stride]
        weights = np.asarray(train_stats["loss_weights"], "f8")
        if cfg.plain_mse:  # ablation: every variable and lead weighted only by 1/std^2
            weights = np.broadcast_to(1.0 / np.asarray(stats.std, "f8") ** 2, weights.shape).copy()
        self.loss = MetricLoss(weights, lead_boost=1.0 if cfg.plain_mse else cfg.lead_boost, bce_weight=cfg.bce_weight)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.history: list[dict] = []
        self.best = {"ss_pooled": -math.inf}
        self.best_state = None
        self.iter = 0
        self.t_start = time.time()
        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
        n = sum(p.numel() for p in self.model.parameters())
        self.log(f"device={self.device} params={n / 1e6:.2f}M rf={receptive_field(self.core_cfg)} "
                 f"train_windows={len(self.sampler.starts)} val_windows={len(self.val_starts)}")

    # ------------------------------------------------------------------ data
    def _batch(self, starts, k: int):
        s = torch.as_tensor(np.asarray(starts), device=self.device, dtype=torch.long)
        idx = s[:, None] + torch.arange(3 + k, device=self.device)[None]
        win = self.data[idx]                                    # [B, 3 + k, 6, H, W]
        return win[:, :3], win[:, 3:], self.thetas[s + 2]

    def use_checkpointing(self, k: int) -> bool:
        return self.cfg.grad_ckpt_min_k > 0 and k >= self.cfg.grad_ckpt_min_k

    def rollout(self, x: torch.Tensor, th: torch.Tensor, k: int):
        """Training rollout: gradient-checkpointed for long K, plain otherwise (identical maths)."""
        if self.use_checkpointing(k):
            return rollout_checkpointed(self.model, x, th, k)
        return self.model.rollout(x, th, k)

    def _out_of_time(self) -> bool:
        return self.cfg.max_minutes is not None and (time.time() - self.t_start) / 60.0 > self.cfg.max_minutes

    # ------------------------------------------------------------------ training
    def train_stage(self, tag: str, k: int, epochs: int, lr: float) -> None:
        cfg = self.cfg
        per_epoch = cfg.iters_per_epoch or max(1, len(self.sampler.starts) // cfg.batch)
        total = per_epoch * epochs
        std = self.model.std[None, None, :, None, None]
        step_in_stage = 0
        for epoch in range(epochs):
            self.model.train()
            losses, t0 = [], time.time()
            for _ in range(per_epoch):
                warm = min(1.0, (self.iter + 1) / max(cfg.warmup_iters, 1))
                cos = 0.5 * (1 + math.cos(math.pi * step_in_stage / max(total, 1)))
                for g in self.opt.param_groups:
                    g["lr"] = lr * warm * (0.05 + 0.95 * cos)
                x, y, th = self._batch(self.sampler.sample(cfg.batch, self.rng), k)
                if cfg.input_noise > 0 and k > 1:
                    x = x + torch.randn_like(x) * std * cfg.input_noise
                    x = torch.cat([x[:, :, :1], x[:, :, 1:2].clamp_min(0), x[:, :, 2:5], x[:, :, 5:].clamp_min(0)], dim=2)
                out, logits = self.rollout(x, th, k)
                loss, parts = self.loss(out, logits, y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.opt.step()
                self.ema.update(self.model)
                losses.append(float(loss.detach()))
                self.iter += 1
                step_in_stage += 1
            val = self.validate(self.ema.model)
            raw = self.validate(self.model)
            rec = {"stage": tag, "k": k, "epoch": epoch, "iter": self.iter, "train_loss": float(np.mean(losses)),
                   "lr": self.opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1), **val,
                   **{f"raw_{kk}": v for kk, v in raw.items()}}
            self.history.append(rec)
            with open(self.out_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if cfg.select == "last":  # refit: always track the latest weights of the chosen source
                src_model = self.model if cfg.final_source == "raw" else self.ema.model
                cand = raw if cfg.final_source == "raw" else val
                self.best = {**cand, "stage": tag, "epoch": epoch, "source": cfg.final_source}
                self.best_state = {kk: v.detach().cpu().clone() for kk, v in src_model.state_dict().items()}
                self.export(self.out_dir / "checkpoint")
                self.log(f"[{tag} e{epoch}] loss {rec['train_loss']:.4f} | (in-sample) ema {val['ss_pooled']:.4f} "
                         f"raw {raw['ss_pooled']:.4f} | {rec['sec']}s")
                if self._out_of_time():
                    return
                continue
            # EMA lags short rollout stages, so the raw weights can be better there: keep whichever wins
            source, cand, src_model = max((("ema", val, self.ema.model), ("raw", raw, self.model)),
                                          key=lambda t: t[1]["ss_pooled"])
            if cand["ss_pooled"] > self.best["ss_pooled"]:
                self.best = {**cand, "stage": tag, "epoch": epoch, "source": source}
                self.best_state = {kk: v.detach().cpu().clone() for kk, v in src_model.state_dict().items()}
                self.export(self.out_dir / "checkpoint")  # a stopped run keeps its best weights
            self.log(f"[{tag} e{epoch}] loss {rec['train_loss']:.4f} | val ss_pooled {val['ss_pooled']:.4f} "
                     f"per-lead {val['ss_per_lead']:.4f} d1/d4/d8 {val['ss_d1']:.3f}/{val['ss_d4']:.3f}/{val['ss_d8']:.3f} "
                     f"| raw {raw['ss_pooled']:.4f} d8 {raw['ss_d8']:.3f} | {rec['sec']}s")
            if self._out_of_time():
                return

    @torch.no_grad()
    def validate(self, model: torch.nn.Module, chunk: int = 64) -> dict:
        """Aggregate lat-weighted MSE on held-out windows -> skill vs min(persistence, harmonic climatology)."""
        model.eval()
        latw = torch.as_tensor(lat_weights(), device=self.device, dtype=torch.float32)[:, None]
        sm = torch.zeros(10, 6, device=self.device)
        sp, sc = torch.zeros_like(sm), torch.zeros_like(sm)
        n = 0
        for i in range(0, len(self.val_starts), chunk):
            s = self.val_starts[i:i + chunk]
            x, y, th = self._batch(s, 10)
            out, _ = model.rollout(x, th, 10)
            clim = torch.stack([model.climatology(th + TWO_PI * (j + 1) / 365.0) for j in range(10)], dim=1)
            pers = x[:, -1:].expand_as(y)
            for acc, pred in ((sm, out), (sp, pers), (sc, clim)):
                acc += ((pred - y) ** 2 * latw).mean(dim=(3, 4)).sum(dim=0)
            n += len(s)
        sm, sp, sc = (t / max(n, 1) for t in (sm, sp, sc))
        li = [k - 1 for k in VAL_LEADS]
        pooled = 1 - torch.sqrt(sm[li].mean(0)) / torch.minimum(torch.sqrt(sp[li].mean(0)), torch.sqrt(sc[li].mean(0)))
        per = 1 - torch.sqrt(sm[li]) / torch.minimum(torch.sqrt(sp[li]), torch.sqrt(sc[li]))   # [3, 6]
        self.model.train()
        return {"ss_pooled": float(pooled.mean()), "ss_per_lead": float(per.mean()),
                "ss_d1": float(per[0].mean()), "ss_d4": float(per[1].mean()), "ss_d8": float(per[2].mean()),
                "ss_channels": [float(v) for v in pooled]}

    def fit(self) -> dict:
        cfg = self.cfg
        self.train_stage("A", 1, cfg.stage_a_epochs, cfg.lr)
        if cfg.save_stage_a:
            self.export(self.out_dir / "stage_a")  # best weights so far are all from Stage A
        for k, epochs, lr in cfg.stage_b:
            if self._out_of_time():
                break
            self.train_stage(f"B{int(k)}", int(k), int(epochs), float(lr))
        summary = {"best_val": self.best, "iters": self.iter, "minutes": round((time.time() - self.t_start) / 60, 1)}
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    # ------------------------------------------------------------------ export
    def best_model(self) -> StrataCore:
        m = copy.deepcopy(self.ema.model).cpu()
        if self.best_state is not None:
            m.load_state_dict(self.best_state)
        return m.eval()

    def export(self, out_dir) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        m = self.best_model()
        torch.save(m.state_dict(), out_dir / "core.pt")
        meta = {
            "name": f"strata-core-{self.cfg.name}",
            "version": 1,
            "model": self.core_cfg.to_dict(),
            "params": int(sum(p.numel() for p in m.parameters())),
            "network_receptive_field": network_receptive_field(self.core_cfg),
            "receptive_field": receptive_field(self.core_cfg),
            "train_years": list(self.cfg.train_years),
            "val_years": list(self.cfg.val_years),
            "best_val": self.best,
            "iters": self.iter,
            "threads": 4,
        }
        (out_dir / "core.json").write_text(json.dumps(meta, indent=1))
        return out_dir
