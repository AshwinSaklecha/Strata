"""Tune the CSI-aware rain calibration on validation windows, scored the way the grader scores (training side).

collect()  runs the twin once per window with calibration switched off and keeps what scoring needs: raw rain and
           heavy-rain probability at the graded leads, the truth, both references, and the (fixed) skill of the
           other five channels.
evaluate_calibration()  re-scores any calibration on that data in milliseconds (vectorised over windows): RMSE skill
           under both lead aggregations and heavy-rain CSI skill, exactly as monsoon_r1.scoring defines them.
tune()     coordinate search over (tau_up, tau_down, eps) at leads 1, 4 and 8, maximising projected points.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..core.grid import lat_weights
from ..engine.calibration import RAIN_THRESH, RainCalibration
from .grader import LEADS, STEPS, _kit, window_clim

OTHER = (0, 2, 3, 4, 5)
UP_GRID = (0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 2.0)     # 2.0 = rule off
DOWN_GRID = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2)                                    # 0.0 = rule off
EPS_GRID = (0.05, 0.2, 0.5, 1.0, 2.0)
OFF = (2.0, 0.0, 0.5)


@dataclass
class CalibData:
    pred_tp: np.ndarray            # [W, L, H, W] raw model rain at the graded leads
    p_heavy: np.ndarray            # [W, L, H, W] heavy-rain probability
    true_tp: np.ndarray
    persist_tp: np.ndarray
    clim_tp: np.ndarray
    other_ss_pooled: np.ndarray    # [W, 5] skill of the other channels, pooled over leads (unchanged by calibration)
    other_ss_by_lead: np.ndarray   # [W, L, 5]
    leads: tuple = LEADS

    def __post_init__(self):
        w = lat_weights()[:, None]
        self._latw = w

        def mse(a):
            return ((a.astype("f8") - self.true_tp) ** 2 * w).mean(axis=(-2, -1))   # [W, L]

        mp, mc = mse(self.persist_tp), mse(self.clim_tp)
        self.ref_pooled = np.minimum(np.sqrt(mp.mean(1)), np.sqrt(mc.mean(1)))     # [W]
        self.ref_lead = np.minimum(np.sqrt(mp), np.sqrt(mc))                       # [W, L]
        self.csi_ref = np.nanmax(np.stack([_csi(self.persist_tp, self.true_tp), _csi(self.clim_tp, self.true_tp)]), axis=0) \
            if len(self.true_tp) else np.zeros(0)


def _csi(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per-window CSI pooled over leads and cells, NaN when there are no events and no forecasts (kit semantics)."""
    p, t = pred > RAIN_THRESH, true > RAIN_THRESH
    ax = tuple(range(1, pred.ndim))
    h, m, f = (p & t).sum(ax), (~p & t).sum(ax), (p & ~t).sum(ax)
    den = h + m + f
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, h / np.maximum(den, 1), np.nan)


def _nanmean_rows(a: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a)
    return np.where(ok.any(-1), np.where(ok, a, 0.0).sum(-1) / np.maximum(ok.sum(-1), 1), np.nan)


def apply_at_leads(cal: RainCalibration, d: CalibData) -> np.ndarray:
    out = np.empty_like(d.pred_tp)
    n = d.pred_tp.shape[0]
    for j, k in enumerate(d.leads):
        out[:, j] = cal.apply(d.pred_tp[:, j], d.p_heavy[:, j], leads=[k] * n)
    return out


def _points(ss: float, csi: float) -> tuple[float, float]:
    """The grader's clipped points, plus a soft version for search (no floor, headroom above the cap)."""
    return (30.0 * float(np.clip(ss / 0.12, 0, 1)) + 15.0 * float(np.clip(csi / 0.10, 0, 1)),
            30.0 * min(ss / 0.12, 1.25) + 15.0 * min(csi / 0.10, 1.5))


def evaluate_calibration(cal: RainCalibration, d: CalibData) -> dict:
    tp = apply_at_leads(cal, d).astype("f8")
    mse = ((tp - d.true_tp) ** 2 * d._latw).mean(axis=(-2, -1))                     # [W, L]
    with np.errstate(divide="ignore", invalid="ignore"):
        ss_tp_pooled = np.where(d.ref_pooled > 0, 1 - np.sqrt(mse.mean(1)) / d.ref_pooled, np.nan)
        ss_tp_lead = np.where(d.ref_lead > 0, 1 - np.sqrt(mse) / d.ref_lead, np.nan)
    ss_pooled = _nanmean_rows(np.concatenate([ss_tp_pooled[:, None], d.other_ss_pooled], axis=1))
    ss_lead = _nanmean_rows(np.concatenate([ss_tp_lead[..., None], d.other_ss_by_lead], axis=2)).mean(axis=1)
    c = _csi(tp, d.true_tp)
    with np.errstate(divide="ignore", invalid="ignore"):
        cs = np.where(np.isfinite(c) & np.isfinite(d.csi_ref) & (d.csi_ref < 1), (c - d.csi_ref) / (1 - d.csi_ref), np.nan)

    def fmean(a):
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else float("nan")

    m_pool, m_lead, m_csi = fmean(ss_pooled), fmean(ss_lead), fmean(cs)
    csi_v = 0.0 if not np.isfinite(m_csi) else m_csi
    pts_pool, soft_pool = _points(m_pool, csi_v)
    pts_lead, soft_lead = _points(m_lead, csi_v)
    return {"mean_ss_pooled": m_pool, "mean_ss_per_lead": m_lead, "mean_csi_skill": m_csi,
            "points_pooled": pts_pool, "points_per_lead": pts_lead, "objective": 0.5 * (soft_pool + soft_lead),
            "ss_pooled_by_window": ss_pooled, "csi_skill_by_window": cs}


def expand_leads(params: dict, n: int = STEPS):
    """Per-lead tables for leads 1..n from the tuned graded leads: linear in between, except that a rule which is
    off at either end takes the nearest graded lead's value (never a half-off threshold)."""
    graded = sorted(params)
    up, down, eps = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(1, n + 1):
        lo = max([g for g in graded if g <= k], default=graded[0])
        hi = min([g for g in graded if g >= k], default=graded[-1])
        a, b = np.asarray(params[lo], "f8"), np.asarray(params[hi], "f8")
        nearest = a if (k - lo) <= (hi - k) else b
        t = 0.0 if hi == lo else (k - lo) / (hi - lo)
        lin = a + t * (b - a)
        up[k - 1] = lin[0] if (a[0] <= 1.0 and b[0] <= 1.0) else nearest[0]
        down[k - 1] = lin[1] if (a[1] > 0.0 and b[1] > 0.0) else nearest[1]
        eps[k - 1] = lin[2]
    return up, down, eps


def build(params: dict, n: int = STEPS, meta: dict | None = None) -> RainCalibration:
    up, down, eps = expand_leads(params, n)
    return RainCalibration(up, down, eps, meta=meta)


def tune(d: CalibData, rounds: int = 3, up_grid: Sequence[float] = UP_GRID, down_grid: Sequence[float] = DOWN_GRID,
         eps_grid: Sequence[float] = EPS_GRID, n: int = STEPS):
    params = {k: OFF for k in d.leads}
    best = evaluate_calibration(build(params, n), d)["objective"]
    trace = []
    for r in range(rounds):
        changed = False
        for k in d.leads:
            for cand_k in ((u, dn, e) for u in up_grid for dn in down_grid for e in eps_grid):
                cand = {**params, k: cand_k}
                obj = evaluate_calibration(build(cand, n), d)["objective"]
                if obj > best + 1e-9:
                    best, params, changed = obj, cand, True
            trace.append({"round": r, "lead": k, "params": list(params[k]), "objective": best})
        if not changed:
            break
    final = evaluate_calibration(build(params, n), d)
    meta = {"graded_params": {str(k): list(v) for k, v in params.items()},
            "val_points_pooled": final["points_pooled"], "val_points_per_lead": final["points_per_lead"],
            "val_csi_skill": final["mean_csi_skill"]}
    return build(params, n, meta=meta), trace


def collect(twin, windows, clim366: np.ndarray, leads: Sequence[int] = LEADS) -> CalibData:
    """Run `twin` (calibration temporarily off) on each window and keep what evaluate_calibration needs."""
    S, _ = _kit()
    li = [k - 1 for k in leads]
    saved = twin.calibration
    twin.calibration = RainCalibration.identity()
    cols = {k: [] for k in ("pred", "p", "true", "pers", "clim", "oss", "oss_lead")}
    try:
        for w in windows:
            out = np.asarray(twin.simulate(w.init, w.doy_sincos, STEPS, None), "f4")
            if twin.last_p_heavy is None:
                raise ValueError("calibration needs a core with a heavy-rain probability head")
            p = np.asarray(twin.last_p_heavy, "f4")
            cref = window_clim(clim366, w)[li]
            pred, true = out[li], w.truth[li]
            pers = np.repeat(w.init[-1][None], len(li), axis=0)
            ss = S.skill_vs_best_ref(pred, true, pers, cref)["ss"]
            ss_lead = np.stack([S.skill_vs_best_ref(pred[j:j + 1], true[j:j + 1], pers[j:j + 1], cref[j:j + 1])["ss"]
                                for j in range(len(li))])
            for key, v in (("pred", pred[:, 1]), ("p", p[li]), ("true", true[:, 1]), ("pers", pers[:, 1]),
                           ("clim", cref[:, 1]), ("oss", ss[list(OTHER)]), ("oss_lead", ss_lead[:, list(OTHER)])):
                cols[key].append(v)
    finally:
        twin.calibration = saved
    st = {k: np.stack(v) for k, v in cols.items()}
    return CalibData(pred_tp=st["pred"], p_heavy=st["p"], true_tp=st["true"], persist_tp=st["pers"], clim_tp=st["clim"],
                     other_ss_pooled=st["oss"], other_ss_by_lead=st["oss_lead"], leads=tuple(leads))
