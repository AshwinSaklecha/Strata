"""Local Stage-1 replica: runs a twin in-process on real windows and scores it with the organiser's own scoring code.

Training side only (imports the dev-only kit). It calls the twin object directly and never goes through HTTP,
so this file must never contain the route string the repo scanner keys on.

Reports both plausible skill aggregations (pooled over leads 1/4/8, and averaged per lead), heavy-rain CSI skill,
anti-blur, causality for both official shocks plus the null shock, the hard gate, latency and bootstrap CIs.
"""
from __future__ import annotations

import datetime as dt
import math
import time
from typing import Optional, Sequence

import numpy as np

from ..core.grid import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL
from ..data.dataset import Window
from ..data.loader import Archive

SHOCKS = (("warm_ocean", BOX_BAY_OF_BENGAL), ("monsoon_stall", BOX_ARABIAN_SEA))
LEADS = (1, 4, 8)
STEPS = 10


def _kit():
    from monsoon_r1 import scoring, stats

    return scoring, stats


def kit_reference_climatology(arc: Archive, years) -> np.ndarray:
    """[366, 6, 32, 36] climatology exactly as the organisers build it (kit stats.climatology), from `years`."""
    _, stats = _kit()
    sel = arc.select_years(years[0], years[1])
    return stats.climatology(arc.data[sel], arc.dates[sel])


def _date(yyyymmdd: int) -> dt.date:
    v = int(yyyymmdd)
    return dt.date(v // 10000, v // 100 % 100, v % 100)


def window_clim(clim366: np.ndarray, w: Window) -> np.ndarray:
    _, stats = _kit()
    return np.stack([stats.clim_for(clim366, _date(d)) for d in w.target_dates])


def bootstrap_ci(values, n: int = 1000, seed: int = 0, alpha: float = 0.1) -> tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], "f8")
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _score_window(S, w: Window, out: np.ndarray, clim366: np.ndarray, leads: Sequence[int]) -> dict:
    li = [k - 1 for k in leads]
    row = {"name": w.name, "category": w.category, "date": int(w.date), "valid": S.validity(out, STEPS)}
    if row["valid"]:  # an invalid window scores 0, it is never skipped
        row.update(ss_pooled=0.0, ss_per_lead=0.0, csi_skill=0.0, blur_ratio=[float("nan")] * 6,
                   ss_persist_day4=float("nan"), ss_channels=[0.0] * 6)
        return row
    cref = window_clim(clim366, w)[li]
    pred, true = out[li], w.truth[li]
    persist = np.repeat(w.init[-1][None], len(li), axis=0)
    sk = S.skill_vs_best_ref(pred, true, persist, cref)
    per_lead = [float(np.nanmean(S.skill_vs_best_ref(pred[k:k + 1], true[k:k + 1], persist[k:k + 1], cref[k:k + 1])["ss"]))
                for k in range(len(li))]
    c_m, c_p, c_c = S.csi(pred[:, 1], true[:, 1]), S.csi(persist[:, 1], true[:, 1]), S.csi(cref[:, 1], true[:, 1])
    r_m = S.rmse_lat(out[3:4], w.truth[3:4])
    r_p = S.rmse_lat(w.init[-1][None], w.truth[3:4])
    row.update(
        ss_pooled=float(np.nanmean(sk["ss"])),
        ss_per_lead=float(np.mean(per_lead)),
        ss_by_lead=per_lead,
        ss_channels=[float(x) for x in sk["ss"]],
        rmse=[float(x) for x in sk["rmse"]],
        csi=[c_m, c_p, c_c],
        csi_skill=S.csi_skill(c_m, c_p, c_c),
        blur_ratio=[float(x) for x in S.variance_ratio(out[7], w.truth[7])],
        ss_persist_day4=float(np.nanmean(1 - r_m / r_p)),
    )
    return row


def _shock_block(S, twin, w: Window, base: np.ndarray, std: np.ndarray) -> dict:
    zeros = np.zeros_like(w.init[-1])
    null = np.asarray(twin.simulate(w.init, w.doy_sincos, STEPS, zeros), "f4")
    null_ok = S.null_consistent(base, null, std)
    checks, max_z = {}, {}
    for name, box in SHOCKS:
        sh = np.asarray(twin.simulate(w.init, w.doy_sincos, STEPS, S.make_shock(name, w.init[-1], std)), "f4")
        checks[name] = S.causality_checks(base, sh, box, std)
        max_z[name] = float(np.abs((sh - base) / std[None, :, None, None]).max())
    pts = S.causality_points(list(checks.values()), null_ok)
    return {"window": w.name, "null_ok": bool(null_ok), "checks": checks, "max_abs_z": max_z, "points": pts}


def evaluate(twin, windows: list[Window], clim366: np.ndarray, std, shock_windows: Optional[Sequence[int]] = None,
             leads: Sequence[int] = LEADS) -> dict:
    S, _ = _kit()
    std = np.asarray(std, "f4")
    shock_idx = range(len(windows)) if shock_windows is None else shock_windows
    rows, outs, times = [], [], []
    for w in windows:
        t0 = time.perf_counter()
        out = np.asarray(twin.simulate(w.init, w.doy_sincos, STEPS, None), "f4")
        times.append((time.perf_counter() - t0) * 1000.0)
        outs.append(out)
        rows.append(_score_window(S, w, out, clim366, leads))

    ss_pooled = [r["ss_pooled"] for r in rows]
    ss_lead = [r["ss_per_lead"] for r in rows]
    csi_sk = [r["csi_skill"] for r in rows]
    ratios = np.array([r["blur_ratio"] for r in rows], "f8")
    shocks = [_shock_block(S, twin, windows[i], outs[i], std) for i in shock_idx]
    caus = [s["points"] for s in shocks]
    rep = {
        "twin": getattr(twin, "name", type(twin).__name__),
        "n_windows": len(windows),
        "windows": rows,
        "forecast_pooled": S.forecast_points(ss_pooled, csi_sk),
        "forecast_per_lead": S.forecast_points(ss_lead, csi_sk),
        "blur_pts": S.anti_blur_points(ratios) if len(rows) else 0.0,
        "blur_ratio_mean": np.nanmean(ratios, axis=0).tolist() if len(rows) else [],
        "ss_channels_mean": np.nanmean(np.array([r["ss_channels"] for r in rows]), axis=0).tolist() if rows else [],
        "shocks": shocks,
        "causality_pts_mean": float(np.mean(caus)) if caus else float("nan"),
        "causality_pts_min": float(np.min(caus)) if caus else float("nan"),
        "ci90": {"ss_pooled": bootstrap_ci(ss_pooled), "ss_per_lead": bootstrap_ci(ss_lead), "csi_skill": bootstrap_ci(csi_sk)},
        "latency_ms": {"mean": float(np.mean(times)) if times else 0.0, "max": float(np.max(times)) if times else 0.0},
    }
    p4 = [r["ss_persist_day4"] for r in rows if np.isfinite(r.get("ss_persist_day4", np.nan))]
    rep["hard_gate"] = {
        "valid_all": all(not r["valid"] for r in rows),
        "beats_persistence_day4": bool(p4 and np.mean(p4) > 0),
        "ss_vs_persistence_day4": float(np.mean(p4)) if p4 else float("nan"),
        "frac_windows_beating_persistence_day4": float(np.mean([x > 0 for x in p4])) if p4 else float("nan"),
        "shock_response_ok": any(c["nonzero"] and c["localized"] for s in shocks for c in s["checks"].values()),
    }
    caus_mean = 0.0 if not caus else rep["causality_pts_mean"]
    for key in ("pooled", "per_lead"):
        f = rep[f"forecast_{key}"]
        rep[f"auto_points_{key}"] = float(f["points"] + rep["blur_pts"] + caus_mean)
    return rep


def to_jsonable(obj):
    """Strict-JSON copy: numpy scalars to Python, NaN/Inf to None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _f(x, nd=3) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def format_report(rep: dict) -> str:
    fp, fl = rep["forecast_pooled"], rep["forecast_per_lead"]
    ch = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
    lines = [
        f"twin: {rep['twin']}   windows: {rep['n_windows']}   latency mean/max: "
        f"{rep['latency_ms']['mean']:.1f}/{rep['latency_ms']['max']:.1f} ms",
        "",
        "                       pooled-over-leads      per-lead-average",
        f"  RMSE skill (mean SS)  {_f(fp['mean_ss']):>8}  ({fp['rmse_pts']:5.1f}/30)   {_f(fl['mean_ss']):>8}  ({fl['rmse_pts']:5.1f}/30)",
        f"  CSI skill             {_f(fp['mean_csi_skill']):>8}  ({fp['csi_pts']:5.1f}/15)",
        f"  90% CI SS pooled      [{_f(rep['ci90']['ss_pooled'][0])}, {_f(rep['ci90']['ss_pooled'][1])}]"
        f"   per-lead [{_f(rep['ci90']['ss_per_lead'][0])}, {_f(rep['ci90']['ss_per_lead'][1])}]",
        f"  anti-blur             {rep['blur_pts']:5.1f}/10   day-8 variance ratio "
        + " ".join(f"{c}={_f(v, 2)}" for c, v in zip(ch, rep["blur_ratio_mean"])),
        f"  skill by channel      " + " ".join(f"{c}={_f(v, 3)}" for c, v in zip(ch, rep["ss_channels_mean"])),
        f"  causality (shocks)    mean {_f(rep['causality_pts_mean'], 2)}/15   min {_f(rep['causality_pts_min'], 2)}/15",
    ]
    for s in rep["shocks"][:12]:
        parts = []
        for name, c in s["checks"].items():
            flags = "".join(k[0].upper() if c[k] else "." for k in ("nonzero", "localized", "propagates", "stable"))
            parts.append(f"{name}:{flags} near={_f(c.get('near_frac_day1'), 2)} far={_f(c.get('far_frac_max'), 3)} "
                         f"maxz={_f(s['max_abs_z'][name], 2)}")
        lines.append(f"    {s['window']:<34} null={'ok' if s['null_ok'] else 'FAIL'}  " + "  ".join(parts))
    g = rep["hard_gate"]
    lines += [
        f"  hard gate             valid={g['valid_all']}  beats_persistence_d4={g['beats_persistence_day4']} "
        f"(SS_p4={_f(g['ss_vs_persistence_day4'])}, {_f(g['frac_windows_beating_persistence_day4'], 2)} of windows)  "
        f"shock_ok={g['shock_response_ok']}",
        f"  projected auto points (forecast+blur+causality, max 70): pooled {rep['auto_points_pooled']:.1f}   "
        f"per-lead {rep['auto_points_per_lead']:.1f}",
    ]
    return "\n".join(lines)
