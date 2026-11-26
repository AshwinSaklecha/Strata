"""Engine API for Multiverse Studio (/v1/*), on the same TwinRuntime as the organiser contract.

  GET  /v1/meta          grid, channels, static geography, model card, shock presets, limits
  POST /v1/climatology   harmonic climatology for the last input day and each forecast day
  POST /v1/simulate      one universe from a Shock Spec (or raw perturbation), optional P(heavy rain)
  POST /v1/multiverse    a base plus N branches in one batched rollout, with diffs, a Causality Certificate and
                         Impact Lens deltas each
  POST /v1/impact        Impact Lens (heat, kharif, wind, flood) for a rollout or a fresh simulation
  POST /v1/sensitivity   Adjoint Lab: dJ/dx0 for a regional target (plus the backward influence cone)
  POST /v1/inverse       Adjoint Lab: design the smallest smooth shock that moves a target to a goal
                         (both need the neural core: 409 when the statistical fallback is live)

Malformed input returns 422 with {"error"}, never a crash; responses never contain NaN or Inf.
"""
from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import Response

from ..core.calendar import angle_from_sincos, lead_angles
from ..core.contract import INIT_SHAPE, MAX_STEPS, PERT_SHAPE, ContractError, _doy, _steps, decode_array
from ..core.grid import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, CHANNELS, LAT, LON, UNITS
from ..engine.adjoint import AdjointLab, AdjointUnavailable
from ..engine.diagnostics import causality_certificate
from ..engine.ensemble import MAX_MEMBERS, BMatrix, Ensemble
from ..engine.shocks import build_shock
from ..engine.twin import TwinRuntime
from ..impact import LENSES, Geography, compute_impacts, impact_delta
from .codec import FORMATS, encode_array

MAX_BRANCHES = 8
CHANNEL_INFO = {
    "t2m": ("2 m temperature", "thermal"),
    "tp": ("Total precipitation", "rain"),
    "u10": ("10 m zonal wind", "diverging"),
    "v10": ("10 m meridional wind", "diverging"),
    "msl": ("Mean sea-level pressure", "pressure"),
    "tcwv": ("Total column water vapour", "moisture"),
}
PRESETS = [
    {"id": "warm_ocean", "label": "Warm Bay of Bengal", "official": True, "box": list(BOX_BAY_OF_BENGAL),
     "description": "+3 K 2 m temperature and +15% water vapour over the Bay of Bengal (grader shock)",
     "spec": {"preset": "warm_ocean"}},
    {"id": "monsoon_stall", "label": "Monsoon stall", "official": True, "box": list(BOX_ARABIAN_SEA),
     "description": "-40% surface wind over the Arabian Sea (grader shock)", "spec": {"preset": "monsoon_stall"}},
    {"id": "heat_dome", "label": "North-India heat dome", "official": False,
     "description": "+4 K over the Indo-Gangetic plain with slightly drier air",
     "spec": {"components": [
         {"shape": "gaussian", "lat": 27.0, "lon": 79.0, "radius_deg": 3.5, "channel": "t2m", "op": "add", "amount": 4.0},
         {"shape": "gaussian", "lat": 27.0, "lon": 79.0, "radius_deg": 3.5, "channel": "tcwv", "op": "scale", "amount": -0.1}]}},
    {"id": "moisture_surge", "label": "Arabian Sea moisture surge", "official": False,
     "description": "+20% water vapour and stronger westerlies off the west coast",
     "spec": {"components": [
         {"shape": "gaussian", "lat": 15.0, "lon": 70.0, "radius_deg": 3.0, "channel": "tcwv", "op": "scale", "amount": 0.2},
         {"shape": "gaussian", "lat": 15.0, "lon": 70.0, "radius_deg": 3.0, "channel": "u10", "op": "add", "amount": 2.0}]}},
    {"id": "cyclone_seed", "label": "Cyclone seed", "official": False,
     "description": "A balanced cyclonic vortex (15 m/s winds, its pressure low and a moist core) in the Bay of Bengal",
     "spec": {"components": [{"shape": "vortex", "lat": 14.0, "lon": 88.0, "radius_deg": 2.0, "amount": 15.0}]}},
    {"id": "dry_intrusion", "label": "Dry-air intrusion", "official": False,
     "description": "-25% water vapour over central India",
     "spec": {"components": [
         {"shape": "gaussian", "lat": 21.0, "lon": 78.0, "radius_deg": 3.0, "channel": "tcwv", "op": "scale", "amount": -0.25}]}},
]


def _json(payload: dict, status: int = 200) -> Response:
    return Response(content=json.dumps(_clean(payload), allow_nan=False, separators=(",", ":")), status_code=status,
                    media_type="application/json")


def _clean(o: Any):
    """Strict-JSON copy: numpy scalars to Python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def _err(msg: str, status: int = 422) -> Response:
    return _json({"error": msg}, status)


async def _body(request: Request) -> dict:
    try:
        body = json.loads(await request.body())
    except (ValueError, UnicodeDecodeError):
        raise ContractError("body is not valid JSON") from None
    if not isinstance(body, dict):
        raise ContractError("body must be a JSON object")
    return body


def _fmt(body: dict) -> str:
    fmt = body.get("format", "b64")
    if fmt not in FORMATS:
        raise ContractError(f"format must be one of {FORMATS}")
    return fmt


def _state_inputs(body: dict):
    for key in ("init_states", "doy_sincos", "steps"):
        if key not in body:
            raise ContractError(f"missing '{key}'")
    return decode_array(body["init_states"], INIT_SHAPE), _doy(body["doy_sincos"]), _steps(body["steps"])


def _perturbation(item: dict, last_state: np.ndarray) -> Optional[np.ndarray]:
    """A branch's delta from a Shock Spec ('shock') or a raw array ('perturbation'); None when neither is given."""
    if item.get("shock") is not None:
        try:
            return build_shock(item["shock"], last_state)
        except ValueError as e:
            raise ContractError(f"shock: {e}") from None
    if item.get("perturbation") is not None:
        return decode_array(item["perturbation"], PERT_SHAPE)
    return None


def _model_card(twin: TwinRuntime) -> dict:
    meta = dict(getattr(twin.core, "meta", {}) or {})
    card = {"name": twin.name, "kind": "neural" if meta else "statistical",
            "params": meta.get("params"), "receptive_field": meta.get("receptive_field"),
            "network_receptive_field": meta.get("network_receptive_field"),
            "train_years": meta.get("train_years"), "best_val": meta.get("best_val"),
            "calibrated_rain": bool(twin.calibration.active)}
    return card


def _lenses(body: dict) -> tuple:
    lenses = body.get("lenses") or list(LENSES)
    if not isinstance(lenses, list) or set(lenses) - set(LENSES):
        raise ContractError(f"lenses must be a subset of {list(LENSES)}")
    return tuple(lenses)


def register_v1(app: FastAPI, twin: TwinRuntime, lock: threading.Lock) -> None:
    stats = twin.artifacts.stats
    mean = np.asarray(stats.mean, np.float32)
    geo = Geography(twin.artifacts.static)

    def enc_state(a, fmt):
        return encode_array(a, fmt, channel_offset=mean)

    def impacts(roll: np.ndarray, theta0: float, lenses=LENSES) -> dict:
        clim = twin.climatology(lead_angles(theta0, roll.shape[0]))
        return compute_impacts(roll, clim, theta0, twin.artifacts.static, lenses=lenses, geo=geo)

    @app.get("/v1/meta")
    def meta():
        st = twin.artifacts.static
        return _json({
            "grid": {"lat": LAT.tolist(), "lon": LON.tolist(), "resolution_deg": 1.0},
            "channels": [{"name": n, "unit": u, "long_name": CHANNEL_INFO[n][0], "cmap": CHANNEL_INFO[n][1],
                          "mean": float(stats.mean[i]), "std": float(stats.std[i])}
                         for i, (n, u) in enumerate(zip(CHANNELS, UNITS))],
            "static": {"land_sea_mask": np.round(st[0], 3).tolist(), "orography_m": np.round(st[1], 1).tolist()},
            "model": _model_card(twin),
            "presets": PRESETS,
            "limits": {"max_steps": MAX_STEPS, "max_branches": MAX_BRANCHES},
            "formats": list(FORMATS),
        })

    @app.post("/v1/climatology")
    async def climatology(request: Request):
        try:
            body = await _body(request)
            fmt = _fmt(body)
            theta0 = angle_from_sincos(_doy(body.get("doy_sincos")))
            steps = _steps(body.get("steps", 10))
        except ContractError as e:
            return _err(str(e))
        thetas = np.concatenate([[theta0], lead_angles(theta0, steps)])
        return _json({"climatology": enc_state(twin.climatology(thetas), fmt), "days": steps + 1})

    @app.post("/v1/simulate")
    async def simulate_v1(request: Request):
        t0 = time.perf_counter()
        try:
            body = await _body(request)
            fmt = _fmt(body)
            init, doy, steps = _state_inputs(body)
            pert = _perturbation(body, init[-1])
            want = set(body.get("return") or ["rollout", "p_heavy"])
        except ContractError as e:
            return _err(str(e))
        with lock:
            out = twin.simulate(init, doy, steps, pert)
            p = twin.last_p_heavy
        res: dict = {"model_name": twin.name}
        if "rollout" in want:
            res["rollout"] = enc_state(out, fmt)
        if "p_heavy" in want:
            res["p_heavy"] = None if p is None else encode_array(p, fmt)
        if "perturbation" in want:
            res["perturbation"] = encode_array(np.zeros(PERT_SHAPE, np.float32) if pert is None else pert, fmt)
        res["inference_ms"] = (time.perf_counter() - t0) * 1000.0
        return _json(res)

    @app.post("/v1/multiverse")
    async def multiverse(request: Request):
        t0 = time.perf_counter()
        try:
            body = await _body(request)
            fmt = _fmt(body)
            init, doy, steps = _state_inputs(body)
            branches = body.get("branches")
            if not isinstance(branches, list) or not branches:
                raise ContractError("'branches' must be a non-empty list")
            if len(branches) > MAX_BRANCHES:
                raise ContractError(f"at most {MAX_BRANCHES} branches")
            ids, perts = [], []
            for i, b in enumerate(branches):
                if not isinstance(b, dict):
                    raise ContractError("each branch must be an object")
                ids.append(str(b.get("id", f"branch-{i + 1}")))
                p = _perturbation(b, init[-1])
                perts.append(np.zeros(PERT_SHAPE, np.float32) if p is None else p)
            want = set(body.get("return") or ["rollout", "diff", "causality", "p_heavy"])
        except ContractError as e:
            return _err(str(e))
        with lock:
            outs, ps = twin.simulate_many(init, doy, steps, [None] + perts)
            raw_sigma = list(twin.last_raw_max_sigma) if isinstance(twin.last_raw_max_sigma, list) else [0.0] * len(outs)
        base = outs[0]
        std = np.asarray(stats.std, np.float32)
        theta0 = angle_from_sincos(doy)
        res: dict = {"model_name": twin.name, "base": {"rollout": enc_state(base, fmt)}}
        if "p_heavy" in want and ps is not None:
            res["base"]["p_heavy"] = encode_array(ps[0], fmt)
        base_imp = impacts(base, theta0)["summary"] if "impact" in want else None
        if base_imp is not None:
            res["base"]["impact"] = base_imp
        out_branches = []
        for j, (bid, pert) in enumerate(zip(ids, perts), start=1):
            br: dict = {"id": bid, "perturbation_max_sigma": float(np.abs(pert / std[:, None, None]).max()),
                        "raw_response_max_sigma": float(raw_sigma[j])}
            diff = outs[j] - base
            if "rollout" in want:
                br["rollout"] = enc_state(outs[j], fmt)
            if "diff" in want:
                br["diff"] = encode_array(diff, fmt)
            if "p_heavy" in want and ps is not None:
                br["p_heavy"] = encode_array(ps[j], fmt)
            if "causality" in want:
                region = np.abs(pert).max(axis=0) > 0
                br["causality"] = causality_certificate(base, outs[j], region, std)
            if base_imp is not None:
                br["impact"] = impacts(outs[j], theta0)["summary"]
                br["impact_delta"] = impact_delta(base_imp, br["impact"])
            out_branches.append(br)
        res["branches"] = out_branches
        res["inference_ms"] = (time.perf_counter() - t0) * 1000.0
        return _json(res)

    @app.post("/v1/impact")
    async def impact(request: Request):
        try:
            body = await _body(request)
            fmt = _fmt(body)
            lenses = _lenses(body)
            if body.get("rollout") is not None:
                theta0 = angle_from_sincos(_doy(body.get("doy_sincos")))
                roll = decode_array(body["rollout"])
                if roll.ndim != 4 or roll.shape[1:] != PERT_SHAPE or not 1 <= roll.shape[0] <= MAX_STEPS:
                    raise ContractError(f"rollout must be [steps<={MAX_STEPS}, 6, 32, 36]")
                if not np.isfinite(roll).all():
                    raise ContractError("rollout must be finite")
            else:
                init, doy, steps = _state_inputs(body)
                pert = _perturbation(body, init[-1])
                theta0 = angle_from_sincos(doy)
                with lock:
                    roll = twin.simulate(init, doy, steps, pert)
        except ContractError as e:
            return _err(str(e))
        res = impacts(roll, theta0, lenses)
        return _json({"summary": res["summary"], "maps": {k: encode_array(v, fmt) for k, v in res["maps"].items()}})

    bmat = BMatrix.load(twin.artifacts.root / "bmatrix.npz")
    ens = Ensemble(twin, bmat) if bmat is not None else None

    @app.post("/v1/ensemble")
    async def ensemble(request: Request):
        if ens is None:
            return _err("no ensemble B-matrix shipped (artifacts/bmatrix.npz)", 409)
        t0 = time.perf_counter()
        try:
            body = await _body(request)
            fmt = _fmt(body)
            init, doy, steps = _state_inputs(body)
            members = body.get("members", 16)
            if isinstance(members, bool) or not isinstance(members, int) or not 1 <= members <= MAX_MEMBERS:
                raise ContractError(f"members must be an integer in [1, {MAX_MEMBERS}]")
            seed = body.get("seed", 0)
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ContractError("seed must be an integer")
            pert = _perturbation(body, init[-1])
        except ContractError as e:
            return _err(str(e))
        with lock:
            res = ens.run(init, doy, steps, members=members, seed=seed, perturbation=pert)
        out = {k: enc_state(res[k], fmt) for k in ("mean", "std", "p10", "p50", "p90")}
        out["std"] = encode_array(res["std"], fmt)
        out.update(p_heavy_rain=encode_array(res["p_heavy_rain"], fmt), members=res["members"], gamma=res["gamma"],
                   inference_ms=(time.perf_counter() - t0) * 1000.0)
        return _json(out)

    try:
        lab: Optional[AdjointLab] = AdjointLab(twin)
    except AdjointUnavailable:
        lab = None

    async def _adjoint_inputs(request: Request):
        body = await _body(request)
        fmt = _fmt(body)
        if "init_states" not in body or "doy_sincos" not in body:
            raise ContractError("missing 'init_states' or 'doy_sincos'")
        return body, fmt, decode_array(body["init_states"], INIT_SHAPE), _doy(body["doy_sincos"])

    @app.post("/v1/sensitivity")
    async def sensitivity(request: Request):
        if lab is None:
            return _err("the adjoint needs the neural core (statistical fallback is live)", 409)
        t0 = time.perf_counter()
        try:
            body, fmt, init, doy = await _adjoint_inputs(request)
            with lock:
                res = lab.sensitivity(init, doy, body.get("target"), cone=bool(body.get("cone", False)))
        except (ContractError, ValueError) as e:
            return _err(str(e))
        out = {"J": res["J"], "channel": res["channel"], "day": res["day"],
               "sensitivity": encode_array(res["sensitivity"], fmt)}
        if "cone" in res:
            out["cone"] = [encode_array(m, fmt) for m in res["cone"]]
        out["inference_ms"] = (time.perf_counter() - t0) * 1000.0
        return _json(out)

    @app.post("/v1/inverse")
    async def inverse(request: Request):
        if lab is None:
            return _err("the adjoint needs the neural core (statistical fallback is live)", 409)
        t0 = time.perf_counter()
        try:
            body, fmt, init, doy = await _adjoint_inputs(request)
            with lock:
                res = lab.inverse(init, doy, body.get("target"), body.get("goal"), body.get("control"),
                                  iterations=body.get("iterations", 30))
        except (ContractError, ValueError, TypeError) as e:
            return _err(str(e))
        res["perturbation"] = encode_array(res["perturbation"], fmt)
        res["inference_ms"] = (time.perf_counter() - t0) * 1000.0
        return _json(res)
