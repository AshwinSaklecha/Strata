"""Request parsing and validation for the simulate contract. Pure functions; HTTP lives in strata.api.

Wire format: nested JSON lists of floats (canonical) or {"b64": ..., "shape": [...]} little-endian float32 (tolerated).
Malformed input raises ContractError, which the API maps to HTTP 422; the server never crashes on bad input.
"""
from __future__ import annotations

import base64
import binascii
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .grid import NC, NLAT, NLON, T_IN

MAX_STEPS = 60
MAX_ELEMENTS = 20_000_000
INIT_SHAPE = (T_IN, NC, NLAT, NLON)
PERT_SHAPE = (NC, NLAT, NLON)


class ContractError(ValueError):
    """The request does not follow the contract (maps to HTTP 422)."""


@dataclass(frozen=True)
class SimulateRequest:
    init_states: np.ndarray            # [3, 6, 32, 36] float32, physical units, oldest first
    doy_sincos: np.ndarray             # [2] float64, for the LAST input day
    steps: int
    perturbation: Optional[np.ndarray]  # [6, 32, 36] float32 delta for init_states[-1], or None


def decode_array(x: Any, expect_shape=None) -> np.ndarray:
    if isinstance(x, dict):
        if "b64" not in x or "shape" not in x:
            raise ContractError("array dict needs 'b64' and 'shape'")
        try:
            shape = tuple(int(s) for s in x["shape"])
        except (TypeError, ValueError):
            raise ContractError("bad 'shape'") from None
        if any(s < 0 for s in shape) or int(np.prod(shape)) > MAX_ELEMENTS:
            raise ContractError("array too large")
        try:
            raw = base64.b64decode(x["b64"], validate=True)
        except (binascii.Error, ValueError, TypeError):
            raise ContractError("bad base64") from None
        if len(raw) != int(np.prod(shape)) * 4:
            raise ContractError("b64 length does not match shape")
        a = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    else:
        try:
            a = np.asarray(x, dtype=np.float32)
        except (TypeError, ValueError):
            raise ContractError("array must be a nested list of numbers") from None
    if expect_shape is not None and a.shape != tuple(expect_shape):
        raise ContractError(f"shape {a.shape} != expected {tuple(expect_shape)}")
    return a


def _steps(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ContractError("steps must be an integer")
    if isinstance(v, float) and (not math.isfinite(v) or v != int(v)):
        raise ContractError("steps must be an integer")
    s = int(v)
    if not 1 <= s <= MAX_STEPS:
        raise ContractError(f"steps must be in [1, {MAX_STEPS}]")
    return s


def _doy(v: Any) -> np.ndarray:
    try:
        d = np.asarray(v, dtype="f8")
    except (TypeError, ValueError):
        raise ContractError("doy_sincos must be [sin, cos]") from None
    if d.shape != (2,) or not np.isfinite(d).all() or float(np.hypot(*d)) < 1e-6:
        raise ContractError("doy_sincos must be two finite numbers, not both zero")
    return d


def parse_simulate(body: Any) -> SimulateRequest:
    if not isinstance(body, dict):
        raise ContractError("body must be a JSON object")
    for key in ("init_states", "doy_sincos", "steps"):
        if key not in body:
            raise ContractError(f"missing '{key}'")
    init = decode_array(body["init_states"], INIT_SHAPE)
    pert_raw = body.get("perturbation")
    pert = None if pert_raw is None else decode_array(pert_raw, PERT_SHAPE)
    return SimulateRequest(init_states=init, doy_sincos=_doy(body["doy_sincos"]), steps=_steps(body["steps"]), perturbation=pert)


def encode_rollout(a: np.ndarray, decimals: int = 4) -> list:
    """Canonical wire form: plain nested lists, rounded to keep the payload near 1 MB."""
    return np.round(np.asarray(a, dtype="f8"), decimals).tolist()
