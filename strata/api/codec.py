"""Array wire formats for the engine API (/v1). The organiser contract always uses plain lists (see core.contract).

  "list"    nested JSON lists, rounded to 4 decimals
  "b64"     {"b64", "shape", "dtype": "float32"}: little-endian float32, exact
  "b64f16"  {"b64", "shape", "dtype": "float16", "offset", "channel_axis"}: half the bytes, for rendering.
            msl (~1e5 Pa) does not fit float16, so state arrays send value - offset[channel] (the stats mean) and
            the client adds it back. Values beyond the float16 range are clipped, never sent as Inf.
"""
from __future__ import annotations

import base64
from typing import Optional

import numpy as np

FORMATS = ("list", "b64", "b64f16")
F16_MAX = 65504.0


def encode_array(a: np.ndarray, fmt: str, channel_offset: Optional[np.ndarray] = None, decimals: int = 4):
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    a = np.asarray(a, np.float32)
    if fmt == "list":
        return np.round(a.astype("f8"), decimals).tolist()
    if fmt == "b64":
        raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        return {"b64": base64.b64encode(raw).decode("ascii"), "shape": list(a.shape), "dtype": "float32"}
    offset = None
    if channel_offset is not None and a.ndim >= 3 and a.shape[-3] == len(channel_offset):
        offset = np.asarray(channel_offset, np.float32)
        a = a - offset.reshape((-1, 1, 1))
    h = np.clip(a, -F16_MAX, F16_MAX).astype("<f2")
    return {"b64": base64.b64encode(np.ascontiguousarray(h).tobytes()).decode("ascii"), "shape": list(a.shape),
            "dtype": "float16", "offset": None if offset is None else [float(x) for x in offset],
            "channel_axis": -3}
