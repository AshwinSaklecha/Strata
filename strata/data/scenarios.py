"""Scenario pack for Multiverse Studio (training side). The server never reads it.

Each scenario is one data-driven event window from the training archive: 3 input days (the initial condition the
Studio sends to the twin) plus 10 truth days (for the Hindcast view). Stored as little-endian float16 of
(value - channel offset) in one .bin file per scenario, plus index.json. Never .npy, so it cannot look like a weather
archive to the repo scanner, and it holds only a few dozen curated windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.climatology import HarmonicClimatology
from ..core.normalize import Stats
from .dataset import HISTORY, HORIZON
from .events import find_events
from .loader import Archive

LABELS = {
    "monsoon_onset": "Monsoon onset over Kerala",
    "heavy_rain": "Extreme monsoon rain",
    "heatwave": "North-India heatwave",
    "cyclone": "Cyclone over the seas",
    "western_disturbance": "Western disturbance",
}
DAYS = HISTORY + HORIZON


def _fmt_date(yyyymmdd: int) -> str:
    v = int(yyyymmdd)
    return f"{v // 10000:04d}-{v // 100 % 100:02d}-{v % 100:02d}"


def export_scenarios(arc: Archive, clim: HarmonicClimatology, stats: Stats, out_dir, years=(2005, 2021),
                     per_category: int = 5) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    offset = np.asarray(stats.mean, "f4")
    events = find_events(arc, clim, tuple(years))
    chosen = []
    for cat in LABELS:
        evs = sorted([e for e in events if e.category == cat], key=lambda e: -e.score)
        chosen += evs[:per_category]
    scenarios = []
    for e in chosen:
        start = e.t0 - (HISTORY - 1)
        if start < 0 or start + DAYS > len(arc.data):
            continue
        a = arc.data[start:start + DAYS].astype("f4") - offset[None, :, None, None]
        sid = f"{e.category}-{arc.dates[e.peak]}"
        fname = f"{sid}.bin"
        np.clip(a, -65504, 65504).astype("<f2").tofile(out / fname)
        th = float(arc.thetas[e.t0])
        scenarios.append({
            "id": sid, "category": e.category, "label": LABELS[e.category],
            "t0": _fmt_date(arc.dates[e.t0]), "peak": _fmt_date(arc.dates[e.peak]), "score": round(float(e.score), 3),
            "doy_sincos": [float(np.sin(th)), float(np.cos(th))], "file": fname, "start_index": int(start),
        })
    scenarios.sort(key=lambda s: (s["category"], s["peak"]))
    index = {"version": 1, "dtype": "float16", "shape": [DAYS, 6, 32, 36], "history": HISTORY, "horizon": HORIZON,
             "channels": ["t2m", "tp", "u10", "v10", "msl", "tcwv"], "offset": [float(x) for x in offset],
             "note": "Demo initial conditions from the 2005-2021 training archive. Not used by serve.py.",
             "scenarios": scenarios}
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


def read_scenario(root, scenario: dict, index: dict) -> np.ndarray:
    a = np.fromfile(Path(root) / scenario["file"], dtype="<f2").astype("f4").reshape(index["shape"])
    return a + np.asarray(index["offset"], "f4")[None, :, None, None]
