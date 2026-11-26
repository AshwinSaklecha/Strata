"""strata.data.scenarios: the Studio's scenario pack (training-period events, float16 binary + JSON index)."""
from __future__ import annotations

import json

import numpy as np

from strata.core.climatology import HarmonicClimatology
from strata.core.normalize import Stats

from .conftest import STATS_PATH
from .synthetic import synthetic_archive


def test_export_and_read_back(tmp_path):
    from strata.data.scenarios import export_scenarios, read_scenario

    arc = synthetic_archive()
    clim = HarmonicClimatology.fit(arc.data, arc.thetas, n_harmonics=2)
    stats = Stats.from_json(STATS_PATH)
    idx = export_scenarios(arc, clim, stats, tmp_path, years=(2001, 2003), per_category=2)
    js = json.loads((tmp_path / "index.json").read_text())
    assert js == idx and js["dtype"] == "float16" and js["shape"] == [13, 6, 32, 36]
    assert 1 <= len(js["scenarios"]) <= 10
    assert not list(tmp_path.rglob("*.npy")) and not list(tmp_path.rglob("*.npz"))
    cats = {s["category"] for s in js["scenarios"]}
    assert "heavy_rain" in cats and "cyclone" in cats
    for s in js["scenarios"]:
        a = read_scenario(tmp_path, s, js)
        start = s["start_index"]
        truth = arc.data[start:start + 13]
        assert a.shape == (13, 6, 32, 36)
        assert np.abs(a[:, 0] - truth[:, 0]).max() < 0.05          # K
        assert np.abs(a[:, 4] - truth[:, 4]).max() < 4.0           # Pa, thanks to the per-channel offset
        assert abs(np.hypot(*s["doy_sincos"]) - 1) < 1e-6 and s["label"] and s["t0"]
        assert (tmp_path / s["file"]).stat().st_size == 13 * 6 * 32 * 36 * 2
