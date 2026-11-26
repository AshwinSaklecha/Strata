"""Real-data evaluation gates (marker `eval`): need data/india_climate_train.nc and the kit; skip cleanly otherwise."""
from __future__ import annotations

import numpy as np
import pytest

from .conftest import DATA_PATH

pytestmark = [pytest.mark.eval, pytest.mark.skipif(not DATA_PATH.is_file(), reason="dataset not in data/")]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    pytest.importorskip("monsoon_r1")
    from strata.core.climatology import HarmonicClimatology
    from strata.core.normalize import Stats
    from strata.data.baselines import fit_damping
    from strata.data.dataset import SPLITS, make_window
    from strata.data.events import find_events
    from strata.data.loader import load_archive
    from strata.engine.artifacts import write_artifacts
    from strata.engine.twin import load_twin
    from strata.eval import grader as GR

    from .conftest import STATS_PATH

    arc = load_archive(DATA_PATH)
    tr = SPLITS["train"]
    sel = arc.select_years(*tr)
    clim = HarmonicClimatology.fit(arc.data[sel], arc.thetas[sel], n_harmonics=6)
    anom = (arc.data[sel] - clim(arc.thetas[sel])).astype("f4")
    art = tmp_path_factory.mktemp("dev_artifacts")
    write_artifacts(art, stats=Stats.from_json(STATS_PATH), clim=clim, static=arc.static,
                    damping={"kappa": 0.1, "r": fit_damping(anom, 0.1, 15)})
    events = find_events(arc, clim, SPLITS["test"])
    windows = [make_window(arc, e.t0 - 2, name=e.name, category=e.category) for e in events]
    clim366 = GR.kit_reference_climatology(arc, (2005, 2019))
    rep = GR.evaluate(load_twin(art), windows, clim366, Stats.from_json(STATS_PATH).std)
    return events, rep


def test_event_finder_covers_every_category_each_test_year(setup):
    events, _ = setup
    assert len(events) == 10
    assert {e.category for e in events} == {"monsoon_onset", "heavy_rain", "heatwave", "cyclone", "western_disturbance"}


def test_statistical_twin_clears_the_hard_gate(setup):
    _, rep = setup
    g = rep["hard_gate"]
    assert g["valid_all"] and g["beats_persistence_day4"] and g["shock_response_ok"]
    assert all(s["null_ok"] for s in rep["shocks"])


def test_baseline_projection_is_in_the_expected_band(setup):
    """Regression guard for the replica itself: the documented baseline is about 15/30 pooled RMSE points."""
    _, rep = setup
    assert 0.03 < rep["forecast_pooled"]["mean_ss"] < 0.10
    assert np.isfinite(rep["causality_pts_mean"]) and rep["causality_pts_mean"] >= 7.5
