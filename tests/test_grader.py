"""strata.eval.grader: local Stage-1 replica scored with the organiser's own scoring module."""
from __future__ import annotations

import json

import numpy as np
import pytest

from strata.core.climatology import HarmonicClimatology
from strata.data import dataset as DS
from strata.eval import grader as GR

from .synthetic import synthetic_archive

pytest.importorskip("monsoon_r1")


@pytest.fixture(scope="module")
def arc():
    return synthetic_archive()


@pytest.fixture(scope="module")
def clim366(arc):
    return GR.kit_reference_climatology(arc, (2001, 2003))


@pytest.fixture(scope="module")
def windows(arc):
    starts = DS.window_starts(arc, 2002, 2002)
    return [DS.make_window(arc, int(s), name=f"w{i}", category="random") for i, s in enumerate(starts[::60])]


class OracleTwin:
    """Returns the truth (plus the perturbation on day 1, decaying), so skill must come out perfect."""

    name = "oracle"

    def __init__(self, windows):
        self.truth = {w.init.tobytes(): w.truth for w in windows}

    def simulate(self, init, doy_sincos, steps, perturbation=None):
        base = self.truth[np.asarray(init, "f4").tobytes()][:steps].copy()
        if perturbation is not None:
            for k in range(steps):
                base[k] += np.asarray(perturbation) * 0.5 ** (k + 1)
        return base


class PersistenceTwin:
    name = "persistence"

    def simulate(self, init, doy_sincos, steps, perturbation=None):
        last = np.asarray(init[-1], "f4") + (0 if perturbation is None else perturbation)
        return np.repeat(last[None], steps, axis=0)


def test_kit_climatology_shape(clim366):
    assert clim366.shape == (366, 6, 32, 36)


def test_oracle_scores_perfect_forecast(windows, clim366, std):
    rep = GR.evaluate(OracleTwin(windows), windows, clim366, std, shock_windows=[])
    assert rep["forecast_pooled"]["mean_ss"] == pytest.approx(1.0)
    assert rep["forecast_pooled"]["rmse_pts"] == pytest.approx(30.0)
    assert rep["forecast_per_lead"]["rmse_pts"] == pytest.approx(30.0)
    assert rep["blur_pts"] == pytest.approx(10.0)
    assert rep["hard_gate"]["valid_all"] and rep["hard_gate"]["beats_persistence_day4"]


def test_persistence_earns_no_skill(windows, clim366, std):
    rep = GR.evaluate(PersistenceTwin(), windows, clim366, std, shock_windows=[])
    assert rep["forecast_pooled"]["mean_ss"] <= 1e-6
    assert rep["forecast_pooled"]["rmse_pts"] == 0.0
    assert not rep["hard_gate"]["beats_persistence_day4"]


def test_pooled_skill_matches_manual_kit_computation(windows, clim366, std):
    from monsoon_r1 import scoring as S

    w = windows[1]
    twin = PersistenceTwin()
    rep = GR.evaluate(twin, [w], clim366, std, shock_windows=[])
    out = twin.simulate(w.init, w.doy_sincos, 10)
    li = [0, 3, 7]
    clim = GR.window_clim(clim366, w)[li]
    persist = np.repeat(w.init[-1][None], 3, axis=0)
    manual = float(np.nanmean(S.skill_vs_best_ref(out[li], w.truth[li], persist, clim)["ss"]))
    assert rep["windows"][0]["ss_pooled"] == pytest.approx(manual)


def test_shock_checks_and_null(windows, clim366, std, twin):
    rep = GR.evaluate(twin, windows[:2], clim366, std, shock_windows=[0])
    sh = rep["shocks"][0]
    assert sh["null_ok"] is True
    assert set(sh["checks"]) == {"warm_ocean", "monsoon_stall"}
    assert sh["checks"]["warm_ocean"]["nonzero"] and sh["checks"]["warm_ocean"]["localized"]
    assert 0.0 <= rep["causality_pts_mean"] <= 15.0


def test_report_is_strict_json_and_formats(windows, clim366, std):
    rep = GR.evaluate(PersistenceTwin(), windows, clim366, std, shock_windows=[0])
    txt = json.dumps(GR.to_jsonable(rep), allow_nan=False)
    assert "forecast_pooled" in txt
    table = GR.format_report(rep)
    assert "RMSE" in table and "CSI" in table and "causality" in table.lower()


def test_bootstrap_ci_brackets_mean():
    vals = np.random.default_rng(0).normal(0.1, 0.05, 40)
    lo, hi = GR.bootstrap_ci(vals, n=500, seed=1)
    assert lo < vals.mean() < hi and hi - lo < 0.1


def test_harmonic_twin_beats_persistence_on_synthetic(arc, windows, clim366, std, tmp_path):
    """The statistical twin built from this archive must clear the day-4 hard gate."""
    from strata.core.normalize import Stats
    from strata.data.baselines import fit_damping
    from strata.engine.artifacts import write_artifacts
    from strata.engine.twin import load_twin

    from .conftest import STATS_PATH

    clim = HarmonicClimatology.fit(arc.data, arc.thetas, n_harmonics=3)
    anom = (arc.data - clim(arc.thetas)).astype("f4")
    write_artifacts(tmp_path, stats=Stats.from_json(STATS_PATH), clim=clim, static=arc.static,
                    damping={"kappa": 0.1, "r": fit_damping(anom, 0.1, 12)})
    rep = GR.evaluate(load_twin(tmp_path), windows, clim366, std, shock_windows=[])
    assert rep["hard_gate"]["beats_persistence_day4"]
