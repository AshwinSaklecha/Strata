"""strata.data: splits, windows, sampler, extremeness score, training statistics."""
from __future__ import annotations

import numpy as np
import pytest

from strata.core.climatology import HarmonicClimatology
from strata.data import dataset as DS
from strata.data.train_stats import compute_train_stats, loss_weights, reference_mse, tendency_sigma

from .synthetic import PLANTED, synthetic_archive


@pytest.fixture(scope="module")
def arc():
    return synthetic_archive()


@pytest.fixture(scope="module")
def clim(arc):
    return HarmonicClimatology.fit(arc.data, arc.thetas, n_harmonics=3)


def test_official_splits_do_not_overlap():
    spans = [DS.SPLITS[k] for k in ("train", "val", "test")]
    years = [set(range(a, b + 1)) for a, b in spans]
    assert not (years[0] & years[1]) and not (years[0] & years[2]) and not (years[1] & years[2])
    assert DS.SPLITS["train"] == (2005, 2018) and DS.SPLITS["val"] == (2019, 2019) and DS.SPLITS["test"] == (2020, 2021)


def test_window_starts_stay_inside_years(arc):
    starts = DS.window_starts(arc, 2002, 2002, history=3, horizon=10)
    assert len(starts) == 365 - 13 + 1
    assert np.all(arc.years[starts] == 2002) and np.all(arc.years[starts + 12] == 2002)


def test_make_window_shapes_and_calendar(arc):
    s = int(DS.window_starts(arc, 2002, 2002)[40])
    w = DS.make_window(arc, s, history=3, horizon=10)
    assert w.init.shape == (3, 6, 32, 36) and w.truth.shape == (10, 6, 32, 36)
    np.testing.assert_array_equal(w.init, arc.data[s:s + 3])
    np.testing.assert_array_equal(w.truth, arc.data[s + 3:s + 13])
    assert w.t0 == s + 2 and w.theta_last == pytest.approx(arc.thetas[s + 2])
    np.testing.assert_allclose(w.doy_sincos, [np.sin(arc.thetas[s + 2]), np.cos(arc.thetas[s + 2])])
    assert len(w.target_dates) == 10 and w.target_dates[0] == arc.dates[s + 3]


def test_sampler_is_deterministic_and_batches(arc):
    smp = DS.WindowSampler(arc, years=(2001, 2002), history=3, horizon=4)
    a = smp.sample(8, np.random.default_rng(0))
    b = smp.sample(8, np.random.default_rng(0))
    np.testing.assert_array_equal(a, b)
    x, y, th = smp.arrays(a)
    assert x.shape == (8, 3, 6, 32, 36) and y.shape == (8, 4, 6, 32, 36) and th.shape == (8,)


def test_sampler_weights_bias_toward_extremes(arc, clim):
    score = DS.extremeness_score(arc, clim)
    smp = DS.WindowSampler(arc, years=(2002, 2002), history=3, horizon=10, day_scores=score, top_frac=0.1, boost=5.0)
    draws = smp.sample(4000, np.random.default_rng(1))
    hot = set(smp.starts[smp.weights > smp.weights.min()].tolist())
    frac = np.isin(draws, list(hot)).mean()
    assert frac > 0.25  # top 10 % of windows drawn far more often than 10 %


def test_extremeness_score_ranks_planted_days_on_top(arc, clim):
    score = DS.extremeness_score(arc, clim)
    assert score.shape == (len(arc.data),) and np.isfinite(score).all()
    mid = arc.years == 2002
    top = set(np.argsort(np.where(mid, score, -np.inf))[-12:].tolist())
    for cat in ("heavy_rain", "heatwave", "cyclone"):
        i = int(np.where(mid & (arc.doy == PLANTED[cat]))[0][0])
        assert i in top, cat


# ---------------------------------------------------------------- training statistics
def _ar1(phi, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 6, 32, 36), "f4")
    for t in range(1, n):
        a[t] = phi[:, None, None] * a[t - 1] + rng.normal(0, 1, (6, 32, 36))
    return a


def test_tendency_sigma_matches_theory():
    phi = np.array([0.9, 0.0, 0.5, 0.5, 0.8, 0.95])
    a = _ar1(phi)
    sig = tendency_sigma(a)
    var = 1 / (1 - phi ** 2)
    np.testing.assert_allclose(sig, np.sqrt(2 * var * (1 - phi)), rtol=0.06)


def test_reference_mse_and_weights():
    phi = np.array([0.9, 0.0, 0.5, 0.5, 0.8, 0.95])
    a = _ar1(phi)
    ref = reference_mse(a, np.zeros_like(a), max_lead=4)  # climatology = 0 for a zero-mean process
    p, c = np.asarray(ref["persist"]), np.asarray(ref["clim"])
    assert p.shape == (4, 6) and c.shape == (4, 6)
    assert p[0, 0] < c[0, 0]          # persistent channel: persistence wins at day 1
    assert p[0, 1] > c[0, 1]          # white-noise channel: climatology wins
    assert np.all(np.diff(p[:, 0]) > 0)
    w = loss_weights(ref)
    np.testing.assert_allclose(w, 1.0 / np.minimum(p, c), rtol=1e-6)


def test_compute_train_stats_is_json_ready(arc, clim):
    import json

    st = compute_train_stats(arc, (2001, 2002), clim, max_lead=3)
    js = json.loads(json.dumps(st))
    assert len(js["sigma_delta"]) == 6 and np.asarray(js["loss_weights"]).shape == (3, 6)
    assert js["years"] == [2001, 2002] and min(js["sigma_delta"]) > 0
