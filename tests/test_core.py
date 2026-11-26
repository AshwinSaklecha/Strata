"""strata.core: grid, calendar, normalisation, climatology, constraints."""
from __future__ import annotations

import math

import numpy as np
import pytest

from strata.core import calendar as K
from strata.core import grid as G
from strata.core.climatology import HarmonicClimatology, harmonic_design
from strata.core.constraints import OUTPUT_BOUNDS, clamp_output, sanitize
from strata.core.normalize import Stats

from .conftest import STATS_PATH, make_state


# ---------------------------------------------------------------- grid
def test_grid_matches_kit_contract(kit):
    from monsoon_r1 import contract as C

    assert G.CHANNELS == C.CHANNELS
    assert (G.NC, G.NLAT, G.NLON, G.T_IN) == (C.NC, C.NLAT, C.NLON, C.T_IN)
    np.testing.assert_array_equal(G.LAT, C.LAT)
    np.testing.assert_array_equal(G.LON, C.LON)
    assert G.BOX_BAY_OF_BENGAL == C.BOX_BAY_OF_BENGAL
    assert G.BOX_ARABIAN_SEA == C.BOX_ARABIAN_SEA


@pytest.mark.parametrize("box", [(8.0, 20.0, 82.0, 94.0), (8.0, 20.0, 65.0, 75.0), (6, 38, 65, 101), (20.2, 20.4, 80, 81)])
def test_box_mask_parity(kit, box):
    from monsoon_r1 import contract as C

    np.testing.assert_array_equal(G.box_mask(box), C.box_mask(box))


def test_official_box_cell_counts():
    assert G.box_mask(G.BOX_BAY_OF_BENGAL).sum() == 144
    assert G.box_mask(G.BOX_ARABIAN_SEA).sum() == 120


def test_lat_weights_parity(kit):
    from monsoon_r1 import contract as C

    np.testing.assert_allclose(G.lat_weights(), C.lat_weights())


def test_nearest_cell_and_channel_index():
    assert G.nearest_cell(6.5, 65.5) == (0, 0)
    assert G.nearest_cell(37.5, 100.5) == (31, 35)
    assert G.nearest_cell(19.07, 72.88) == (13, 7)  # Mumbai -> cell centred 19.5N 72.5E
    assert G.CH["t2m"] == 0 and G.CH["tcwv"] == 5


# ---------------------------------------------------------------- calendar
@pytest.mark.parametrize("doy", [1.0, 90.0, 160.0, 300.25, 364.5])
def test_calendar_roundtrip(doy):
    theta = K.doy_to_angle(doy)
    back = K.angle_to_doy(K.angle_from_sincos([math.sin(theta), math.cos(theta)]))
    assert back == pytest.approx(doy % 365.0, abs=1e-6)


def test_calendar_matches_kit_encoding(kit):
    from monsoon_r1.contract import doy_sincos

    assert K.angle_to_doy(K.angle_from_sincos(doy_sincos(160))) == pytest.approx(160.0, abs=1e-6)


def test_angle_range_and_scale_invariance():
    a = K.angle_from_sincos([0.0, -1.0])
    assert a == pytest.approx(math.pi)
    for sc in ([-1e-9, 1.0], [0.3, -0.7], [-0.9, -0.1]):
        t = K.angle_from_sincos(sc)
        assert 0.0 <= t < 2 * math.pi
        assert K.angle_from_sincos([5 * sc[0], 5 * sc[1]]) == pytest.approx(t)


def test_angle_rejects_degenerate_input():
    with pytest.raises(ValueError):
        K.angle_from_sincos([0.0, 0.0])
    with pytest.raises(ValueError):
        K.angle_from_sincos([float("nan"), 1.0])


def test_lead_angles_wrap_year_end():
    a = K.lead_angles(K.doy_to_angle(364.0), 3)
    assert a.shape == (3,)
    np.testing.assert_allclose(K.angle_to_doy(a), [0.0, 1.0, 2.0], atol=1e-6)


# ---------------------------------------------------------------- normalisation
def test_stats_load_and_roundtrip():
    st = Stats.from_json(STATS_PATH)
    assert st.mean.shape == (6,) and st.std.shape == (6,)
    assert st.mean[0] == pytest.approx(292.3568, abs=1e-3)
    x = make_state(3)
    z = st.normalize(x)
    assert z.shape == x.shape and abs(float(z.mean())) < 5
    np.testing.assert_allclose(st.denormalize(z), x, rtol=1e-5, atol=0.05)


def test_normalize_broadcasts_over_leading_dims():
    st = Stats.from_json(STATS_PATH)
    x = np.stack([make_state(1), make_state(2)])  # [2, 3, 6, 32, 36]
    np.testing.assert_allclose(st.normalize(x)[1, 2], st.normalize(x[1, 2]), rtol=1e-6)


# ---------------------------------------------------------------- climatology
def test_harmonic_design_columns():
    np.testing.assert_allclose(harmonic_design(np.array([0.0]), 2), [[1, 1, 0, 1, 0]], atol=1e-12)


def test_harmonic_fit_recovers_known_signal():
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    sig = 3.0 + 2.0 * np.cos(th) + 0.5 * np.sin(2 * th)
    data = np.broadcast_to(sig[:, None, None, None], (400, 6, 32, 36)).astype("f4").copy()
    data[:, 1] += 10.0  # keep rain positive
    clim = HarmonicClimatology.fit(data, th, n_harmonics=2)
    np.testing.assert_allclose(clim(1.234)[0], 3.0 + 2.0 * np.cos(1.234) + 0.5 * np.sin(2 * 1.234), atol=1e-4)
    assert clim.n_harmonics == 2


def test_climatology_shapes_periodicity_and_positivity(tmp_path):
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, 500)
    data = rng.normal(0, 1, (500, 6, 32, 36)).astype("f4")
    data[:, 1] = np.where(rng.uniform(size=(500, 32, 36)) < 0.05, 80.0, 0.0)  # spiky rain: raw fit dips below 0
    data[:, 5] = np.abs(data[:, 5]) * 0.01
    clim = HarmonicClimatology.fit(data, th, n_harmonics=6)
    assert clim(0.5).shape == (6, 32, 36)
    assert clim(np.array([0.5, 1.0, 2.0])).shape == (3, 6, 32, 36)
    np.testing.assert_allclose(clim(0.5), clim(0.5 + 2 * np.pi), atol=1e-4)
    vals = clim(np.linspace(0, 2 * np.pi, 50))
    assert vals[:, 1].min() >= 0.0 and vals[:, 5].min() >= 0.0
    clim.save(tmp_path / "c.npy")
    np.testing.assert_array_equal(HarmonicClimatology.load(tmp_path / "c.npy")(1.0), clim(1.0))


# ---------------------------------------------------------------- constraints
def test_output_bounds_strictly_inside_kit_validity():
    assert OUTPUT_BOUNDS[0, 0] > 233.15 and OUTPUT_BOUNDS[0, 1] < 333.15
    assert OUTPUT_BOUNDS[1, 0] == 0.0


def test_clamp_output_passes_kit_validity(kit):
    from monsoon_r1.scoring import validity

    x = make_state(4, days=10)
    x[0, 0] = 150.0
    x[1, 0] = 400.0
    x[2, 1] = -5.0
    out = clamp_output(x)
    assert validity(out, 10) == []


def test_sanitize_replaces_nonfinite_with_fallback():
    x = make_state(5)
    fb = make_state(6)
    x[0, 2, 3, 4] = np.nan
    x[1, 4, 0, 0] = np.inf
    y = sanitize(x, fb)
    assert np.isfinite(y).all()
    assert y[0, 2, 3, 4] == fb[0, 2, 3, 4] and y[1, 4, 0, 0] == fb[1, 4, 0, 0]
    assert y[2, 0, 5, 5] == x[2, 0, 5, 5]
