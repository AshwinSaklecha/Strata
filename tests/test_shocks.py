"""strata.engine.shocks: official presets (bit-exact kit parity) and the Shock Spec builder."""
from __future__ import annotations

import numpy as np
import pytest

from strata.core import grid as G
from strata.engine.shocks import PRESETS, apply_perturbation, build_shock, official_shock


@pytest.mark.parametrize("name", ["warm_ocean", "monsoon_stall", "null"])
def test_official_presets_bit_exact_vs_kit(kit, state, name):
    from monsoon_r1.scoring import STD_DEFAULT, make_shock

    ours = official_shock(name, state[-1])
    theirs = make_shock(name, state[-1], STD_DEFAULT)
    assert ours.dtype == np.float32 and ours.shape == (6, 32, 36)
    np.testing.assert_array_equal(ours, theirs)


def test_presets_listed():
    assert set(PRESETS) == {"warm_ocean", "monsoon_stall", "null"}


def test_unknown_preset_raises(state):
    with pytest.raises(ValueError):
        official_shock("tsunami", state[-1])


def test_build_shock_preset_equals_official(state):
    np.testing.assert_array_equal(build_shock({"preset": "warm_ocean"}, state[-1]), official_shock("warm_ocean", state[-1]))


def test_box_add(state):
    d = build_shock({"components": [{"shape": "box", "box": [8, 20, 82, 94], "channel": "t2m", "op": "add", "amount": 2.0}]}, state[-1])
    m = G.box_mask(G.BOX_BAY_OF_BENGAL)
    assert np.all(d[0][m] == 2.0) and np.all(d[0][~m] == 0.0)
    assert np.all(d[1:] == 0.0)


def test_gaussian_scale_is_relative_to_current_field(state):
    spec = {"components": [{"shape": "gaussian", "lat": 15.5, "lon": 88.5, "radius_deg": 2.0, "channel": "tcwv", "op": "scale", "amount": 0.15}]}
    d = build_shock(spec, state[-1])
    i, j = G.nearest_cell(15.5, 88.5)
    assert d[5, i, j] == pytest.approx(0.15 * state[-1][5, i, j], rel=1e-5)
    assert np.all(d[:5] == 0.0)


def test_gaussian_is_truncated_and_local(state):
    spec = {"components": [{"shape": "gaussian", "lat": 20.5, "lon": 80.5, "radius_deg": 2.0, "channel": "t2m", "op": "add", "amount": 1.0}]}
    d = build_shock(spec, state[-1])[0]
    ii, jj = np.indices(d.shape)
    i0, j0 = G.nearest_cell(20.5, 80.5)
    far = np.hypot(ii - i0, jj - j0) > 3 * 2.0 + 1
    assert d[i0, j0] == pytest.approx(1.0)
    assert np.all(d[far] == 0.0)


def test_mask_shape_and_component_sum(state):
    mask = np.zeros((32, 36))
    mask[0:5, 0:5] = 1.0
    spec = {"components": [
        {"shape": "mask", "mask": mask.tolist(), "channel": "u10", "op": "scale", "amount": -0.4},
        {"shape": "mask", "mask": mask.tolist(), "channel": "u10", "op": "add", "amount": 1.0},
    ]}
    d = build_shock(spec, state[-1])
    np.testing.assert_allclose(d[2][:5, :5], -0.4 * state[-1][2][:5, :5] + 1.0, rtol=1e-5)
    assert np.all(d[2][5:, :] == 0.0)


@pytest.mark.parametrize(
    "spec",
    [
        {"components": [{"shape": "box", "box": [8, 20, 82, 94], "channel": "snow", "op": "add", "amount": 1}]},
        {"components": [{"shape": "box", "box": [8, 20, 82, 94], "channel": "t2m", "op": "pow", "amount": 1}]},
        {"components": [{"shape": "hexagon", "channel": "t2m", "op": "add", "amount": 1}]},
        {"components": [{"shape": "box", "box": [8, 20], "channel": "t2m", "op": "add", "amount": 1}]},
        {"components": [{"shape": "box", "box": [8, 20, 82, 94], "channel": "t2m", "op": "add", "amount": float("nan")}]},
        {},
    ],
)
def test_bad_specs_raise(state, spec):
    with pytest.raises(ValueError):
        build_shock(spec, state[-1])


def test_apply_none_is_bitwise_identical_to_zeros(state):
    a = apply_perturbation(state, None)
    b = apply_perturbation(state, np.zeros((6, 32, 36), "f4"))
    assert a.tobytes() == b.tobytes()


def test_apply_touches_only_last_day_and_does_not_mutate(state):
    orig = state.copy()
    pert = official_shock("warm_ocean", state[-1])
    out = apply_perturbation(state, pert)
    np.testing.assert_array_equal(state, orig)
    np.testing.assert_array_equal(out[:2], state[:2])
    np.testing.assert_allclose(out[2], state[2] + pert, rtol=1e-6)


def test_apply_clamps_to_physical(state):
    pert = np.zeros((6, 32, 36), "f4")
    pert[1] = -1000.0
    pert[5] = -1000.0
    out = apply_perturbation(state, pert)
    assert out[2, 1].min() >= 0.0 and out[2, 5].min() >= 0.0


def test_vortex_seed_is_a_local_balanced_cyclone():
    """{"shape": "vortex"}: cyclonic winds peaking near `amount`, a pressure low at the centre, a moist core, and exactly
    zero beyond four radii (so the seed stays local)."""
    import torch

    from strata.physics import ops as P

    last = np.zeros((6, 32, 36), "f4")
    last[5] = 50.0
    d = build_shock({"components": [{"shape": "vortex", "lat": 15.0, "lon": 88.0, "radius_deg": 2.0, "amount": 15.0}]}, last)
    speed = np.hypot(d[2], d[3])
    assert 12.0 < speed.max() <= 15.0 + 1e-3
    g = P.SphereGrid(G.LAT, G.LON)
    vort = P.vorticity(torch.tensor(d[2])[None], torch.tensor(d[3])[None], g)[0].numpy()
    i, j = int(np.argmin(np.abs(G.LAT - 15.0))), int(np.argmin(np.abs(G.LON - 88.0)))
    assert vort[i, j] > 0                                     # counterclockwise in the northern hemisphere
    assert d[4][i, j] == d[4].min() < -300                    # a real low (Pa) at the centre
    assert d[5][i, j] > 0 and d[0].max() == d[1].max() == 0   # moist core; no temperature or rain change
    far = G.distance_deg(15.0, 88.0) > 4 * 2.0
    assert np.abs(d[:, far]).max() == 0.0
    assert np.isfinite(d).all()


@pytest.mark.parametrize("bad", [
    {"shape": "vortex", "lat": 15.0, "lon": 88.0, "radius_deg": 0.0, "amount": 15.0},
    {"shape": "vortex", "lat": 15.0, "lon": 88.0, "radius_deg": 2.0, "amount": 200.0},
    {"shape": "vortex", "lon": 88.0, "amount": 15.0},
])
def test_vortex_seed_validates_inputs(bad):
    with pytest.raises(ValueError):
        build_shock({"components": [bad]}, np.zeros((6, 32, 36), "f4"))
