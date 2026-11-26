"""strata.engine: artifacts, twin loading and fallback chain, statistical twin behaviour, safety net."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from strata.core import calendar as K
from strata.core import grid as G
from strata.engine.shocks import official_shock
from strata.engine.twin import is_lfs_pointer, load_twin

from .conftest import make_state

DOY = [float(np.sin(2 * np.pi * 160 / 365)), float(np.cos(2 * np.pi * 160 / 365))]


def test_fallback_chain_uses_statistical_twin(twin):
    assert twin.name.startswith("strata-statistical")


def test_missing_artifacts_still_gives_a_valid_twin(tmp_path, kit):
    from monsoon_r1.scoring import validity

    t = load_twin(tmp_path / "does-not-exist")
    out = t.simulate(make_state(0), DOY, 10, None)
    assert t.name.startswith("strata-emergency")
    assert validity(out, 10) == []


def test_lfs_pointer_detection(tmp_path):
    p = tmp_path / "core.pt"
    p.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    assert is_lfs_pointer(p)
    q = tmp_path / "real.pt"
    q.write_bytes(b"\x80\x02" + bytes(range(256)) * 10)
    assert not is_lfs_pointer(q)
    assert not is_lfs_pointer(tmp_path / "missing.pt")


def test_lfs_pointer_weights_fall_back(tiny_artifacts, tmp_path):
    d = tmp_path / "art"
    shutil.copytree(tiny_artifacts, d)
    (d / "core.pt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 9\n")
    (d / "core.json").write_text("{}")
    assert load_twin(d).name.startswith("strata-statistical")


def test_simulate_shape_dtype_finite(twin, state):
    out = twin.simulate(state, DOY, 10, None)
    assert out.shape == (10, 6, 32, 36) and out.dtype == np.float32 and np.isfinite(out).all()


@pytest.mark.parametrize("steps", [1, 14, 60])
def test_steps_variants(twin, state, steps):
    assert twin.simulate(state, DOY, steps, None).shape == (steps, 6, 32, 36)


@pytest.mark.parametrize("seed", range(5))
def test_validity_gate_on_random_inputs(twin, kit, seed):
    from monsoon_r1.scoring import validity

    st = make_state(seed)
    doy = K.doy_to_angle(37 * seed + 5)
    out = twin.simulate(st, [np.sin(doy), np.cos(doy)], 10, None)
    assert validity(out, 10) == []


def test_null_shock_identical_and_deterministic(twin, state):
    a = twin.simulate(state, DOY, 10, None)
    b = twin.simulate(state, DOY, 10, np.zeros((6, 32, 36), "f4"))
    c = twin.simulate(state, DOY, 10, None)
    assert a.tobytes() == b.tobytes() == c.tobytes()


def test_official_shocks_nonzero_and_localised(twin, state, std, kit):
    from monsoon_r1.scoring import causality_checks

    base = twin.simulate(state, DOY, 10, None)
    for name, box in (("warm_ocean", G.BOX_BAY_OF_BENGAL), ("monsoon_stall", G.BOX_ARABIAN_SEA)):
        sh = twin.simulate(state, DOY, 10, official_shock(name, state[-1]))
        res = causality_checks(base, sh, box, std)
        assert res["nonzero"] and res["localized"] and res["stable"] and res["no_teleport"], (name, res)


class _AmplifyingCore:
    """Persistence plus a 6x amplified response to whatever the last input day carries above a fixed reference:
    a stand-in for a core whose shock response explodes."""

    name = "amplifier"

    def __init__(self, ref):
        self.ref = np.asarray(ref, "f4")

    def forecast(self, init_states, theta0, steps):
        x = init_states[-1]
        return np.repeat((self.ref + 6.0 * (x - self.ref))[None], steps, axis=0).astype("f4")


def test_response_limiter_bounds_any_shock_and_keeps_small_ones(tiny_artifacts, std):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import RESPONSE_LIMIT_SIGMA, TwinRuntime

    st = make_state(11)
    tw = TwinRuntime(_AmplifyingCore(st[-1]), load_artifacts(tiny_artifacts))
    base = tw.simulate(st, DOY, 5, None)
    big = np.zeros((6, 32, 36), "f4")                    # channels whose amplified response stays inside the clamps
    big[4, 10:14, 10:14] = 1.5 * std[4]                 # msl: raw response +9 sigma
    big[2, 20:22, 20:22] = -1.5 * std[2]                # u10: raw response -9 sigma
    z = (tw.simulate(st, DOY, 5, big) - base) / std[None, :, None, None]
    assert tw.last_raw_max_sigma > 8.5
    assert np.abs(z).max() <= RESPONSE_LIMIT_SIGMA + 1e-3 < 5.0
    assert z[:, 4, 11, 11].min() > 3.5 and z[:, 2, 21, 21].max() < -3.5      # signs and strength kept
    small = np.zeros((6, 32, 36), "f4")
    small[0, 5, 5] = 0.02 * std[0]                      # raw response 0.12 sigma: essentially untouched
    zs = (tw.simulate(st, DOY, 5, small) - base) / std[None, :, None, None]
    assert zs[0, 0, 5, 5] == pytest.approx(0.12, rel=0.01)
    zero = tw.simulate(st, DOY, 5, np.zeros((6, 32, 36), "f4"))
    assert zero.tobytes() == base.tobytes()


def test_response_limiter_keeps_values_between_base_and_raw_branch(tiny_artifacts, std):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import TwinRuntime

    st = make_state(12)
    st[:, 1] = 1.0
    tw = TwinRuntime(_AmplifyingCore(st[-1]), load_artifacts(tiny_artifacts))
    pert = np.zeros((6, 32, 36), "f4")
    pert[1, 8:12, 8:12] = -0.9                           # drying: raw branch would go negative, clamped to 0
    out = tw.simulate(st, DOY, 3, pert)
    assert out[:, 1].min() >= 0.0


def test_multiverse_branches_use_the_same_limiter(tiny_artifacts, std):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import TwinRuntime

    st = make_state(13)
    tw = TwinRuntime(_AmplifyingCore(st[-1]), load_artifacts(tiny_artifacts))
    big = np.zeros((6, 32, 36), "f4")
    big[5, 10:14, 10:14] = 2.0 * std[5]
    outs, _ = tw.simulate_many(st, DOY, 4, [None, big])
    np.testing.assert_allclose(outs[1], tw.simulate(st, DOY, 4, big), rtol=1e-6, atol=1e-3)


def test_anomaly_relaxes_toward_climatology(twin):
    theta = K.angle_from_sincos(DOY)
    clim0 = twin.climatology(theta)
    st = np.stack([clim0] * 3).astype("f4")
    st[:, 0] += 5.0
    out = twin.simulate(st, DOY, 60, None)
    a1 = np.abs(out[0, 0] - twin.climatology(K.lead_angles(theta, 1)[0])[0]).mean()
    a60 = np.abs(out[59, 0] - twin.climatology(K.lead_angles(theta, 60)[-1])[0]).mean()
    assert a60 < 0.5 * a1


def test_nonfinite_inputs_are_sanitised(twin, state):
    st = state.copy()
    st[2, 0, 4:8, 4:8] = np.nan
    st[1, 3, 0, 0] = np.inf
    pert = np.zeros((6, 32, 36), "f4")
    pert[1, 0, 0] = np.nan
    assert np.isfinite(twin.simulate(st, DOY, 10, pert)).all()


def test_absurd_shock_still_valid(twin, state, kit):
    from monsoon_r1.scoring import validity

    pert = np.zeros((6, 32, 36), "f4")
    pert[0] = 80.0
    pert[1] = 5000.0
    pert[4] = -20000.0
    assert validity(twin.simulate(state, DOY, 10, pert), 10) == []
