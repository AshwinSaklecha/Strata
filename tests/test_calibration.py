"""strata.engine.calibration: CSI-aware rain thresholding driven by the heavy-rain probability head."""
from __future__ import annotations

import json

import numpy as np
import pytest

from strata.engine.calibration import RAIN_THRESH, RainCalibration

from .conftest import make_state

DOY = [float(np.sin(2 * np.pi * 200 / 365)), float(np.cos(2 * np.pi * 200 / 365))]


def _cal(up=0.5, down=0.1, eps=0.5, n=10):
    return RainCalibration(tau_up=[up] * n, tau_down=[down] * n, eps=[eps] * n)


def test_identity_is_a_bitwise_noop():
    rng = np.random.default_rng(0)
    tp = (rng.gamma(0.6, 8.0, (10, 32, 36))).astype("f4")
    p = rng.random((10, 32, 36)).astype("f4")
    out = RainCalibration.identity().apply(tp, p)
    assert out.tobytes() == tp.tobytes()
    assert not RainCalibration.identity().active


def test_up_and_down_rules():
    tp = np.array([5.0, 12.0, 9.99, 10.0, 30.0], "f4").reshape(1, 1, 5)
    p = np.array([0.6, 0.05, 0.4, 0.7, 0.5], "f4").reshape(1, 1, 5)
    out = _cal().apply(tp, p)
    # 5 with p>=tau_up -> just over the threshold; 12 with p<tau_down -> just under; 9.99 (p in between) untouched;
    # exactly 10 is not a hit (strict >), so it is pushed over; 30 (p in between) untouched
    np.testing.assert_allclose(out.ravel(), [RAIN_THRESH + 0.5, RAIN_THRESH - 0.5, 9.99, RAIN_THRESH + 0.5, 30.0], rtol=1e-6)


def test_does_not_mutate_input():
    tp = np.full((2, 3, 3), 5.0, "f4")
    p = np.full((2, 3, 3), 0.9, "f4")
    _cal().apply(tp, p)
    assert (tp == 5.0).all()


def test_per_lead_parameters_and_tail_reuse():
    cal = RainCalibration(tau_up=[1.01, 0.5], tau_down=[0.0, 0.0], eps=[0.5, 1.0])
    tp = np.full((4, 2, 2), 5.0, "f4")
    p = np.full((4, 2, 2), 0.8, "f4")
    out = cal.apply(tp, p)
    assert (out[0] == 5.0).all()                       # lead 1 disabled (tau_up > 1)
    assert np.allclose(out[1:], RAIN_THRESH + 1.0)     # leads 2..4 reuse the last parameters


def test_output_float32_and_non_negative():
    rng = np.random.default_rng(1)
    tp = rng.gamma(0.5, 6.0, (10, 32, 36)).astype("f4")
    p = rng.random((10, 32, 36)).astype("f4")
    out = _cal(up=0.3, down=0.6, eps=2.0).apply(tp, p)
    assert out.dtype == np.float32 and out.min() >= 0.0


@pytest.mark.parametrize("bad", [
    {"tau_up": [0.5], "tau_down": [0.1], "eps": [-1.0]},
    {"tau_up": [0.5], "tau_down": [0.1], "eps": [RAIN_THRESH]},
    {"tau_up": [0.5, 0.5], "tau_down": [0.1], "eps": [0.5]},
    {"tau_up": [], "tau_down": [], "eps": []},
    {"tau_up": [float("nan")], "tau_down": [0.1], "eps": [0.5]},
])
def test_invalid_parameters_raise(bad):
    with pytest.raises(ValueError):
        RainCalibration.from_dict(bad)


def test_json_round_trip(tmp_path):
    cal = RainCalibration(tau_up=[0.4, 0.5, 0.6], tau_down=[0.05, 0.1, 0.2], eps=[0.5, 0.5, 1.0])
    p = tmp_path / "calibration.json"
    cal.save(p)
    back = RainCalibration.load(p)
    assert back.to_dict()["tau_up"] == cal.to_dict()["tau_up"] and back.active


def test_load_never_raises(tmp_path):
    assert not RainCalibration.load(tmp_path / "missing.json").active
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert not RainCalibration.load(bad).active
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"tau_up": [0.5], "tau_down": [0.1], "eps": [99.0]}))
    assert not RainCalibration.load(wrong).active


# ---------------------------------------------------------------- engine integration
class _FakeCore:
    """A core that exposes the heavy-rain probability like the neural core does."""

    name = "fake-core"

    def forecast_full(self, init_states, theta0, steps):
        out = np.repeat(init_states[-1][None], steps, axis=0).astype("f4")
        out[:, 1] = 5.0
        p = np.zeros((steps, 32, 36), "f4")
        p[:, 10:14, 10:14] = 0.9
        return out, p

    def forecast(self, init_states, theta0, steps):
        return self.forecast_full(init_states, theta0, steps)[0]


def test_twin_applies_calibration_with_a_probability_core(tiny_artifacts):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import TwinRuntime

    art = load_artifacts(tiny_artifacts)
    st = make_state(3)
    plain = TwinRuntime(_FakeCore(), art).simulate(st, DOY, 10, None)
    cal = TwinRuntime(_FakeCore(), art, calibration=_cal()).simulate(st, DOY, 10, None)
    assert np.allclose(plain[:, 1], 5.0)
    assert np.allclose(cal[:, 1, 10:14, 10:14], RAIN_THRESH + 0.5)
    mask = np.ones((32, 36), bool)
    mask[10:14, 10:14] = False
    assert np.allclose(cal[:, 1][:, mask], 5.0)
    other = [0, 2, 3, 4, 5]
    assert plain[:, other].tobytes() == cal[:, other].tobytes()


def test_twin_calibration_keeps_null_shock_identical(tiny_artifacts):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import TwinRuntime

    tw = TwinRuntime(_FakeCore(), load_artifacts(tiny_artifacts), calibration=_cal())
    st = make_state(4)
    assert tw.simulate(st, DOY, 10, None).tobytes() == tw.simulate(st, DOY, 10, np.zeros((6, 32, 36), "f4")).tobytes()


def test_twin_exposes_last_p_heavy(tiny_artifacts):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.twin import TwinRuntime

    tw = TwinRuntime(_FakeCore(), load_artifacts(tiny_artifacts))
    tw.simulate(make_state(5), DOY, 7, None)
    assert tw.last_p_heavy.shape == (7, 32, 36)


def test_statistical_twin_ignores_calibration(tiny_artifacts, tmp_path):
    import shutil

    from strata.engine.twin import load_twin

    d = tmp_path / "art"
    shutil.copytree(tiny_artifacts, d)
    _cal(up=0.0).save(d / "calibration.json")  # would push every cell over 10 if applied
    tw = load_twin(d)
    assert tw.name.startswith("strata-statistical")
    out = tw.simulate(make_state(6), DOY, 10, None)
    assert not np.allclose(out[:, 1], RAIN_THRESH + 0.5)
