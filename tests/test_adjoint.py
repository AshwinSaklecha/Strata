"""strata.engine.adjoint: sensitivity (backprop through the rollout) and inverse shock design, on a tiny core."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strata.core.grid import LAT, LON  # noqa: E402

from .conftest import make_state  # noqa: E402

pytestmark = pytest.mark.model
DOY = [float(np.sin(2 * np.pi * 180 / 365)), float(np.cos(2 * np.pi * 180 / 365))]
TINY = {"c0": 16, "c1": 32, "n_a": 1, "n_b": 1, "n_c": 1, "embed_ch": 4}


@pytest.fixture(scope="module")
def neural_twin(tiny_artifacts):
    from strata.engine.artifacts import load_artifacts
    from strata.engine.neural import NeuralCore
    from strata.engine.twin import TwinRuntime
    from strata.model.core import CoreConfig, StrataCore

    art = load_artifacts(tiny_artifacts)
    torch.manual_seed(0)
    m = StrataCore(CoreConfig.from_dict(TINY), art.stats.mean, art.stats.std, [1.0, 5.0, 1.0, 1.0, 200.0, 3.5],
                   art.clim.coeffs, art.static)
    with torch.no_grad():  # non-trivial dynamics instead of the persistence start
        torch.nn.init.normal_(m.head.weight, std=0.05)
    return TwinRuntime(NeuralCore(m, "strata-core-tiny", meta={"receptive_field": 9}), art)


def _target(day=3, channel="t2m"):
    return {"channel": channel, "day": day, "region": {"shape": "gaussian", "lat": 20.0, "lon": 80.0, "radius_deg": 1.5}}


def test_sensitivity_matches_finite_differences(neural_twin):
    from strata.engine.adjoint import AdjointLab

    lab = AdjointLab(neural_twin)
    st = make_state(1)
    res = lab.sensitivity(st, DOY, _target())
    s = res["sensitivity"]                                   # [6, 32, 36], dJ per 1 std at each cell
    assert s.shape == (6, 32, 36) and np.isfinite(s).all() and np.abs(s).max() > 0
    c, i, j = np.unravel_index(np.argmax(np.abs(s)), s.shape)
    std = neural_twin.artifacts.stats.std
    h = 0.05 * float(std[c])
    plus, minus = st.copy(), st.copy()
    plus[-1, c, i, j] += h
    minus[-1, c, i, j] -= h
    fd = (lab.evaluate(plus, DOY, _target()) - lab.evaluate(minus, DOY, _target())) / (2 * h) * float(std[c])
    assert s[c, i, j] == pytest.approx(fd, rel=0.05, abs=1e-6)
    assert res["J"] == pytest.approx(lab.evaluate(st, DOY, _target()), rel=1e-5)


def test_sensitivity_is_causal(neural_twin):
    """Day-1 sensitivity cannot reach beyond one step's receptive field from the target region."""
    from strata.engine.adjoint import AdjointLab
    from strata.model.core import CoreConfig, receptive_field

    lab = AdjointLab(neural_twin)
    s = lab.sensitivity(make_state(2), DOY, _target(day=1))["sensitivity"]
    rf = receptive_field(CoreConfig.from_dict(TINY))
    dist = np.hypot(LAT[:, None] - 20.0, LON[None, :] - 80.0)
    support = dist <= 1.5 * 3 + rf + 1.5
    assert np.abs(s[:, ~support]).max() == 0.0


def test_cone_has_one_map_per_earlier_day(neural_twin):
    from strata.engine.adjoint import AdjointLab

    res = AdjointLab(neural_twin).sensitivity(make_state(3), DOY, _target(day=4), cone=True)
    assert len(res["cone"]) == 4 and all(m.shape == (32, 36) for m in res["cone"])
    # influence spreads backward in time: the footprint at the initial day is wider than one day before the target
    def footprint(m):
        return (m > 0.01 * m.max()).sum()
    assert footprint(res["cone"][0]) >= footprint(res["cone"][-1])


def test_inverse_design_reaches_the_goal(neural_twin):
    from strata.engine.adjoint import AdjointLab

    lab = AdjointLab(neural_twin)
    st = make_state(4)
    j0 = lab.evaluate(st, DOY, _target(day=2))
    control = {"region": {"shape": "gaussian", "lat": 20.0, "lon": 78.0, "radius_deg": 3.0}, "channels": ["t2m"],
               "smooth_deg": 1.0, "max_sigma": 1.0}
    res = lab.inverse(st, DOY, _target(day=2), {"type": "delta", "value": 1.0}, control, iterations=40)
    assert res["J"] == pytest.approx(j0 + 1.0, abs=0.1)
    d = res["perturbation"]
    assert d.shape == (6, 32, 36) and np.abs(d[1:]).max() == 0.0          # only the controlled channel moves
    assert np.abs(d[0]).max() <= 1.0 * float(neural_twin.artifacts.stats.std[0]) + 1e-4
    far = np.hypot(LAT[:, None] - 20.0, LON[None, :] - 78.0) > 3.0 * 3 + 1
    assert np.abs(d[0][far]).max() == 0.0                                  # only inside the control region
    assert res["trace"] and res["trace"][-1]["J"] == pytest.approx(res["J"], rel=1e-4)
    # the designed shock really does it when replayed through the normal simulate path
    out = neural_twin.simulate(st, DOY, 2, d)
    w = lab.target_weights(_target(day=2))[2]
    assert float((out[1, 0] * w).sum()) == pytest.approx(res["J"], abs=0.05)


def test_adjoint_needs_a_neural_core(twin):
    from strata.engine.adjoint import AdjointLab, AdjointUnavailable

    with pytest.raises(AdjointUnavailable):
        AdjointLab(twin)


def test_adjoint_endpoints(neural_twin, twin):
    from fastapi.testclient import TestClient

    from strata.api.app import create_app

    c = TestClient(create_app(neural_twin))
    body = {"init_states": make_state(5).tolist(), "doy_sincos": DOY, "target": _target(day=2), "cone": True,
            "format": "list"}
    r = c.post("/v1/sensitivity", json=body)
    assert r.status_code == 200
    js = r.json()
    assert np.asarray(js["sensitivity"]).shape == (6, 32, 36) and len(js["cone"]) == 2 and np.isfinite(js["J"])
    inv = {**body, "goal": {"type": "delta", "value": 0.5},
           "control": {"region": {"shape": "gaussian", "lat": 20.0, "lon": 78.0, "radius_deg": 3.0}, "channels": ["t2m"]},
           "iterations": 20}
    r = c.post("/v1/inverse", json=inv)
    assert r.status_code == 200 and np.asarray(r.json()["perturbation"]).shape == (6, 32, 36)
    assert c.post("/v1/sensitivity", json={**body, "target": {"channel": "snow"}}).status_code == 422
    # the statistical fallback twin has no adjoint
    assert TestClient(create_app(twin)).post("/v1/sensitivity", json=body).status_code == 409


@pytest.mark.parametrize("bad", [{"channel": "snow", "day": 1, "region": {"shape": "box", "box": [10, 20, 70, 80]}},
                                 {"channel": "tp", "day": 0, "region": {"shape": "box", "box": [10, 20, 70, 80]}},
                                 {"channel": "tp", "day": 3, "region": {"shape": "box", "box": [50, 60, 0, 1]}}])
def test_bad_targets_raise(neural_twin, bad):
    from strata.engine.adjoint import AdjointLab

    with pytest.raises(ValueError):
        AdjointLab(neural_twin).target_weights(bad)
