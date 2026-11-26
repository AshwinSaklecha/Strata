"""Strata-Ens: B-matrix EOFs of 1-day errors, a seeded initial-condition ensemble, and /v1/ensemble.

This file contains a route string the organiser scanner keys on, so it must stay free of date literals and of
imports of training-side modules (the B-matrix fit is tested in test_ensemble_fit.py).
"""
from __future__ import annotations

import numpy as np
import pytest

from .conftest import make_state

DOY = [0.42, -0.91]


def _bmatrix(n=8, seed=0):
    from strata.engine.ensemble import BMatrix

    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 6 * 32 * 36))
    q, _ = np.linalg.qr(a.T)
    modes = q.T[:n].reshape(n, 6, 32, 36).astype("f4")
    return BMatrix(modes=modes, sqrt_lambda=np.linspace(3, 1, n).astype("f4"), gamma=1.0)


def test_bmatrix_round_trip(tmp_path):
    from strata.engine.ensemble import BMatrix

    b = _bmatrix()
    b.save(tmp_path / "bmatrix.npz")
    back = BMatrix.load(tmp_path / "bmatrix.npz")
    np.testing.assert_array_equal(back.modes, b.modes)
    assert back.gamma == 1.0 and BMatrix.load(tmp_path / "missing.npz") is None


def test_ensemble_is_seeded_and_ordered(twin):
    from strata.engine.ensemble import Ensemble

    ens = Ensemble(twin, _bmatrix())
    st = make_state(1)
    a = ens.run(st, DOY, 6, members=8, seed=3)
    b = ens.run(st, DOY, 6, members=8, seed=3)
    c = ens.run(st, DOY, 6, members=8, seed=4)
    assert a["mean"].tobytes() == b["mean"].tobytes()
    assert a["mean"].tobytes() != c["mean"].tobytes()
    assert a["mean"].shape == (6, 6, 32, 36) and a["p_heavy_rain"].shape == (6, 32, 36)
    assert (a["std"] >= 0).all() and (a["p10"] <= a["p90"] + 1e-6).all()
    assert 0.0 <= a["p_heavy_rain"].min() and a["p_heavy_rain"].max() <= 1.0
    assert a["std"].max() > 0


def test_zero_amplitude_ensemble_collapses_to_the_deterministic_run(twin):
    from strata.engine.ensemble import Ensemble

    b = _bmatrix()
    b.gamma = 0.0
    st = make_state(2)
    res = Ensemble(twin, b).run(st, DOY, 5, members=4, seed=0)
    np.testing.assert_allclose(res["mean"], twin.simulate(st, DOY, 5, None), rtol=1e-6, atol=1e-3)
    assert res["std"].max() < 1e-3


def test_ensemble_endpoint(tiny_artifacts, tmp_path):
    import shutil

    from fastapi.testclient import TestClient

    from strata.api.app import create_app
    from strata.engine.twin import load_twin

    body = {"init_states": make_state(3).tolist(), "doy_sincos": DOY, "steps": 4, "members": 6, "seed": 1, "format": "list"}
    plain = TestClient(create_app(load_twin(tiny_artifacts)))
    assert plain.post("/v1/ensemble", json=body).status_code == 409   # no B-matrix shipped
    d = tmp_path / "art"
    shutil.copytree(tiny_artifacts, d)
    _bmatrix().save(d / "bmatrix.npz")
    c = TestClient(create_app(load_twin(d)))
    r = c.post("/v1/ensemble", json=body)
    assert r.status_code == 200
    js = r.json()
    assert np.asarray(js["mean"]).shape == (4, 6, 32, 36) and np.asarray(js["p_heavy_rain"]).shape == (4, 32, 36)
    assert js["members"] == 6 and js["gamma"] == 1.0
    assert c.post("/v1/ensemble", json={**body, "members": 500}).status_code == 422
