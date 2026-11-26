"""Engine API (/v1/*) used by Multiverse Studio, via FastAPI TestClient.

This file contains route strings the organiser scanner keys on, so it is an inference seed: keep it free of date
literals, plotting libraries and imports of training-side modules.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from .conftest import make_state

DOY = [0.42, -0.91]


def _decode(obj):
    """Inverse of strata.api.codec.encode_array for the three wire formats."""
    if isinstance(obj, list):
        return np.asarray(obj, "f4")
    raw = base64.b64decode(obj["b64"])
    dt = {"float32": "<f4", "float16": "<f2"}[obj["dtype"]]
    a = np.frombuffer(raw, dtype=dt).astype("f4").reshape(obj["shape"])
    if obj.get("offset") is not None:
        off = np.asarray(obj["offset"], "f4")
        a = a + off.reshape((-1,) + (1,) * (-obj["channel_axis"] - 1))
    return a


def _body(state, **kw):
    return {"init_states": state.tolist(), "doy_sincos": DOY, "steps": 10, **kw}


# ---------------------------------------------------------------- codec
@pytest.mark.parametrize("fmt", ["list", "b64", "b64f16"])
def test_codec_round_trip(fmt):
    from strata.api.codec import encode_array

    st = make_state(1, days=4)  # [4, 6, 32, 36] with msl near 1e5 Pa, beyond float16 range without an offset
    off = np.array([290.0, 0.0, 0.0, 0.0, 101000.0, 30.0], "f4")
    enc = encode_array(st, fmt, channel_offset=off)
    back = _decode(enc)
    assert back.shape == st.shape and np.isfinite(back).all()
    tol = {"list": 1e-3, "b64": 0.0, "b64f16": None}[fmt]
    if tol is None:  # float16 after the offset: relative precision ~1e-3 of the residual
        assert np.abs(back - st).max(axis=(0, 2, 3))[4] < 8.0 and np.abs(back - st)[:, 0].max() < 0.05
    else:
        np.testing.assert_allclose(back, st, atol=max(tol, 1e-6) * np.abs(st).max())


def test_codec_rejects_unknown_format():
    from strata.api.codec import encode_array

    with pytest.raises(ValueError):
        encode_array(np.zeros((2, 2), "f4"), "png")


# ---------------------------------------------------------------- batched twin
def test_simulate_many_matches_single_runs(twin):
    st = make_state(2)
    pert = np.zeros((6, 32, 36), "f4")
    pert[0, 5:9, 10:14] = 2.0
    outs, ps = twin.simulate_many(st, DOY, 10, [None, pert])
    assert outs.shape == (2, 10, 6, 32, 36)
    np.testing.assert_allclose(outs[0], twin.simulate(st, DOY, 10, None), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(outs[1], twin.simulate(st, DOY, 10, pert), rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------- endpoints
def test_meta(client):
    r = client.get("/v1/meta")
    assert r.status_code == 200
    m = r.json()
    assert m["grid"]["lat"][0] == 6.5 and len(m["grid"]["lon"]) == 36
    assert [c["name"] for c in m["channels"]] == ["t2m", "tp", "u10", "v10", "msl", "tcwv"]
    assert all(c["std"] > 0 and c["unit"] for c in m["channels"])
    assert np.asarray(m["static"]["land_sea_mask"]).shape == (32, 36)
    assert {"warm_ocean", "monsoon_stall"} <= {p["id"] for p in m["presets"]}
    assert m["model"]["name"] and "receptive_field" in m["model"]
    assert m["limits"]["max_steps"] >= 10


def test_climatology(client):
    r = client.post("/v1/climatology", json={"doy_sincos": DOY, "steps": 5, "format": "list"})
    assert r.status_code == 200
    c = _decode(r.json()["climatology"])
    assert c.shape == (6, 6, 32, 36) and (c[:, 1] >= 0).all()


def test_v1_simulate_with_shock_spec_and_formats(client):
    st = make_state(3)
    spec = {"components": [{"shape": "gaussian", "lat": 15.0, "lon": 88.0, "radius_deg": 2.0, "channel": "t2m",
                            "op": "add", "amount": 3.0}]}
    r = client.post("/v1/simulate", json=_body(st, shock=spec, format="b64f16", **{"return": ["rollout", "perturbation"]}))
    assert r.status_code == 200
    js = r.json()
    out = _decode(js["rollout"])
    pert = _decode(js["perturbation"])
    assert out.shape == (10, 6, 32, 36) and np.isfinite(out).all()
    assert pert.shape == (6, 32, 36) and pert[0].max() == pytest.approx(3.0, abs=1e-2) and np.abs(pert[1:]).max() == 0
    assert js["model_name"] and js["inference_ms"] >= 0


def test_v1_simulate_matches_contract_endpoint(client):
    st = make_state(4)
    a = np.asarray(client.post("/simulate", json={**_body(st), "perturbation": None}).json()["rollout"], "f4")
    b = _decode(client.post("/v1/simulate", json=_body(st, format="b64")).json()["rollout"])
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_multiverse_base_branches_diff_and_certificate(client):
    st = make_state(5)
    body = _body(st, format="b64", branches=[
        {"id": "warm", "shock": {"preset": "warm_ocean"}},
        {"id": "stall", "shock": {"preset": "monsoon_stall"}},
        {"id": "nothing", "shock": {"preset": "null"}},
    ])
    r = client.post("/v1/multiverse", json=body)
    assert r.status_code == 200
    js = r.json()
    base = _decode(js["base"]["rollout"])
    assert base.shape == (10, 6, 32, 36)
    ids = [b["id"] for b in js["branches"]]
    assert ids == ["warm", "stall", "nothing"]
    warm = js["branches"][0]
    roll, diff = _decode(warm["rollout"]), _decode(warm["diff"])
    np.testing.assert_allclose(diff, roll - base, atol=1e-3)
    cert = warm["causality"]
    for k in ("nonzero", "localized", "propagates", "stable", "no_teleport", "near_frac_day1", "front_radius_cells", "points"):
        assert k in cert
    assert cert["nonzero"] and cert["localized"]
    null = js["branches"][2]
    assert np.abs(_decode(null["diff"])).max() == 0.0 and null["causality"]["nonzero"] is False
    assert js["inference_ms"] >= 0
    json.loads(r.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))  # no NaN/Infinity tokens


@pytest.mark.parametrize("bad", [
    {"branches": "warm"},
    {"branches": [{"id": "x", "shock": {"preset": "tsunami"}}]},
    {"branches": [{"id": "x", "shock": {"components": [{"shape": "box", "box": [1, 2], "channel": "t2m", "amount": 1}]}}]},
    {"branches": [{"id": f"b{i}", "shock": {"preset": "null"}} for i in range(40)]},
])
def test_multiverse_bad_requests_422(client, bad):
    r = client.post("/v1/multiverse", json=_body(make_state(6), **bad))
    assert r.status_code == 422 and "error" in r.json()


def test_impact_endpoint_from_state_and_from_rollout(client, twin):
    st = make_state(8)
    r = client.post("/v1/impact", json=_body(st, format="list", lenses=["heat", "wind"]))
    assert r.status_code == 200
    js = r.json()
    assert set(js["summary"]) == {"heat", "wind"} and set(js["maps"]) == {"heat", "wind"}
    assert np.asarray(js["maps"]["wind"]).shape == (32, 36)
    roll = twin.simulate(st, DOY, 10, None)
    r2 = client.post("/v1/impact", json={"rollout": roll.tolist(), "doy_sincos": DOY, "lenses": ["wind"], "format": "list"})
    assert r2.status_code == 200
    assert r2.json()["summary"]["wind"]["gwh_total"] == pytest.approx(js["summary"]["wind"]["gwh_total"], rel=1e-3)
    assert client.post("/v1/impact", json=_body(st, lenses=["tsunami"])).status_code == 422


def test_multiverse_returns_impact_deltas(client):
    body = _body(make_state(9), format="b64", branches=[{"id": "stall", "shock": {"preset": "monsoon_stall"}}],
                 **{"return": ["causality", "impact"]})
    js = client.post("/v1/multiverse", json=body).json()
    assert set(js["base"]["impact"]) == {"heat", "kharif", "wind", "flood"}
    br = js["branches"][0]
    assert set(br["impact"]) == set(br["impact_delta"]) == {"heat", "kharif", "wind", "flood"}
    assert "rollout" not in br and "diff" not in br  # only what was asked for
    assert isinstance(br["impact_delta"]["wind"]["gwh_total"], float)


def test_v1_simulate_bad_format_422(client):
    r = client.post("/v1/simulate", json=_body(make_state(7), format="xml"))
    assert r.status_code == 422
