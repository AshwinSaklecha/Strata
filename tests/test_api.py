"""HTTP contract tests via FastAPI TestClient.

This file contains the route string, so the organiser scanner treats it as an inference seed:
keep it free of date literals, plotting libraries and imports of training-side modules.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest

from .conftest import make_state

ROUTE = "/simulate"


def _payload(state, pert=None, steps=10):
    return {"init_states": state.tolist(), "doy_sincos": [0.42, -0.91], "steps": steps,
            "perturbation": None if pert is None else pert.tolist()}


def _b64(a):
    a = np.ascontiguousarray(a, dtype="<f4")
    return {"b64": base64.b64encode(a.tobytes()).decode(), "shape": list(a.shape)}


def test_health_ready(client):
    r = client.post("/health")
    assert r.status_code == 200
    js = r.json()
    assert js["status"] == "ready" and isinstance(js["model_name"], str) and js["model_name"]


def test_simulate_contract_shape_and_timing(client, state):
    r = client.post(ROUTE, json=_payload(state))
    assert r.status_code == 200
    js = json.loads(r.text)  # strict parser: NaN/Inf would not round-trip
    out = np.asarray(js["rollout"], "f4")
    assert out.shape == (10, 6, 32, 36) and np.isfinite(out).all()
    assert isinstance(js["inference_ms"], float) and js["inference_ms"] >= 0
    assert "NaN" not in r.text and "Infinity" not in r.text


@pytest.mark.parametrize("steps", [1, 14])
def test_simulate_steps(client, state, steps):
    r = client.post(ROUTE, json=_payload(state, steps=steps))
    assert r.status_code == 200 and np.asarray(r.json()["rollout"]).shape == (steps, 6, 32, 36)


def test_simulate_accepts_b64(client, state):
    body = _payload(state)
    body["init_states"] = _b64(state)
    body["perturbation"] = _b64(np.zeros((6, 32, 36)))
    assert client.post(ROUTE, json=body).status_code == 200


def test_null_vs_zero_perturbation_identical(client, state):
    a = client.post(ROUTE, json=_payload(state)).json()["rollout"]
    b = client.post(ROUTE, json=_payload(state, pert=np.zeros((6, 32, 36), "f4"))).json()["rollout"]
    assert a == b


def test_perturbation_changes_output(client, state):
    pert = np.zeros((6, 32, 36), "f4")
    pert[0, 10:20, 15:25] = 3.0
    a = np.asarray(client.post(ROUTE, json=_payload(state)).json()["rollout"])
    b = np.asarray(client.post(ROUTE, json=_payload(state, pert=pert)).json()["rollout"])
    assert np.abs(b - a).max() > 1e-3


@pytest.mark.parametrize(
    "body",
    [
        {"doy_sincos": [0.4, -0.9], "steps": 10},
        {"init_states": make_state(0)[:2].tolist(), "doy_sincos": [0.4, -0.9], "steps": 10},
        {"init_states": make_state(0).tolist(), "doy_sincos": [0.4, -0.9], "steps": 0},
        {"init_states": make_state(0).tolist(), "doy_sincos": [0.4, -0.9], "steps": 10, "perturbation": [[1.0]]},
    ],
)
def test_bad_requests_get_422_not_500(client, body):
    r = client.post(ROUTE, json=body)
    assert r.status_code == 422 and "error" in r.json()


def test_non_json_body_gets_422(client):
    r = client.post(ROUTE, content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_cors_allows_local_studio(client, state):
    r = client.post("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
