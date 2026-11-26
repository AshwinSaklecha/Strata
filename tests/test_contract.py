"""strata.core.contract: request parsing and validation (pure functions, no HTTP)."""
from __future__ import annotations

import base64

import numpy as np
import pytest

from strata.core.contract import MAX_STEPS, ContractError, decode_array, encode_rollout, parse_simulate

from .conftest import make_state


def _b64(a):
    a = np.ascontiguousarray(a, dtype="<f4")
    return {"b64": base64.b64encode(a.tobytes()).decode(), "shape": list(a.shape)}


def _body(state, **kw):
    b = {"init_states": state.tolist(), "doy_sincos": [0.42, -0.91], "steps": 10, "perturbation": None}
    b.update(kw)
    return b


def test_parse_lists(state):
    req = parse_simulate(_body(state))
    assert req.init_states.shape == (3, 6, 32, 36) and req.init_states.dtype == np.float32
    assert req.steps == 10 and req.perturbation is None
    np.testing.assert_allclose(req.doy_sincos, [0.42, -0.91])


def test_parse_b64_and_perturbation(state):
    pert = np.ones((6, 32, 36), "f4")
    req = parse_simulate(_body(state, init_states=_b64(state), perturbation=_b64(pert)))
    np.testing.assert_array_equal(req.init_states, state)
    np.testing.assert_array_equal(req.perturbation, pert)


def test_missing_perturbation_key_means_none(state):
    b = _body(state)
    del b["perturbation"]
    assert parse_simulate(b).perturbation is None


@pytest.mark.parametrize("steps", [1, 10, 14, MAX_STEPS])
def test_valid_steps(state, steps):
    assert parse_simulate(_body(state, steps=steps)).steps == steps


@pytest.mark.parametrize("steps", [0, -1, MAX_STEPS + 1, "ten", True, 2.5, None])
def test_invalid_steps(state, steps):
    with pytest.raises(ContractError):
        parse_simulate(_body(state, steps=steps))


def test_integral_float_steps_ok(state):
    assert parse_simulate(_body(state, steps=10.0)).steps == 10


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.pop("init_states"),
        lambda b: b.pop("doy_sincos"),
        lambda b: b.pop("steps"),
        lambda b: b.__setitem__("init_states", b["init_states"][:2]),
        lambda b: b.__setitem__("perturbation", np.zeros((5, 32, 36)).tolist()),
        lambda b: b.__setitem__("doy_sincos", [0.1]),
        lambda b: b.__setitem__("doy_sincos", [0.0, 0.0]),
        lambda b: b.__setitem__("init_states", "nope"),
    ],
)
def test_malformed_bodies_raise(state, mutate):
    b = _body(state)
    mutate(b)
    with pytest.raises(ContractError):
        parse_simulate(b)


def test_non_dict_body_raises():
    with pytest.raises(ContractError):
        parse_simulate([1, 2, 3])


def test_decode_array_rejects_bad_b64():
    with pytest.raises(ContractError):
        decode_array({"b64": "!!!", "shape": [6, 32, 36]}, (6, 32, 36))
    with pytest.raises(ContractError):
        decode_array({"b64": base64.b64encode(b"\0" * 8).decode(), "shape": [6, 32, 36]}, (6, 32, 36))
    with pytest.raises(ContractError):
        decode_array({"shape": [6, 32, 36]}, (6, 32, 36))


def test_ragged_list_raises():
    with pytest.raises(ContractError):
        decode_array([[1.0, 2.0], [3.0]], None)


def test_encode_rollout_rounds_and_is_plain_floats():
    x = make_state(1, days=2)
    enc = encode_rollout(x)
    assert isinstance(enc, list) and isinstance(enc[0][0][0][0], float)
    np.testing.assert_allclose(np.asarray(enc, "f4"), x, atol=1e-4, rtol=0)
