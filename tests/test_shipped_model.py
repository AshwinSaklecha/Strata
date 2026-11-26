"""The model that actually ships in artifacts/ (skips until Phase 2 export): loads, is the neural core, is fast,
valid, deterministic and causal on official shocks."""
from __future__ import annotations

import time

import numpy as np
import pytest

from .conftest import ROOT, make_state

ART = ROOT / "artifacts"
pytestmark = [pytest.mark.model, pytest.mark.skipif(not (ART / "core.pt").is_file(), reason="no shipped neural core yet")]
DOY = [float(np.sin(2 * np.pi * 172 / 365)), float(np.cos(2 * np.pi * 172 / 365))]


@pytest.fixture(scope="module")
def twin():
    from strata.engine.twin import load_twin

    return load_twin(ART)


def test_shipped_twin_is_the_neural_core(twin):
    assert twin.name.startswith("strata-core")


def test_shipped_latency_10_steps_under_1s(twin):
    st = make_state(5)
    twin.simulate(st, DOY, 10, None)
    t0 = time.perf_counter()
    twin.simulate(st, DOY, 10, None)
    assert time.perf_counter() - t0 < 1.0


def test_shipped_validity_null_and_shocks(twin, std, kit):
    from monsoon_r1.scoring import causality_checks, make_shock, validity

    from strata.core.grid import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL

    st = make_state(9)
    base = twin.simulate(st, DOY, 10, None)
    assert validity(base, 10) == []
    assert base.tobytes() == twin.simulate(st, DOY, 10, np.zeros((6, 32, 36), "f4")).tobytes()
    for name, box in (("warm_ocean", BOX_BAY_OF_BENGAL), ("monsoon_stall", BOX_ARABIAN_SEA)):
        sh = twin.simulate(st, DOY, 10, make_shock(name, st[-1], std))
        res = causality_checks(base, sh, box, std)
        assert res["nonzero"] and res["no_teleport"], (name, res)
