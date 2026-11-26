"""End to end: boot serve.py exactly as the organisers do and run the kit's schema validator against it.

Contains the route string, so it is an inference seed for the scanner: keep it clean.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time

import numpy as np
import pytest
import requests

from .conftest import ROOT, make_state

pytestmark = pytest.mark.e2e


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "serve.py", "--port", str(port)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            if requests.post(url + "/health", timeout=2).json().get("status") == "ready":
                break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("server never became ready")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def test_kit_schema_validator_passes(kit, server):
    from monsoon_r1.schema_validator import main

    assert main([server]) == 0


def test_wall_time_well_under_limit(server):
    body = {"init_states": make_state(3).tolist(), "doy_sincos": [0.42, -0.91], "steps": 10, "perturbation": None}
    t0 = time.perf_counter()
    r = requests.post(server + "/simulate", json=body, timeout=10)
    wall = time.perf_counter() - t0
    assert r.status_code == 200 and np.asarray(r.json()["rollout"]).shape == (10, 6, 32, 36)
    assert wall < 1.5, wall
