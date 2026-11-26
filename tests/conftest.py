"""Shared fixtures. Nothing here needs the dataset or trained weights."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATS_PATH = ROOT / "artifacts" / "stats.json"
DATA_PATH = ROOT / "data" / "india_climate_train.nc"


def make_state(seed: int = 0, days: int = 3) -> np.ndarray:
    """Plausible physical state [days, 6, 32, 36], the same recipe as the kit's schema validator."""
    r = np.random.default_rng(seed)
    base = np.array([295.0, 4.0, 2.0, 1.0, 100500.0, 35.0], "f4")[:, None, None]
    scale = np.array([3, 3, 2, 2, 300, 8], "f4")[:, None, None]
    st = (base + r.normal(0, 1, (days, 6, 32, 36)) * scale).astype("f4")
    st[:, 1] = np.abs(st[:, 1])
    st[:, 5] = np.abs(st[:, 5])
    return st


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def stats_dict() -> dict:
    return json.loads(STATS_PATH.read_text())


@pytest.fixture(scope="session")
def std(stats_dict) -> np.ndarray:
    return np.asarray(stats_dict["std"], "f4")


@pytest.fixture
def state() -> np.ndarray:
    return make_state(0)


@pytest.fixture(scope="session")
def kit():
    """The organiser kit is a dev-only oracle; tests that need it skip if it is not installed."""
    return pytest.importorskip("monsoon_r1")


@pytest.fixture(scope="session")
def tiny_artifacts(tmp_path_factory) -> Path:
    """A complete, synthetic artifact directory so engine and API tests never depend on the dataset."""
    from strata.core.climatology import HarmonicClimatology
    from strata.core.normalize import Stats
    from strata.engine.artifacts import write_artifacts

    out = tmp_path_factory.mktemp("artifacts")
    rng = np.random.default_rng(1)
    n = 730
    thetas = 2 * np.pi * (np.arange(n) % 365 + 1) / 365.0
    base = np.array([295.0, 4.0, 2.0, 1.0, 100500.0, 35.0])[None, :, None, None]
    amp = np.array([5.0, 3.0, 1.0, 1.0, 400.0, 10.0])[None, :, None, None]
    data = base + amp * np.sin(thetas)[:, None, None, None] + rng.normal(0, 1, (n, 6, 32, 36)) * amp * 0.2
    data[:, 1] = np.abs(data[:, 1])
    clim = HarmonicClimatology.fit(data.astype("f4"), thetas, n_harmonics=3)
    stats = Stats.from_json(STATS_PATH)
    static = np.stack([np.ones((32, 36)), np.zeros((32, 36))]).astype("f4")
    damping = {"kappa": 0.15, "r": [[0.8 ** k] * 6 for k in range(1, 16)]}
    write_artifacts(out, stats=stats, clim=clim, static=static, damping=damping)
    return out


@pytest.fixture(scope="session")
def twin(tiny_artifacts):
    from strata.engine.twin import load_twin

    return load_twin(tiny_artifacts)


@pytest.fixture
def client(twin):
    from fastapi.testclient import TestClient

    from strata.api.app import create_app

    return TestClient(create_app(twin))
