"""Training-side fitting of the statistical twin."""
from __future__ import annotations

import numpy as np
import pytest

from strata.data.baselines import fit_damping


def test_fit_damping_recovers_ar1_retention():
    rng = np.random.default_rng(0)
    phi = np.array([0.9, 0.5, 0.8, 0.7, 0.75, 0.85])
    n = 3000
    a = np.zeros((n, 6, 32, 36), "f4")
    for t in range(1, n):
        a[t] = phi[:, None, None] * a[t - 1] + rng.normal(0, 1, (6, 32, 36)).astype("f4")
    r = np.asarray(fit_damping(a, kappa=0.0, max_lead=4))
    np.testing.assert_allclose(r[0], phi, atol=0.02)
    np.testing.assert_allclose(r[3], phi ** 4, atol=0.03)


def test_fit_damping_is_clipped_to_unit_interval():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (200, 6, 32, 36)).astype("f4")
    r = np.asarray(fit_damping(a, kappa=0.1, max_lead=3))
    assert r.shape == (3, 6) and r.min() >= 0.0 and r.max() <= 1.0


@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.25])
def test_diffusion_preserves_constant_fields(kappa):
    from strata.engine.baseline import diffuse

    f = np.full((6, 32, 36), 7.0)
    np.testing.assert_allclose(diffuse(f, kappa), f)
