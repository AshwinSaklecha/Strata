"""strata.eval.ensemble_fit: EOFs of 1-day errors and spread-skill calibration (training side)."""
from __future__ import annotations

import numpy as np
import pytest


def test_fit_bmatrix_recovers_planted_modes():
    from strata.eval.ensemble_fit import fit_bmatrix

    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(6 * 32 * 36, 3)))
    true = q.T                                                     # 3 orthonormal patterns
    amps = rng.normal(size=(400, 3)) * np.array([5.0, 2.0, 1.0])
    errs = (amps @ true + 0.01 * rng.normal(size=(400, 6 * 32 * 36))).reshape(400, 6, 32, 36)
    b = fit_bmatrix(errs, k=4)
    assert b.modes.shape == (4, 6, 32, 36) and np.all(np.diff(b.sqrt_lambda) <= 1e-6)
    flat = b.modes.reshape(4, -1)
    np.testing.assert_allclose(flat @ flat.T, np.eye(4), atol=1e-4)
    for m in range(3):                                             # leading EOFs align with the planted patterns
        assert abs(float(flat[m] @ true[m])) > 0.99
    assert b.sqrt_lambda[0] == pytest.approx(5.0, rel=0.15)


def test_spread_skill_ratio_is_one_for_a_perfect_ensemble():
    from strata.eval.ensemble_fit import spread_skill_ratio

    rng = np.random.default_rng(1)
    w, m, n = 300, 8, 50
    truth = rng.normal(size=(w, n))
    members = rng.normal(size=(w, m, n))                          # truth and members drawn from the same distribution
    assert spread_skill_ratio(members, truth) == pytest.approx(1.0, abs=0.05)
    assert spread_skill_ratio(members * 0.3, truth) < 0.6         # under-dispersive
