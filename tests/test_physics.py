"""strata.physics.ops: differentiable sphere operators checked against analytic fields."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strata.core import grid as G  # noqa: E402
from strata.physics import ops as P  # noqa: E402

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def sg():
    return P.SphereGrid(G.LAT, G.LON)


def _lonlat():
    lam = torch.tensor(np.deg2rad(G.LON), dtype=torch.float64)[None, :].expand(32, 36)
    phi = torch.tensor(np.deg2rad(G.LAT), dtype=torch.float64)[:, None].expand(32, 36)
    return lam, phi


def test_ddx_ddy_exact_on_linear_fields(sg):
    lam, phi = _lonlat()
    cos = torch.cos(phi)
    np.testing.assert_allclose(P.ddx(lam[None], sg).numpy()[0], (1 / (P.R_EARTH * cos)).numpy(), rtol=1e-5)
    np.testing.assert_allclose(P.ddy(phi[None], sg).numpy()[0], np.full((32, 36), 1 / P.R_EARTH), rtol=1e-5)


def test_divergence_and_vorticity_analytic(sg):
    lam, phi = _lonlat()
    cos = torch.cos(phi)
    zeros = torch.zeros_like(lam)
    # v * cos(phi) constant and u constant -> divergence exactly 0
    div = P.divergence((zeros + 5.0)[None], (3.0 / cos)[None], sg)
    assert float(div.abs().max()) < 1e-10  # terms are ~1e-6 s^-1; this is round-off
    # u * cos(phi) constant -> vorticity is only dv/dlambda; v = k * lambda -> vorticity = k / (R cos phi)
    k = 2.0
    vort = P.vorticity((4.0 / cos)[None], (k * lam)[None], sg)
    np.testing.assert_allclose(vort.numpy()[0], (k / (P.R_EARTH * cos)).numpy(), rtol=1e-5)


def test_moisture_flux_convergence_units(sg):
    # uniform moisture and zonal wind accelerating eastward: divergence > 0 -> convergence < 0 (mm/day)
    lam, phi = _lonlat()
    q = torch.full((1, 32, 36), 50.0, dtype=torch.float64)
    u = (lam * 10.0)[None]
    v = torch.zeros_like(u)
    mfc = P.moisture_flux_convergence(q, u, v, sg)
    expected = -(50.0 * 10.0 / (P.R_EARTH * torch.cos(phi))) * P.DAY_S
    np.testing.assert_allclose(mfc.numpy()[0], expected.numpy(), rtol=1e-5)


def test_semi_lagrangian_preserves_constants(sg):
    f = torch.full((2, 3, 32, 36), 7.5)
    u = torch.randn(2, 32, 36) * 8
    v = torch.randn(2, 32, 36) * 8
    out = P.semi_lagrangian(f, u, v, sg, alpha=torch.ones(3), max_cells=4.0)
    np.testing.assert_allclose(out.numpy(), 7.5, rtol=1e-5)


def test_semi_lagrangian_exact_one_cell_shifts(sg):
    f = torch.randn(1, 1, 32, 36, dtype=torch.float64)
    cos = torch.tensor(np.cos(np.deg2rad(G.LAT)), dtype=torch.float64)[:, None].expand(32, 36)
    u_one = (P.R_EARTH * cos * P.DEG / P.DAY_S)[None]  # exactly one cell per day eastward at every latitude
    zero = torch.zeros_like(u_one)
    east = P.semi_lagrangian(f, u_one, zero, sg, alpha=torch.ones(1, dtype=torch.float64), max_cells=4.0)
    np.testing.assert_allclose(east[0, 0, :, 1:].numpy(), f[0, 0, :, :-1].numpy(), atol=1e-6)  # float32 grid buffers (MPS has no float64)
    v_one = torch.full_like(u_one, P.R_EARTH * P.DEG / P.DAY_S)
    north = P.semi_lagrangian(f, zero, v_one, sg, alpha=torch.ones(1, dtype=torch.float64), max_cells=4.0)
    np.testing.assert_allclose(north[0, 0, 1:, :].numpy(), f[0, 0, :-1, :].numpy(), atol=1e-6)


def test_semi_lagrangian_displacement_is_capped(sg):
    f = torch.zeros(1, 1, 32, 36)
    f[0, 0, 16, 5] = 1.0
    huge = torch.full((1, 32, 36), 200.0)  # would be ~150 cells/day
    out = P.semi_lagrangian(f, huge, torch.zeros_like(huge), sg, alpha=torch.ones(1), max_cells=4.0)
    cols = torch.nonzero(out[0, 0, 16] > 1e-6).flatten().tolist()
    assert cols and max(cols) <= 5 + 4 + 1


def test_operators_are_differentiable(sg):
    u = torch.randn(1, 32, 36, requires_grad=True)
    v = torch.randn(1, 32, 36, requires_grad=True)
    q = torch.rand(1, 32, 36) * 50
    f = torch.randn(1, 2, 32, 36, requires_grad=True)
    loss = P.moisture_flux_convergence(q, u, v, sg).pow(2).mean() + P.vorticity(u, v, sg).pow(2).mean() * 1e10 \
        + P.semi_lagrangian(f, u, v, sg, alpha=torch.ones(2), max_cells=4.0).pow(2).mean()
    loss.backward()
    for t in (u, v, f):
        assert t.grad is not None and torch.isfinite(t.grad).all() and float(t.grad.abs().sum()) > 0
    assert math.isfinite(float(loss.detach()))
