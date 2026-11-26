"""strata.model: Strata-Core network (bounded receptive field, constraints, determinism, speed)."""
from __future__ import annotations

import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.core.normalize import Stats  # noqa: E402
from strata.model.core import CoreConfig, StrataCore, network_receptive_field, receptive_field  # noqa: E402

from .conftest import STATS_PATH, make_state  # noqa: E402

pytestmark = pytest.mark.model
TINY = CoreConfig(c0=16, c1=32, n_a=2, n_b=2, n_c=2, embed_ch=4)


def build(cfg=TINY, seed=0):
    torch.manual_seed(seed)
    st = Stats.from_json(STATS_PATH)
    th = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    data = np.stack([make_state(i, 1)[0] for i in range(50)])
    clim = HarmonicClimatology.fit(data, th, n_harmonics=2)
    static = np.stack([np.ones((32, 36)), np.linspace(0, 3000, 36)[None].repeat(32, 0)]).astype("f4")
    sigma = np.array([1.0, 5.6, 1.0, 1.0, 200.0, 3.5], "f4")
    return StrataCore(cfg, st.mean, st.std, sigma, clim.coeffs, static).eval()


def hist(batch=2, seed=0):
    return torch.tensor(np.stack([make_state(seed + b) for b in range(batch)]))


def randomize_head(m, scale=0.5):
    with torch.no_grad():
        m.head.weight.normal_(0, scale)


def test_config_roundtrip():
    cfg = CoreConfig(c0=32, n_b=3)
    assert CoreConfig.from_dict(cfg.to_dict()) == cfg


def test_receptive_field_budget_default():
    cfg = CoreConfig()
    assert network_receptive_field(cfg) == 11
    assert receptive_field(cfg) == network_receptive_field(cfg) + int(np.ceil(cfg.adv_max_cells)) + 1
    assert receptive_field(cfg) <= 16


def test_shapes_and_rollout():
    m = build()
    x = hist()
    th = torch.tensor([1.0, 2.0])
    nxt, logit = m.step(x, th)
    assert nxt.shape == (2, 6, 32, 36) and logit.shape == (2, 32, 36)
    out, logits = m.rollout(x, th, steps=5)
    assert out.shape == (2, 5, 6, 32, 36) and logits.shape == (2, 5, 32, 36)
    assert torch.isfinite(out).all()


def test_initial_model_is_persistence_for_smooth_channels():
    m = build()
    x = hist()
    nxt, _ = m.step(x, torch.tensor([1.0, 2.0]))
    for c in (0, 2, 3, 4, 5):
        np.testing.assert_allclose(nxt[:, c].detach().numpy(), x[:, -1, c].numpy(), rtol=1e-4, atol=1e-2)


def test_rain_and_moisture_never_negative_even_with_wild_weights():
    m = build()
    randomize_head(m, scale=3.0)
    with torch.no_grad():
        out, _ = m.rollout(hist(), torch.tensor([1.0, 2.0]), steps=6)
    assert float(out[:, :, 1].min()) >= 0.0 and float(out[:, :, 5].min()) >= 0.0
    assert torch.isfinite(out).all()


def test_deterministic():
    m = build()
    randomize_head(m)
    x = hist()
    a, _ = m.rollout(x, torch.tensor([1.0, 2.0]), 4)
    b, _ = m.rollout(x, torch.tensor([1.0, 2.0]), 4)
    assert torch.equal(a, b)


def test_jacobian_support_stays_inside_receptive_field():
    """Perturbing the input can only affect outputs within the computed radius: shocks cannot teleport."""
    m = build(seed=1).double()
    randomize_head(m)
    x = hist(1).double().requires_grad_(True)
    nxt, _ = m.step(x, torch.tensor([2.0], dtype=torch.float64))
    i0, j0 = 16, 18
    nxt[0, :, i0, j0].sum().backward()
    g = x.grad.abs().sum(dim=(0, 1, 2)).numpy()  # [32, 36]
    ii, jj = np.nonzero(g)
    cheb = np.maximum(np.abs(ii - i0), np.abs(jj - j0))
    assert cheb.max() <= receptive_field(TINY), cheb.max()
    assert cheb.max() >= 3  # the network really does use neighbours


def test_gradients_reach_initial_state_for_the_adjoint():
    m = build()
    randomize_head(m)
    x = hist(1).requires_grad_(True)
    out, _ = m.rollout(x, torch.tensor([1.0]), 3)
    out[0, -1, 1, 13, 7].backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0


def test_default_size_and_cpu_latency():
    m = build(CoreConfig())
    n = sum(p.numel() for p in m.parameters())
    assert 0.5e6 < n < 4e6, n
    torch.set_num_threads(4)
    x = hist(1)
    with torch.inference_mode():
        m.rollout(x, torch.tensor([1.0]), 2)  # warm-up
        t0 = time.perf_counter()
        m.rollout(x, torch.tensor([1.0]), 10)
        dt = time.perf_counter() - t0
    assert dt < 1.0, dt


def test_physics_flag_zeroes_the_physics_features():
    """Ablation switch: physics=False keeps the input layout but feeds zeros where the physics features were."""
    import numpy as np
    import torch

    from strata.model.core import N_PHYS_FEATS, CoreConfig, StrataCore

    rng = np.random.default_rng(0)
    mean = np.array([295, 4, 2, 1, 100500, 35], "f4")
    std = np.array([13, 7, 3, 2.4, 600, 20], "f4")
    clim = np.zeros((3, 6, 32, 36), "f4")
    clim[0] = mean[:, None, None]
    static = np.stack([np.ones((32, 36)), np.zeros((32, 36))]).astype("f4")
    hist = torch.tensor(mean[None, None, :, None, None] + rng.normal(size=(1, 3, 6, 32, 36)) * std[None, None, :, None, None], dtype=torch.float32)
    th = torch.tensor([1.0])
    tiny = {"c0": 16, "c1": 32, "n_a": 1, "n_b": 1, "n_c": 1, "embed_ch": 4}
    start = 18 + 3 + 6 + 12
    on = StrataCore(CoreConfig.from_dict(tiny), mean, std, [1, 5, 1, 1, 200, 3.5], clim, static).features(hist, th)
    off = StrataCore(CoreConfig.from_dict({**tiny, "physics": False}), mean, std, [1, 5, 1, 1, 200, 3.5], clim, static).features(hist, th)
    assert on.shape == off.shape
    assert off[:, start:start + N_PHYS_FEATS].abs().max() == 0 and on[:, start:start + N_PHYS_FEATS].abs().max() > 0
    torch.testing.assert_close(on[:, :start], off[:, :start])
