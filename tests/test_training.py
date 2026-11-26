"""strata.train: metric-aligned loss, trainer (Stage A + rollout curriculum), export, and the engine's neural loader."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.core.normalize import Stats  # noqa: E402
from strata.data.train_stats import compute_train_stats  # noqa: E402
from strata.model.core import CoreConfig, StrataCore  # noqa: E402
from strata.train.losses import MetricLoss  # noqa: E402
from strata.train.trainer import TrainConfig, Trainer  # noqa: E402

from .conftest import STATS_PATH  # noqa: E402
from .synthetic import synthetic_archive  # noqa: E402

pytestmark = pytest.mark.model
TINY = {"c0": 16, "c1": 32, "n_a": 1, "n_b": 1, "n_c": 1, "embed_ch": 4}


@pytest.fixture(scope="module")
def setup():
    arc = synthetic_archive()
    clim = HarmonicClimatology.fit(arc.data, arc.thetas, n_harmonics=2)
    ts = compute_train_stats(arc, (2001, 2002), clim, max_lead=10)
    return arc, clim, Stats.from_json(STATS_PATH), ts


# ---------------------------------------------------------------- loss
def test_loss_zero_for_perfect_and_one_at_reference_error():
    w = np.ones((10, 6))
    loss = MetricLoss(w, lead_boost=1.0, bce_weight=0.0)
    true = torch.rand(2, 3, 6, 32, 36)
    zero, _ = loss(true, torch.zeros(2, 3, 32, 36), true)
    assert float(zero) == pytest.approx(0.0, abs=1e-9)
    # an error whose lat-weighted MSE equals 1/w (= the reference) everywhere gives exactly 1
    one, parts = loss(true + 1.0, torch.zeros(2, 3, 32, 36), true)
    assert float(one) == pytest.approx(1.0, rel=1e-5) and parts["skill"] == pytest.approx(1.0, rel=1e-5)


def test_loss_lead_boost_and_bce():
    w = np.ones((10, 6))
    true = torch.zeros(1, 8, 6, 32, 36)
    true[:, :, 1] = 20.0
    pred = true.clone()
    pred[:, 3] += 1.0  # error only at lead 4 (boosted)
    plain, _ = MetricLoss(w, lead_boost=1.0, bce_weight=0.0)(pred, torch.zeros(1, 8, 32, 36), true)
    boosted, _ = MetricLoss(w, lead_boost=2.0, bce_weight=0.0)(pred, torch.zeros(1, 8, 32, 36), true)
    assert float(boosted) > float(plain)
    good, p_good = MetricLoss(w, bce_weight=1.0)(true, torch.full((1, 8, 32, 36), 8.0), true)
    bad, p_bad = MetricLoss(w, bce_weight=1.0)(true, torch.full((1, 8, 32, 36), -8.0), true)
    assert p_good["bce"] < 0.01 < p_bad["bce"]


def test_model_can_fit_a_batch(setup):
    arc, clim, stats, ts = setup
    torch.manual_seed(0)
    m = StrataCore(CoreConfig.from_dict(TINY), stats.mean, stats.std, ts["sigma_delta"], clim.coeffs, arc.static)
    loss = MetricLoss(ts["loss_weights"])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    s = np.arange(100, 104)
    x = torch.tensor(np.stack([arc.data[i:i + 3] for i in s]))
    y = torch.tensor(np.stack([arc.data[i + 3:i + 5] for i in s]))
    th = torch.tensor(arc.thetas[s + 2], dtype=torch.float32)
    first = None
    for _ in range(80):
        out, lg = m.rollout(x, th, 2)
        val, _ = loss(out, lg, y)
        first = float(val.detach()) if first is None else first
        opt.zero_grad()
        val.backward()
        opt.step()
    assert float(val.detach()) < 0.8 * first


def test_checkpointed_rollout_matches_plain_outputs_and_grads(setup):
    """Gradient checkpointing (memory for long BPTT rollouts) must not change outputs or gradients."""
    from strata.train.trainer import rollout_checkpointed

    arc, clim, stats, ts = setup
    torch.manual_seed(0)
    m = StrataCore(CoreConfig.from_dict(TINY), stats.mean, stats.std, ts["sigma_delta"], clim.coeffs, arc.static)
    s = np.arange(50, 52)
    x = torch.tensor(np.stack([arc.data[i:i + 3] for i in s]))
    th = torch.tensor(arc.thetas[s + 2], dtype=torch.float32)
    grads = []
    for fn in (m.rollout, lambda a, b, k: rollout_checkpointed(m, a, b, k)):
        m.zero_grad()
        out, lg = fn(x, th, 4)
        (out[:, :, 0].mean() + out[:, :, 1].mean() + lg.mean()).backward()
        grads.append((out.detach(), lg.detach(), [p.grad.clone() for p in m.parameters() if p.grad is not None]))
    (o1, l1, g1), (o2, l2, g2) = grads
    torch.testing.assert_close(o1, o2)
    torch.testing.assert_close(l1, l2)
    assert len(g1) == len(g2) > 0
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_trainer_uses_checkpointing_from_threshold(setup, tmp_path):
    arc, clim, stats, ts = setup
    cfg = TrainConfig(name="ck", model=TINY, train_years=(2001, 2002), val_years=(2003, 2003), batch=2,
                      stage_a_epochs=0, stage_b=[], device="cpu", grad_ckpt_min_k=4)
    tr = Trainer(cfg, arc, clim, stats, ts, tmp_path, log=lambda *_: None)
    assert not tr.use_checkpointing(2) and tr.use_checkpointing(4) and tr.use_checkpointing(10)
    x, y, th = tr._batch(tr.sampler.sample(2, tr.rng), 4)
    out, lg = tr.rollout(x, th, 4)
    assert out.shape == y.shape and lg.shape == (2, 4, 32, 36)


# ---------------------------------------------------------------- trainer + export + engine loader
@pytest.fixture(scope="module")
def trained(setup, tmp_path_factory):
    arc, clim, stats, ts = setup
    out = tmp_path_factory.mktemp("run")
    cfg = TrainConfig(name="tiny", model=TINY, train_years=(2001, 2002), val_years=(2003, 2003), batch=4,
                      stage_a_epochs=1, stage_b=[[2, 1, 3e-4]], iters_per_epoch=3, val_stride=40, device="cpu",
                      warmup_iters=1)
    tr = Trainer(cfg, arc, clim, stats, ts, out)
    summary = tr.fit()
    export_dir = out / "export"
    tr.export(export_dir)
    return tr, summary, export_dir


def test_trainer_runs_both_stages_and_logs(trained):
    tr, summary, _ = trained
    stages = [h["stage"] for h in tr.history]
    assert "A" in stages and "B2" in stages
    assert all(np.isfinite(h["train_loss"]) for h in tr.history)
    assert np.isfinite(summary["best_val"]["ss_pooled"])
    lines = (tr.out_dir / "log.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(tr.history)


def test_trainer_validates_raw_and_ema_and_keeps_the_better(trained):
    tr, summary, _ = trained
    assert all("raw_ss_pooled" in h for h in tr.history)
    best_seen = max(max(h["ss_pooled"], h["raw_ss_pooled"]) for h in tr.history)
    assert summary["best_val"]["source"] in ("ema", "raw")
    assert summary["best_val"]["ss_pooled"] == pytest.approx(best_seen)


@pytest.mark.parametrize("source", ["raw", "ema"])
def test_refit_mode_exports_the_final_weights(setup, tmp_path, source):
    """Final refit (no held-out year): export the end-of-schedule weights from the chosen source, not a val pick."""
    arc, clim, stats, ts = setup
    cfg = TrainConfig(name="refit", model=TINY, train_years=(2001, 2003), val_years=(2003, 2003), batch=2,
                      stage_a_epochs=2, stage_b=[], iters_per_epoch=2, val_stride=60, device="cpu", warmup_iters=1,
                      select="last", final_source=source)
    tr = Trainer(cfg, arc, clim, stats, ts, tmp_path, log=lambda *_: None)
    summary = tr.fit()
    final = (tr.model if source == "raw" else tr.ema.model).state_dict()
    exported = tr.best_model().state_dict()
    for k, v in final.items():
        torch.testing.assert_close(exported[k].cpu(), v.detach().cpu())
    assert summary["best_val"]["source"] == source and summary["best_val"]["stage"] == "A"
    assert summary["best_val"]["epoch"] == 1


def test_best_checkpoint_saved_during_training(trained):
    tr, _, _ = trained
    ck = tr.out_dir / "checkpoint"
    assert (ck / "core.pt").is_file() and (ck / "core.json").is_file()


def test_export_contents(trained):
    _, _, d = trained
    meta = json.loads((d / "core.json").read_text())
    assert meta["model"]["c0"] == 16 and meta["name"].startswith("strata-core")
    assert meta["receptive_field"] >= meta["network_receptive_field"] and meta["params"] > 0
    assert (d / "core.pt").stat().st_size > 1024


def test_engine_loads_exported_core_and_matches_trainer(trained, tiny_artifacts, tmp_path, kit):
    from monsoon_r1.scoring import validity

    from strata.engine.twin import load_twin

    tr, _, d = trained
    art = tmp_path / "art"
    shutil.copytree(tiny_artifacts, art)
    for f in ("core.pt", "core.json"):
        shutil.copy(d / f, art / f)
    twin = load_twin(art)
    assert twin.name.startswith("strata-core")
    init = tr.arc.data[200:203]
    doy = [float(np.sin(tr.arc.thetas[202])), float(np.cos(tr.arc.thetas[202]))]
    out = twin.simulate(init, doy, 10, None)
    assert out.shape == (10, 6, 32, 36) and validity(out, 10) == []
    assert out.tobytes() == twin.simulate(init, doy, 10, np.zeros((6, 32, 36), "f4")).tobytes()
    with torch.no_grad():
        ref, _ = tr.best_model().cpu().rollout(torch.tensor(init[None]), torch.tensor([float(np.arctan2(*doy) % (2 * np.pi))]), 10)
    np.testing.assert_allclose(out, np.clip(ref[0].numpy(), out.min(), out.max()), rtol=1e-4, atol=1e-3)
    assert twin.core.last_p_heavy.shape == (10, 32, 36)


def test_stage_a_checkpoint_is_saved_when_asked(setup, tmp_path):
    arc, clim, stats, ts = setup
    cfg = TrainConfig(name="sa", model=TINY, train_years=(2001, 2002), val_years=(2003, 2003), batch=2, stage_a_epochs=1,
                      stage_b=[[2, 1, 3e-4]], iters_per_epoch=2, val_stride=60, device="cpu", warmup_iters=1,
                      save_stage_a=True)
    tr = Trainer(cfg, arc, clim, stats, ts, tmp_path, log=lambda *_: None)
    tr.fit()
    d = tmp_path / "stage_a"
    assert (d / "core.pt").is_file() and json.loads((d / "core.json").read_text())["best_val"]["stage"] == "A"


def test_plain_mse_switch_uses_uniform_z_weights(setup, tmp_path):
    """Ablation D: plain z-scored MSE (1/std^2, equal for every lead) instead of metric-aligned weights."""
    arc, clim, stats, ts = setup
    cfg = TrainConfig(name="mse", model=TINY, train_years=(2001, 2002), val_years=(2003, 2003), batch=2,
                      stage_a_epochs=0, stage_b=[], device="cpu", plain_mse=True)
    tr = Trainer(cfg, arc, clim, stats, ts, tmp_path, log=lambda *_: None)
    w = tr.loss.w.numpy()
    np.testing.assert_allclose(w, np.broadcast_to(1.0 / np.asarray(stats.std, "f8") ** 2, w.shape), rtol=1e-5)
