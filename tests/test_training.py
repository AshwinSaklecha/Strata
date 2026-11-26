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
