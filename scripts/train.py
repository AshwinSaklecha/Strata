"""Train Strata-Core.

  python scripts/train.py --config configs/core_v1.json                    # dev model: train 2005-2018, val 2019
  python scripts/train.py --config configs/core_v1.json --bench 20         # time 20 iterations per stage, no training

Writes runs/<name>/{config.json, log.jsonl, summary.json} and runs/<name>/export/ = a complete artifacts directory
(core.pt + core.json + the statistical-twin files), ready for scripts/evaluate.py --artifacts runs/<name>/export.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.core.normalize import Stats  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.data.train_stats import compute_train_stats  # noqa: E402
from strata.train.trainer import TrainConfig, Trainer  # noqa: E402

BASE_FILES = ("stats.json", "clim_harmonics.npy", "static.npy", "damping.json", "train_stats.json")


def bench(tr: Trainer, n: int) -> None:
    for k in sorted({1} | {int(s[0]) for s in tr.cfg.stage_b}):
        times = []
        for i in range(n + 2):
            t0 = time.time()
            x, y, th = tr._batch(tr.sampler.sample(tr.cfg.batch, tr.rng), k)
            out, lg = tr.model.rollout(x, th, k)
            loss, _ = tr.loss(out, lg, y)
            tr.opt.zero_grad()
            loss.backward()
            tr.opt.step()
            if tr.device.type == "mps":
                torch.mps.synchronize()
            if i >= 2:
                times.append(time.time() - t0)
        per_epoch = len(tr.sampler.starts) // tr.cfg.batch
        print(f"K={k:2d}: {np.mean(times) * 1000:.0f} ms/iter -> {np.mean(times) * per_epoch / 60:.1f} min/epoch")


def main(argv=None) -> int:
    sys.stdout.reconfigure(line_buffering=True)  # progress lines appear immediately when redirected to a file
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "core_v1.json"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--base-artifacts", default=None, help="statistical-twin files copied into the export dir")
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args(argv)

    cfg_d = json.loads(Path(a.config).read_text())
    if a.name:
        cfg_d["name"] = a.name
    if a.device:
        cfg_d["device"] = a.device
    if a.max_minutes is not None:
        cfg_d["max_minutes"] = a.max_minutes
    cfg = TrainConfig.from_dict(cfg_d)
    out = ROOT / "runs" / cfg.name

    arc = load_archive(a.data)
    sel = arc.select_years(*cfg.train_years)
    clim = HarmonicClimatology.fit(arc.data[sel], arc.thetas[sel], n_harmonics=6)
    ts = compute_train_stats(arc, cfg.train_years, clim, max_lead=10)
    stats = Stats.from_json(ROOT / "kit" / "stats.json")
    tr = Trainer(cfg, arc, clim, stats, ts, out)
    if a.bench:
        bench(tr, a.bench)
        return 0

    summary = tr.fit()
    export = tr.export(out / "export")
    base = Path(a.base_artifacts) if a.base_artifacts else (
        ROOT / "runs" / "dev_artifacts" if cfg.train_years[1] <= 2018 else ROOT / "artifacts")
    for f in BASE_FILES:
        if (base / f).is_file():
            shutil.copy(base / f, export / f)
    print(json.dumps(summary, indent=1))
    print(f"exported {export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
