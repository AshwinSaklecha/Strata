"""Build the shipped, non-neural artifacts from the training archive.

  python scripts/build_artifacts.py                       # fit on 2005-2021 (submission)
  python scripts/build_artifacts.py --last-year 2018 --out runs/dev_artifacts   (dev: keep 2019-21 unseen)

Writes stats.json (organiser values), clim_harmonics.npy, static.npy, damping.json and train_stats.json
(tendency sigma and metric-aligned loss weights for training).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.core.normalize import Stats  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.engine.artifacts import write_artifacts  # noqa: E402
from strata.data.baselines import fit_damping  # noqa: E402
from strata.data.train_stats import compute_train_stats  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--out", default=str(ROOT / "artifacts"))
    ap.add_argument("--stats", default=str(ROOT / "kit" / "stats.json"))
    ap.add_argument("--first-year", type=int, default=2005)
    ap.add_argument("--last-year", type=int, default=2021)
    ap.add_argument("--harmonics", type=int, default=6)
    ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--max-lead", type=int, default=15)
    a = ap.parse_args(argv)
    t0 = time.time()

    arc = load_archive(a.data)
    sel = arc.select_years(a.first_year, a.last_year)
    data, thetas = arc.data[sel], arc.thetas[sel]
    print(f"archive {arc.data.shape}, using years {a.first_year}-{a.last_year}: {len(data)} days")

    clim = HarmonicClimatology.fit(data, thetas, n_harmonics=a.harmonics)
    anom = (data - clim(thetas)).astype(np.float32)
    rms = np.sqrt((anom ** 2).mean(axis=(0, 2, 3)))
    print("anomaly rms per channel:", np.round(rms, 3))

    r = fit_damping(anom, a.kappa, a.max_lead)
    print("retention r[k] (k=1,4,8):", [np.round(r[k - 1], 2).tolist() for k in (1, 4, 8)])

    write_artifacts(Path(a.out), stats=Stats.from_json(a.stats), clim=clim, static=arc.static,
                    damping={"kappa": a.kappa, "r": r, "years": [a.first_year, a.last_year], "harmonics": a.harmonics})

    ts = compute_train_stats(arc, (a.first_year, a.last_year), clim, max_lead=10)
    (Path(a.out) / "train_stats.json").write_text(json.dumps(ts, indent=1))
    print("sigma_delta:", np.round(ts["sigma_delta"], 3).tolist())
    # weights apply to physical-unit MSE; shown here as the effective weight on z-scored MSE (w * std^2), lead-1 mean = 1
    w = np.asarray(ts["loss_weights"]) * np.asarray(Stats.from_json(a.stats).std, "f8") ** 2
    print("effective z-unit loss weights (leads 1/4/8):", [np.round(w[k - 1] / w[0].mean(), 2).tolist() for k in (1, 4, 8)])
    print(f"wrote {a.out} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
