"""Fit the Strata-Ens B-matrix for an exported twin and write <artifacts>/bmatrix.npz.

  python scripts/fit_ensemble.py --artifacts runs/core_v1/export          # EOFs on 2005-2018, gamma on 2019
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata.data.dataset import make_window, window_starts  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.engine.twin import load_twin  # noqa: E402
from strata.eval.ensemble_fit import calibrate_gamma, fit_bmatrix, one_day_errors  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--eof-years", type=int, nargs=2, default=[2005, 2018])
    ap.add_argument("--val-years", type=int, nargs=2, default=[2019, 2019])
    ap.add_argument("--n-eof", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--modes", type=int, default=32)
    ap.add_argument("--max-gamma", type=float, default=3.0,
                    help="cap: at 3 the perturbation rms per channel matches one typical day-to-day change; larger "
                         "values only inflate initial states beyond what is plausible (model error is not sampled)")
    a = ap.parse_args(argv)
    t0 = time.time()
    art = Path(a.artifacts)
    twin = load_twin(art)
    arc = load_archive(a.data)
    std = twin.artifacts.stats.std
    rng = np.random.default_rng(0)
    eof_starts = rng.choice(window_starts(arc, *a.eof_years, 3, 10), size=a.n_eof, replace=False)
    errs = one_day_errors(twin, [make_window(arc, int(s)) for s in eof_starts], std)
    b = fit_bmatrix(errs, k=a.modes)
    var = b.sqrt_lambda.astype("f8") ** 2
    total = float(((errs - errs.mean(0)) ** 2).reshape(len(errs), -1).sum(1).mean())
    print(f"twin {twin.name}: {a.modes} EOFs explain {100 * var.sum() / total:.1f}% of 1-day error variance")
    val = window_starts(arc, *a.val_years, 3, 10)
    val_starts = val[np.linspace(0, len(val) - 1, a.n_val).astype(int)]
    grid = [g for g in (0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0) if g <= a.max_gamma]
    gamma, trace = calibrate_gamma(twin, b, [make_window(arc, int(s)) for s in val_starts], std, gammas=grid)
    for t in trace:
        print(f"  gamma {t['gamma']:.2f}: day-4 spread/skill {t['ratio']:.2f}")
    b.save(art / "bmatrix.npz")
    print(f"gamma = {gamma}; wrote {art / 'bmatrix.npz'} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
