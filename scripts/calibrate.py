"""Tune the CSI-aware rain calibration for an exported neural core and write <artifacts>/calibration.json.

  python scripts/calibrate.py --artifacts runs/core_v1/export                  # dev: tune on 2019 (validation)
  python scripts/calibrate.py --artifacts artifacts --years 2019 2021          # final: tune on the late years

Windows: every `--stride`-th window in the tuning years plus the data-driven event windows found there (the
hidden suite is all extremes). The climatology reference excludes the tuning years.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.data.dataset import make_window, window_starts  # noqa: E402
from strata.data.events import find_events  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.engine.calibration import RainCalibration  # noqa: E402
from strata.engine.twin import load_twin  # noqa: E402
from strata.eval import grader as GR  # noqa: E402
from strata.eval.calibrate import collect, evaluate_calibration, tune  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--years", type=int, nargs=2, default=[2019, 2019])
    ap.add_argument("--clim-years", type=int, nargs=2, default=[2005, 2018])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--event-copies", type=int, default=3, help="weight of each event window (it is repeated)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="report only, do not write calibration.json")
    a = ap.parse_args(argv)
    t0 = time.time()

    art = Path(a.artifacts)
    twin = load_twin(art)
    if not twin.name.startswith("strata-core"):
        print(f"{art} does not hold a neural core (twin is {twin.name}): nothing to calibrate")
        return 2
    arc = load_archive(a.data)
    ty = tuple(a.years)
    clim366 = GR.kit_reference_climatology(arc, tuple(a.clim_years))
    wins = [make_window(arc, int(s)) for s in window_starts(arc, ty[0], ty[1], 3, 10)[::a.stride]]
    events = find_events(arc, HarmonicClimatology.load(art / "clim_harmonics.npy"), ty)
    ev = [make_window(arc, e.t0 - 2, name=e.name, category=e.category) for e in events]
    print(f"twin {twin.name} | {len(wins)} windows + {len(ev)} events x{a.event_copies} in {ty}")

    data = collect(twin, wins + ev * a.event_copies, clim366)
    base = evaluate_calibration(RainCalibration.identity(), data)
    cal, trace = tune(data, rounds=a.rounds)
    best = evaluate_calibration(cal, data)
    for t in trace:
        print(f"  round {t['round']} lead {t['lead']}: (tau_up, tau_down, eps) = {t['params']}  objective {t['objective']:.2f}")
    for tag, r in (("uncalibrated", base), ("calibrated", best)):
        print(f"{tag:>13}: SS pooled {r['mean_ss_pooled']:.4f}  per-lead {r['mean_ss_per_lead']:.4f}  "
              f"CSI skill {r['mean_csi_skill']:.4f}  points pooled {r['points_pooled']:.1f}/45  per-lead {r['points_per_lead']:.1f}/45")
    cal.meta.update({"tuning_years": list(ty), "clim_years": a.clim_years, "n_windows": len(wins), "n_events": len(ev)})
    if not a.dry_run:
        cal.save(art / "calibration.json")
        print(f"wrote {art / 'calibration.json'}")
    print(json.dumps({"tau_up": cal.tau_up.round(3).tolist(), "tau_down": cal.tau_down.round(3).tolist(),
                      "eps": cal.eps.round(3).tolist()}))
    print(f"{time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
