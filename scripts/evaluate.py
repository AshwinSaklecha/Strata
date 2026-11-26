"""Projected Stage-1 score for any twin (statistical or neural), using the organiser's own scoring code.

  python scripts/evaluate.py --artifacts runs/dev_artifacts --name baseline
  python scripts/evaluate.py --artifacts artifacts --name core_v1 --random 200

Two suites on the test years (default 2020-2021, unseen by dev artifacts fitted on 2005-2018):
  events  data-driven windows like the hidden suite (onset, heavy rain, heatwave, cyclone, western disturbance),
          with both official shocks and the null shock on every window
  stress  N random windows (forecast skill only) for a low-variance estimate
Writes <out>/grader_report.json and prints the table.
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
from strata.core.normalize import Stats  # noqa: E402
from strata.data.dataset import make_window  # noqa: E402
from strata.data.events import find_events, random_t0s  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.engine.twin import load_twin  # noqa: E402
from strata.eval import grader as GR  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "runs" / "dev_artifacts"))
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--test-years", type=int, nargs=2, default=[2020, 2021])
    ap.add_argument("--clim-years", type=int, nargs=2, default=[2005, 2019],
                    help="years for the organiser-style climatology reference (must exclude the test years)")
    ap.add_argument("--random", type=int, default=100, help="size of the random stress suite (0 = skip)")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--out", default=None, help="output dir (default runs/<name>)")
    ap.add_argument("--no-calibration", action="store_true", help="ablation: switch the rain calibration off")
    ap.add_argument("--no-safety-net", action="store_true", help="ablation: switch the 4-sigma branch safety net off")
    a = ap.parse_args(argv)
    t_start = time.time()

    art = Path(a.artifacts)
    if not (art / "clim_harmonics.npy").is_file():
        print(f"missing {art}: run  python scripts/build_artifacts.py --last-year 2018 --out {art}")
        return 2
    twin = load_twin(art)
    if a.no_calibration:
        from strata.engine.calibration import RainCalibration

        twin.calibration = RainCalibration.identity()
    if a.no_safety_net:
        import strata.engine.twin as T

        _orig = T.limit_response
        T.limit_response = lambda base, branch, std, limit=None: _orig(base, branch, std, 1e9)
    arc = load_archive(a.data)
    std = Stats.from_json(art / "stats.json").std
    ty = tuple(a.test_years)
    clim366 = GR.kit_reference_climatology(arc, tuple(a.clim_years))
    finder_clim = HarmonicClimatology.load(art / "clim_harmonics.npy")

    events = find_events(arc, finder_clim, ty)
    ev_windows = [make_window(arc, e.t0 - 2, name=e.name, category=e.category) for e in events]
    print(f"twin {twin.name} | {len(ev_windows)} event windows in {ty}:")
    for e in events:
        print(f"  {e.category:<20} peak {e.date}  t0 {int(arc.dates[e.t0])}  score {e.score:.2f}")

    report = {"events": GR.evaluate(twin, ev_windows, clim366, std, shock_windows=None)}
    print("\n=== EVENT SUITE (hidden-suite-like windows, shocks on every window) ===")
    print(GR.format_report(report["events"]))

    if a.random > 0:
        rnd = [make_window(arc, int(t0) - 2, name=f"random@{int(arc.dates[t0])}", category="random")
               for t0 in random_t0s(arc, ty, a.random, seed=0)]
        report["stress"] = GR.evaluate(twin, rnd, clim366, std, shock_windows=[])
        print(f"\n=== STRESS SUITE ({len(rnd)} random windows, forecast skill only) ===")
        print(GR.format_report(report["stress"]))

    report["config"] = {"artifacts": str(art), "test_years": list(ty), "clim_years": a.clim_years, "random": a.random,
                        "twin": twin.name, "seconds": round(time.time() - t_start, 1),
                        "calibration": not a.no_calibration and twin.calibration.active, "safety_net": not a.no_safety_net}
    out = Path(a.out) if a.out else ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "grader_report.json").write_text(json.dumps(GR.to_jsonable(report), indent=1, allow_nan=False))
    print(f"\nwrote {out / 'grader_report.json'} ({report['config']['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
