"""Export the Studio scenario pack: curated, data-driven event windows from the 2005-2021 training archive.

  python scripts/export_scenarios.py                       # -> dashboard/public/scenarios/{index.json, *.bin}

Demo initial conditions only: serve.py never reads them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata.core.climatology import HarmonicClimatology  # noqa: E402
from strata.core.normalize import Stats  # noqa: E402
from strata.data.loader import DEFAULT_PATH, load_archive  # noqa: E402
from strata.data.scenarios import export_scenarios  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    ap.add_argument("--out", default=str(ROOT / "dashboard" / "public" / "scenarios"))
    ap.add_argument("--years", type=int, nargs=2, default=[2005, 2021])
    ap.add_argument("--per-category", type=int, default=5)
    a = ap.parse_args(argv)
    arc = load_archive(a.data)
    art = Path(a.artifacts)
    idx = export_scenarios(arc, HarmonicClimatology.load(art / "clim_harmonics.npy"), Stats.from_json(art / "stats.json"),
                           a.out, years=tuple(a.years), per_category=a.per_category)
    for s in idx["scenarios"]:
        print(f"  {s['category']:<20} peak {s['peak']}  score {s['score']}")
    print(f"wrote {len(idx['scenarios'])} scenarios to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
