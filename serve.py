"""Strata contract server. The organisers run exactly:  python serve.py --port 8000

Serves POST /health and POST /simulate (plus the Studio engine API) on 0.0.0.0, fully offline.
Weights and static artifacts load once from ./artifacts next to this file; nothing is downloaded.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from strata.api.app import create_app
from strata.engine.twin import load_twin

ROOT = Path(__file__).resolve().parent
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

app = create_app(load_twin(ROOT / "artifacts"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Strata Climate Digital Twin server")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
