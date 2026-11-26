"""FastAPI app: the organiser contract (POST /health, POST /simulate) on top of a single TwinRuntime.

Hot path: raw JSON parse (no Pydantic over 69k floats), manual json.dumps with allow_nan=False (bypasses
jsonable_encoder, can never emit invalid JSON), and a lock so concurrent Studio calls never oversubscribe torch.
"""
from __future__ import annotations

import json
import logging
import threading
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from ..core.contract import ContractError, encode_rollout, parse_simulate
from ..engine.twin import TwinRuntime
from .v1 import register_v1

log = logging.getLogger("strata.api")


def _json(payload: dict, status: int = 200) -> Response:
    return Response(content=json.dumps(payload, allow_nan=False, separators=(",", ":")), status_code=status,
                    media_type="application/json")


def create_app(twin: TwinRuntime) -> FastAPI:
    app = FastAPI(title="Strata Climate Digital Twin", version="0.1.0", docs_url="/docs", redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])
    lock = threading.Lock()
    app.state.twin = twin

    @app.post("/health")
    @app.get("/health")
    def health():
        return {"status": "ready", "model_name": twin.name}

    @app.post("/simulate")
    async def simulate(request: Request):
        t0 = time.perf_counter()
        try:
            body = json.loads(await request.body())
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "body is not valid JSON"}, status_code=422)
        try:
            req = parse_simulate(body)
        except ContractError as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        try:
            with lock:
                out = twin.simulate(req.init_states, req.doy_sincos, req.steps, req.perturbation)
        except Exception as e:  # last line of defence: report, never crash the process
            log.exception("simulate failed")
            return JSONResponse({"error": f"internal error: {type(e).__name__}"}, status_code=500)
        rollout = encode_rollout(np.asarray(out, np.float32))
        return _json({"rollout": rollout, "inference_ms": float((time.perf_counter() - t0) * 1000.0)})

    register_v1(app, twin, lock)
    return app
