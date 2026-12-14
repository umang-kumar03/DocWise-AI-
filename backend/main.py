"""DocWise AI FastAPI backend.

Run:  uvicorn backend.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

load_dotenv(ROOT / ".env")

from backend.routes.api import router  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
_old_factory = logging.getLogRecordFactory()
_request_id: dict = {"value": "-"}


def _factory(*args, **kwargs):
    rec = _old_factory(*args, **kwargs)
    rec.request_id = _request_id["value"]
    return rec


logging.setLogRecordFactory(_factory)
log = logging.getLogger("docwise.api")

app = FastAPI(title="DocWise AI API", version="1.0.0",
              description="Multimodal document intelligence with hybrid RAG. Send X-Workspace-Id on every call.")


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:12]
    _request_id["value"] = rid
    t = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-Id"] = rid
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code, (time.perf_counter() - t) * 1000)
    return response


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail), "code": f"http_{exc.status_code}"}
    return JSONResponse(status_code=exc.status_code, content={"error": detail.get("message"), "code": detail.get("code"),
                                                              "request_id": _request_id["value"]})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "invalid request", "code": "validation_error",
                                                  "details": jsonable_encoder(exc.errors(), custom_encoder={Exception: str}), "request_id": _request_id["value"]})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={"error": "internal error", "code": "internal_error",
                                                  "request_id": _request_id["value"]})


app.include_router(router, prefix="/api/v1")
