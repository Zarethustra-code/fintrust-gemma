"""FinTrust Gemma — FastAPI entry point.

Thin HTTP layer over the pipeline in ``service.py``. Endpoints:

* ``GET  /health``           — liveness + configuration (which Gemma backend, etc.)
* ``GET  /ui`` / ``GET /``    — the single-page dashboard
* ``POST /analyze``          — upload documents -> full FinTrust report
* ``POST /extract``          — upload documents -> extraction only (no score)
* ``POST /score``            — score a caller-supplied normalized profile
* ``POST /demo``             — analyze a bundled sample business (no upload)
* ``GET  /demo/businesses``  — list the bundled demo businesses (for the selector)

The pipeline is synchronous and partly CPU-bound (document parsing, scikit-learn,
and — with a real model — Gemma inference), so every request runs off the event
loop via ``asyncio.to_thread`` and never blocks other requests.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    DISCLAIMER,
    MAX_FILES_PER_REQUEST,
    gemma_backend,
    max_upload_size_bytes,
    max_upload_size_mb,
)
from document_processing.document_service import ParsedDocument, process_uploads
from document_processing.file_validator import (
    ALLOWED_EXTENSIONS_HELP,
    FileValidationError,
    UploadedFile,
    sanitize_filename,
    validate_batch_count,
)
from gemma.client import get_gemma_client
from models.request import DemoRequest, ScoreRequest
from models.response import ExtractionResponse, FinTrustReport
from risk.anomaly_model import get_anomaly_model
from service import analyze_documents, extract_documents, score_profile
from utils.cache import TTLCache
import demo as demo_module

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("fintrust.app")

_WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def _demo_cache_ttl() -> float:
    """TTL for cached demo reports (the demo documents are static). 0 disables."""
    try:
        return float(os.getenv("DEMO_CACHE_TTL_SECONDS", "300"))
    except ValueError:
        return 300.0


# The demo documents never change, so a report for a given (business, narrative)
# is safe to cache — repeat demo clicks return instantly. Reuses the project's
# stdlib TTL cache (utils.cache).
_demo_cache = TTLCache(_demo_cache_ttl, max_entries=32)


_READ_CHUNK = 1 << 20  # 1 MiB


async def _read_uploads(files: list[UploadFile]) -> list[UploadedFile]:
    """Stream uploads into memory, enforcing size limits BEFORE loading a whole file.

    Reads each file in chunks and aborts as soon as the per-file cap or the total
    request cap is exceeded, so an oversized upload is rejected without buffering it
    all. Raises :class:`FileValidationError` (surfaced as 400 by the endpoints).
    """
    validate_batch_count(len(files))  # reject empty / too-many before reading anything
    per_file_cap = max_upload_size_bytes()
    total_cap = per_file_cap * MAX_FILES_PER_REQUEST
    uploads: list[UploadedFile] = []
    total = 0
    for f in files:
        buf = bytearray()
        while True:
            chunk = await f.read(_READ_CHUNK)
            if not chunk:
                break
            buf.extend(chunk)
            total += len(chunk)
            if len(buf) > per_file_cap:
                raise FileValidationError(
                    f"File '{sanitize_filename(f.filename)}' exceeds the "
                    f"{max_upload_size_mb()} MB per-file limit."
                )
            if total > total_cap:
                raise FileValidationError("Total upload size exceeds the request limit.")
        uploads.append(
            UploadedFile(filename=f.filename or "upload", content=bytes(buf), content_type=f.content_type)
        )
    return uploads


def _analyze_uploads(uploads: list[UploadedFile], include_narrative: Optional[bool]) -> FinTrustReport:
    """Validate + parse + analyze (runs on a worker thread)."""
    parsed: list[ParsedDocument] = process_uploads(uploads)  # may raise FileValidationError
    return analyze_documents(parsed, include_narrative=include_narrative)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm (train-or-load) the anomaly model so the first request is fast and any
    # training error surfaces at startup rather than mid-request.
    try:
        get_anomaly_model()
        logger.info("Anomaly model ready. Gemma backend: %s", gemma_backend())
    except Exception as exc:  # pragma: no cover
        logger.error("Failed to prepare anomaly model at startup: %s", exc)
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, description=APP_DESCRIPTION, lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse(os.path.join(_WEB_DIR, "index.html"), media_type="text/html")


@app.get("/ui", include_in_schema=False)
async def ui() -> FileResponse:
    return FileResponse(os.path.join(_WEB_DIR, "index.html"), media_type="text/html")


@app.get("/health")
async def health() -> dict:
    client = get_gemma_client()
    model = None
    try:
        model = get_anomaly_model()
    except Exception:
        model = None
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "gemma_backend": client.name,
        "gemma_available": client.available,
        "anomaly_model_ready": bool(model and model.is_fitted),
        "supported_documents": ALLOWED_EXTENSIONS_HELP,
        "max_upload_size_mb": max_upload_size_mb(),
        "max_files_per_request": MAX_FILES_PER_REQUEST,
        "demo_businesses": [b["key"] for b in demo_module.list_demo_businesses()],
        "disclaimer": DISCLAIMER,
    }


@app.post("/analyze", response_model=FinTrustReport)
async def analyze(
    files: list[UploadFile] = File(..., description="One or more financial documents."),
    include_narrative: Optional[bool] = Form(None),
) -> FinTrustReport:
    try:
        uploads = await _read_uploads(files)
        return await asyncio.to_thread(_analyze_uploads, uploads, include_narrative)
    except FileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover - defensive catch-all
        logger.exception("Unexpected error in /analyze")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")


@app.post("/extract", response_model=ExtractionResponse)
async def extract(
    files: list[UploadFile] = File(..., description="One or more financial documents."),
) -> ExtractionResponse:
    try:
        uploads = await _read_uploads(files)
        parsed = await asyncio.to_thread(process_uploads, uploads)
        return await asyncio.to_thread(extract_documents, parsed)
    except FileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected error in /extract")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}")


@app.post("/score", response_model=FinTrustReport)
async def score(req: ScoreRequest) -> FinTrustReport:
    try:
        return await asyncio.to_thread(score_profile, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected error in /score")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")


@app.get("/demo/businesses")
async def demo_businesses() -> dict:
    return {"businesses": demo_module.list_demo_businesses()}


@app.post("/demo", response_model=FinTrustReport)
async def demo(req: DemoRequest | None = None) -> FinTrustReport:
    req = req or DemoRequest()
    cache_key = (req.business or "__default__", bool(req.include_narrative))

    def _run() -> FinTrustReport:
        cached = _demo_cache.get(cache_key)
        if cached is not None:
            return cached
        _key, uploads = demo_module.load_demo_uploads(req.business)
        parsed = process_uploads(uploads)
        report = analyze_documents(parsed, include_narrative=req.include_narrative)
        _demo_cache.set(cache_key, report)
        return report

    try:
        return await asyncio.to_thread(_run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected error in /demo")
        raise HTTPException(status_code=500, detail=f"Demo analysis failed: {exc}")


@app.exception_handler(ValueError)
async def _value_error_handler(_request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
