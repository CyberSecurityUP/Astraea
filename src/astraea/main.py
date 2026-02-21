from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import traceback

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from astraea.config import settings
from astraea.api.health import router as health_router
from astraea.api.v1.router import router as v1_router

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure S3 buckets exist
    try:
        from astraea.storage.s3 import get_s3_client

        s3 = get_s3_client()
        for bucket in [
            settings.s3_bucket_submissions,
            settings.s3_bucket_quarantine,
            settings.s3_bucket_evidence,
        ]:
            s3.ensure_bucket(bucket)
    except Exception as exc:
        logger.warning("S3 not available at startup: %s", exc)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Multimodal AI forensic system for deepfake detection and child safety triage",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception: %s\n%s", exc, traceback.format_exc())
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    app.include_router(health_router)
    app.include_router(v1_router, prefix="/v1")

    # Serve frontend static files
    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
