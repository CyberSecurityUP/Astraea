from __future__ import annotations

import time

from fastapi import APIRouter

from astraea import __version__

router = APIRouter(tags=["health"])
_start_time = time.time()


@router.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "version": __version__,
        "uptime_seconds": round(time.time() - _start_time, 1),
    }
