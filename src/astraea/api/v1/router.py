from __future__ import annotations

from fastapi import APIRouter

from astraea.api.v1.auth import router as auth_router
from astraea.api.v1.submissions import router as submissions_router
from astraea.api.v1.results import router as results_router
from astraea.api.v1.review import router as review_router
from astraea.api.v1.admin import router as admin_router
from astraea.api.v1.models_config import router as models_config_router

router = APIRouter()

router.include_router(auth_router, prefix="/auth", tags=["auth"])
router.include_router(submissions_router, prefix="/submissions", tags=["submissions"])
router.include_router(results_router, prefix="/submissions", tags=["results"])
router.include_router(review_router, prefix="/review", tags=["review"])
router.include_router(admin_router, prefix="/admin", tags=["admin"])
router.include_router(models_config_router, prefix="/admin/models", tags=["model-config"])
