from __future__ import annotations

from celery import Celery

from astraea.config import settings

celery_app = Celery("astraea", broker=settings.redis_url, backend=settings.redis_url)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_routes={"astraea.tasks.*": {"queue": "analysis"}},
)

celery_app.autodiscover_tasks(["astraea.tasks"])
