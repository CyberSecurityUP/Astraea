from __future__ import annotations

import logging
import traceback
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, update
from sqlalchemy.orm import sessionmaker

from astraea.config import settings

logger = logging.getLogger(__name__)

_sync_url = settings.database_url.replace("+asyncpg", "+psycopg2")
_engine = create_engine(_sync_url, pool_pre_ping=True, pool_size=3)
SyncSession = sessionmaker(bind=_engine, expire_on_commit=False)


def on_task_success(submission_id: str) -> None:
    from astraea.db.models.submission import Submission

    session = SyncSession()
    try:
        session.execute(
            update(Submission)
            .where(Submission.id == uuid.UUID(submission_id))
            .values(status="complete", updated_at=datetime.now(timezone.utc))
        )
        session.commit()
    finally:
        session.close()


def on_task_failure(submission_id: str, exc: BaseException) -> None:
    from astraea.db.models.submission import Submission

    session = SyncSession()
    try:
        session.execute(
            update(Submission)
            .where(Submission.id == uuid.UUID(submission_id))
            .values(status="error", updated_at=datetime.now(timezone.utc))
        )
        session.commit()
        logger.error("Submission %s failed: %s", submission_id, exc)
    finally:
        session.close()
