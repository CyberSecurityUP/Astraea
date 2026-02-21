from __future__ import annotations

import logging
import uuid

from sqlalchemy import update
from sqlalchemy.orm import Session

from astraea.config import settings

logger = logging.getLogger(__name__)


def quarantine_submission_sync(submission_id: str, s3_client, db_session: Session) -> None:
    """Move submission to quarantine bucket and update status (synchronous)."""
    from astraea.db.models.submission import Submission

    result = db_session.execute(
        Submission.__table__.select().where(Submission.id == uuid.UUID(submission_id))
    )
    row = result.first()
    if row is None:
        raise ValueError(f"Submission {submission_id} not found")

    src_bucket = row.s3_bucket
    src_key = row.s3_key
    dst_bucket = settings.s3_bucket_quarantine

    s3_client.ensure_bucket(dst_bucket)
    s3_client.copy_file(src_bucket, src_key, dst_bucket, src_key)
    s3_client.delete_file(src_bucket, src_key)

    db_session.execute(
        update(Submission)
        .where(Submission.id == uuid.UUID(submission_id))
        .values(status="quarantined", quarantined=True, s3_bucket=dst_bucket)
    )
    db_session.commit()
    logger.info("Quarantined submission %s to %s", submission_id, dst_bucket)
