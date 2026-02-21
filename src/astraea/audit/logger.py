from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.db.models.audit_log import AuditLog


def _compute_hash(
    event_type: str,
    actor_id: uuid.UUID | None,
    submission_id: uuid.UUID | None,
    details_json: dict | None,
    prev_hash: str,
    created_at: str,
) -> str:
    """Compute SHA-256 hash for a log entry, forming a hash chain."""
    payload = "|".join([
        event_type,
        str(actor_id) if actor_id else "",
        str(submission_id) if submission_id else "",
        json.dumps(details_json, sort_keys=True, default=str) if details_json else "",
        prev_hash,
        created_at,
    ])
    return hashlib.sha256(payload.encode()).hexdigest()


async def _get_prev_hash(db: AsyncSession) -> str:
    """Get the hash of the most recent audit log entry."""
    result = await db.execute(
        select(AuditLog.record_hash)
        .order_by(AuditLog.id.desc())
        .limit(1)
    )
    row = result.scalar_one_or_none()
    return row if row else "0" * 64  # Genesis hash


async def log_event(
    db: AsyncSession,
    event_type: str,
    actor_id: uuid.UUID | None = None,
    submission_id: uuid.UUID | None = None,
    details: dict | None = None,
) -> AuditLog:
    """
    Append an immutable, hash-chained audit log entry.

    The hash chain ensures tamper detection: any modification to a previous
    record would break the chain, as each record's hash depends on the
    previous record's hash.
    """
    prev_hash = await _get_prev_hash(db)
    now = datetime.now(timezone.utc)
    created_at_str = now.isoformat()

    record_hash = _compute_hash(
        event_type, actor_id, submission_id, details, prev_hash, created_at_str
    )

    log_entry = AuditLog(
        event_type=event_type,
        actor_id=actor_id,
        submission_id=submission_id,
        details_json=details,
        prev_hash=prev_hash,
        record_hash=record_hash,
        created_at=now,
    )
    db.add(log_entry)
    await db.commit()
    return log_entry


async def verify_chain_integrity(db: AsyncSession) -> tuple[bool, str]:
    """
    Verify the integrity of the entire audit log hash chain.

    Returns:
        (is_valid, message)
    """
    result = await db.execute(select(AuditLog).order_by(AuditLog.id.asc()))
    logs = result.scalars().all()

    if not logs:
        return True, "Empty audit log — nothing to verify."

    expected_prev = "0" * 64
    for log_entry in logs:
        if log_entry.prev_hash != expected_prev:
            return False, f"Chain broken at log ID {log_entry.id}: expected prev_hash {expected_prev}, got {log_entry.prev_hash}"

        computed = _compute_hash(
            log_entry.event_type,
            log_entry.actor_id,
            log_entry.submission_id,
            log_entry.details_json,
            log_entry.prev_hash,
            log_entry.created_at.isoformat() if log_entry.created_at else "",
        )
        if computed != log_entry.record_hash:
            return False, f"Hash mismatch at log ID {log_entry.id}: computed {computed}, stored {log_entry.record_hash}"

        expected_prev = log_entry.record_hash

    return True, f"Chain verified: {len(logs)} entries, all valid."
