from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.api.deps import get_db
from astraea.auth.rbac import Role, require_role
from astraea.db.models.audit_log import AuditLog
from astraea.db.models.review_queue import HumanReviewItem
from astraea.db.models.submission import Submission
from astraea.db.models.user import User

router = APIRouter()


@router.get("/audit-logs")
async def get_audit_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    event_type: str | None = None,
    submission_id: uuid.UUID | None = None,
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    query = select(AuditLog)
    if event_type:
        query = query.where(AuditLog.event_type == event_type)
    if submission_id:
        query = query.where(AuditLog.submission_id == submission_id)

    count_query = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_query)).scalar() or 0

    items_query = (
        query.order_by(AuditLog.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    result = await db.execute(items_query)
    logs = result.scalars().all()

    return {
        "items": [
            {
                "id": log.id,
                "event_type": log.event_type,
                "actor_id": str(log.actor_id) if log.actor_id else None,
                "submission_id": str(log.submission_id) if log.submission_id else None,
                "details": log.details_json,
                "record_hash": log.record_hash,
                "created_at": log.created_at.isoformat() if log.created_at else None,
            }
            for log in logs
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/system-stats")
async def system_stats(
    user: User = Depends(require_role(Role.ANALYST)),
    db: AsyncSession = Depends(get_db),
):
    total_submissions = (
        await db.execute(select(func.count()).select_from(Submission))
    ).scalar() or 0

    pending_reviews = (
        await db.execute(
            select(func.count())
            .select_from(HumanReviewItem)
            .where(HumanReviewItem.status == "pending")
        )
    ).scalar() or 0

    quarantined = (
        await db.execute(
            select(func.count())
            .select_from(Submission)
            .where(Submission.quarantined.is_(True))
        )
    ).scalar() or 0

    status_counts_result = await db.execute(
        select(Submission.status, func.count()).group_by(Submission.status)
    )
    status_counts = {row[0]: row[1] for row in status_counts_result}

    return {
        "total_submissions": total_submissions,
        "pending_reviews": pending_reviews,
        "quarantined_items": quarantined,
        "submissions_by_status": status_counts,
    }


@router.get("/governance/bias-report")
async def bias_report(
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    return {
        "note": "Bias monitoring requires accumulated evaluation data. "
        "Run scripts/evaluate_all.py with demographic annotations to generate bias metrics.",
        "metrics_available": False,
        "recommended_actions": [
            "Collect demographic metadata (with consent) for test sets",
            "Evaluate per-demographic AUC, FPR, FNR",
            "Monitor calibration quality across subgroups",
            "Document fairness trade-offs in governance report",
        ],
    }
