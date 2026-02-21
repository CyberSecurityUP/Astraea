from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.api.deps import get_db
from astraea.auth.rbac import Role, require_role
from astraea.db.models.review_queue import HumanReviewItem
from astraea.db.models.user import User
from astraea.schemas.review import ReviewDecisionRequest, ReviewItemResponse, ReviewQueueResponse

router = APIRouter()


@router.get("/queue", response_model=ReviewQueueResponse)
async def get_review_queue(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status_filter: str = Query("pending"),
    user: User = Depends(require_role(Role.REVIEWER)),
    db: AsyncSession = Depends(get_db),
):
    query = select(HumanReviewItem).where(HumanReviewItem.status == status_filter)
    count_query = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_query)).scalar() or 0

    items_query = (
        query.order_by(HumanReviewItem.priority.desc(), HumanReviewItem.created_at.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    result = await db.execute(items_query)
    items = result.scalars().all()

    return ReviewQueueResponse(
        items=[ReviewItemResponse.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{review_id}", response_model=ReviewItemResponse)
async def get_review_item(
    review_id: uuid.UUID,
    user: User = Depends(require_role(Role.REVIEWER)),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(HumanReviewItem).where(HumanReviewItem.id == review_id))
    item = result.scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found")
    return ReviewItemResponse.model_validate(item)


@router.post("/{review_id}/decision", status_code=status.HTTP_200_OK)
async def submit_decision(
    review_id: uuid.UUID,
    body: ReviewDecisionRequest,
    user: User = Depends(require_role(Role.REVIEWER)),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(HumanReviewItem).where(HumanReviewItem.id == review_id))
    item = result.scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found")

    if item.status not in ("pending", "in_review"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Review item already {item.status}",
        )

    item.status = "completed" if body.decision != "escalate" else "escalated"
    item.reviewer_decision = body.decision
    item.reviewer_notes = body.notes
    item.assigned_to = user.id
    item.reviewed_at = datetime.now(timezone.utc)
    await db.commit()

    # Log audit event
    from astraea.audit.logger import log_event

    await log_event(
        db,
        event_type="review_decision",
        actor_id=user.id,
        submission_id=item.submission_id,
        details={"decision": body.decision, "review_id": str(review_id)},
    )

    return {"status": item.status, "decision": body.decision}
