from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class ReviewItemResponse(BaseModel):
    id: uuid.UUID
    submission_id: uuid.UUID
    reason: str
    priority: int
    assigned_to: uuid.UUID | None = None
    status: str
    reviewer_decision: str | None = None
    reviewer_notes: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ReviewQueueResponse(BaseModel):
    items: list[ReviewItemResponse]
    total: int
    page: int
    page_size: int


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(safe|unsafe|escalate)$")
    notes: str = ""
