from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class SubmissionCreate(BaseModel):
    filename: str | None = None
    metadata: dict | None = None


class SubmissionURLCreate(BaseModel):
    url: str


class SubmissionResponse(BaseModel):
    id: uuid.UUID
    filename: str
    media_type: str
    mime_type: str
    file_hash_sha256: str
    file_size_bytes: int
    source_url: str | None = None
    status: str
    quarantined: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class SubmissionListResponse(BaseModel):
    items: list[SubmissionResponse]
    total: int
    page: int
    page_size: int


class SubmissionStatus(BaseModel):
    id: uuid.UUID
    status: str
    quarantined: bool
    updated_at: datetime | None = None
