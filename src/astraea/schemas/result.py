from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel


class AnalysisResultResponse(BaseModel):
    id: uuid.UUID
    model_name: str
    model_version: str
    modality: str
    raw_score: float
    calibrated_score: float
    prediction: str
    confidence: float
    processing_time_ms: int
    metadata_json: dict | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChildSafetyResponse(BaseModel):
    id: uuid.UUID
    nsfw_score: float
    age_estimate: float | None = None
    age_confidence: float | None = None
    risk_level: str
    policy_applied: str
    requires_human_review: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class SubmissionResultsResponse(BaseModel):
    submission_id: uuid.UUID
    status: str
    analysis_results: list[AnalysisResultResponse]
    child_safety: ChildSafetyResponse | None = None
    fused_score: float | None = None
    fused_prediction: str | None = None
