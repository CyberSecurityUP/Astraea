from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel


class EvidencePackResponse(BaseModel):
    id: uuid.UUID
    analysis_id: uuid.UUID
    heatmap_url: str | None = None
    spectral_url: str | None = None
    evidence_bundle_url: str | None = None
    decision_log: dict
    created_at: datetime

    model_config = {"from_attributes": True}


class ForensicReport(BaseModel):
    submission_id: uuid.UUID
    filename: str
    media_type: str
    submitted_at: datetime
    analysis_summary: dict
    child_safety_summary: dict | None = None
    evidence_packs: list[EvidencePackResponse]
    audit_trail: list[dict]
    generated_at: datetime
    language: str = "en"
