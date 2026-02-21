from __future__ import annotations

from typing import Optional

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import Mapped, mapped_column

from astraea.db.models import Base


class EvidencePack(Base):
    __tablename__ = "evidence_packs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_results.id"))
    heatmap_s3_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    spectral_s3_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    decision_log: Mapped[dict] = mapped_column(JSON)
    evidence_bundle_s3_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
