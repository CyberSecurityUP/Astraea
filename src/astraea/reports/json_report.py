from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.db.models.analysis_result import AnalysisResult
from astraea.db.models.audit_log import AuditLog
from astraea.db.models.child_safety import ChildSafetyTriage
from astraea.db.models.submission import Submission
from astraea.i18n import t


async def generate_json_report(
    submission_id: uuid.UUID,
    db: AsyncSession,
    locale: str = "en",
) -> dict:
    """Generate a structured JSON forensic report."""
    sub = await db.execute(select(Submission).where(Submission.id == submission_id))
    submission = sub.scalar_one_or_none()
    if submission is None:
        return {"error": t("error_not_found", locale)}

    results = await db.execute(
        select(AnalysisResult).where(AnalysisResult.submission_id == submission_id)
    )
    analyses = results.scalars().all()

    safety = await db.execute(
        select(ChildSafetyTriage).where(ChildSafetyTriage.submission_id == submission_id)
    )
    child_safety = safety.scalar_one_or_none()

    audit = await db.execute(
        select(AuditLog)
        .where(AuditLog.submission_id == submission_id)
        .order_by(AuditLog.created_at.asc())
    )
    audit_trail = audit.scalars().all()

    # Build analysis summary
    deepfake_results = []
    forensic_results = []
    audio_results = []
    fusion_result = None

    for a in analyses:
        entry = {
            t("label_model", locale): a.model_name,
            "version": a.model_version,
            "modality": a.modality,
            t("label_score", locale): round(a.raw_score, 4),
            t("label_calibrated", locale): round(a.calibrated_score, 4),
            t("label_prediction", locale): t(f"prediction_{a.prediction}", locale),
            "confidence": round(a.confidence, 4),
            t("label_processing_time", locale): f"{a.processing_time_ms}ms",
        }
        if a.modality == "fusion":
            fusion_result = entry
        elif a.modality == "audio":
            audio_results.append(entry)
        elif a.model_name in ("ela_v1", "jpeg_ghost_v1", "noise_v1"):
            forensic_results.append(entry)
        else:
            deepfake_results.append(entry)

    report = {
        "title": t("report_title", locale),
        "subtitle": t("report_subtitle", locale),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "language": locale,
        "submission": {
            "id": str(submission.id),
            t("label_filename", locale): submission.filename,
            t("label_media_type", locale): submission.media_type,
            t("label_file_hash", locale): submission.file_hash_sha256,
            "file_size_bytes": submission.file_size_bytes,
            t("label_submitted_at", locale): submission.created_at.isoformat() if submission.created_at else None,
            "status": t(f"status_{submission.status}", locale),
        },
        t("section_deepfake", locale): deepfake_results,
        t("section_audio", locale): audio_results,
        t("section_forensic", locale): forensic_results,
        t("section_fusion", locale): fusion_result,
        t("section_child_safety", locale): {
            "nsfw_score": round(child_safety.nsfw_score, 4) if child_safety else None,
            "age_estimate": round(child_safety.age_estimate, 1) if child_safety and child_safety.age_estimate else None,
            "risk_level": t(f"risk_{child_safety.risk_level}", locale) if child_safety else None,
            "policy_applied": child_safety.policy_applied if child_safety else None,
            "requires_human_review": child_safety.requires_human_review if child_safety else False,
        } if child_safety else None,
        t("section_audit", locale): [
            {
                "event": log.event_type,
                "timestamp": log.created_at.isoformat() if log.created_at else None,
                "hash": log.record_hash,
            }
            for log in audit_trail
        ],
        "disclaimer": t("disclaimer", locale),
    }

    return report
