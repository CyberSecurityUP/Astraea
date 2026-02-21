from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.api.deps import get_current_user, get_db
from astraea.auth.rbac import Role, require_role
from astraea.db.models.analysis_result import AnalysisResult
from astraea.db.models.child_safety import ChildSafetyTriage
from astraea.db.models.evidence_pack import EvidencePack
from astraea.db.models.submission import Submission
from astraea.db.models.user import User
from astraea.i18n import get_locale
from astraea.schemas.result import AnalysisResultResponse, ChildSafetyResponse, SubmissionResultsResponse
from astraea.schemas.report import EvidencePackResponse
from astraea.storage.s3 import get_s3_client

router = APIRouter()


@router.get("/{submission_id}/results", response_model=SubmissionResultsResponse)
async def get_results(
    submission_id: uuid.UUID,
    user: User = Depends(require_role(Role.ANALYST)),
    db: AsyncSession = Depends(get_db),
):
    sub = await db.execute(
        select(Submission).where(Submission.id == submission_id, Submission.user_id == user.id)
    )
    submission = sub.scalar_one_or_none()
    if submission is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Submission not found")

    results = await db.execute(
        select(AnalysisResult).where(AnalysisResult.submission_id == submission_id)
    )
    analysis_items = results.scalars().all()

    safety = await db.execute(
        select(ChildSafetyTriage).where(ChildSafetyTriage.submission_id == submission_id)
    )
    child_safety = safety.scalar_one_or_none()

    # Find fused result
    fused = next((r for r in analysis_items if r.modality == "fusion"), None)

    return SubmissionResultsResponse(
        submission_id=submission_id,
        status=submission.status,
        analysis_results=[AnalysisResultResponse.model_validate(r) for r in analysis_items],
        child_safety=ChildSafetyResponse.model_validate(child_safety) if child_safety else None,
        fused_score=fused.calibrated_score if fused else None,
        fused_prediction=fused.prediction if fused else None,
    )


@router.get("/{submission_id}/evidence")
async def get_evidence(
    submission_id: uuid.UUID,
    user: User = Depends(require_role(Role.ANALYST)),
    db: AsyncSession = Depends(get_db),
):
    results = await db.execute(
        select(AnalysisResult).where(AnalysisResult.submission_id == submission_id)
    )
    analysis_ids = [r.id for r in results.scalars().all()]

    if not analysis_ids:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No analysis results found")

    packs = await db.execute(
        select(EvidencePack).where(EvidencePack.analysis_id.in_(analysis_ids))
    )
    evidence = packs.scalars().all()

    s3 = get_s3_client()
    items = []
    for ep in evidence:
        items.append({
            "id": str(ep.id),
            "analysis_id": str(ep.analysis_id),
            "heatmap_url": s3.generate_presigned_url(
                "astraea-evidence", ep.heatmap_s3_key
            ) if ep.heatmap_s3_key else None,
            "spectral_url": s3.generate_presigned_url(
                "astraea-evidence", ep.spectral_s3_key
            ) if ep.spectral_s3_key else None,
            "evidence_bundle_url": s3.generate_presigned_url(
                "astraea-evidence", ep.evidence_bundle_s3_key
            ) if ep.evidence_bundle_s3_key else None,
            "decision_log": ep.decision_log,
        })
    return {"evidence_packs": items}


@router.get("/{submission_id}/report")
async def get_json_report(
    submission_id: uuid.UUID,
    lang: str = Query("en"),
    user: User = Depends(require_role(Role.ANALYST)),
    db: AsyncSession = Depends(get_db),
):
    from astraea.reports.json_report import generate_json_report

    locale = get_locale(lang)
    report = await generate_json_report(submission_id, db, locale)
    return report


@router.get("/{submission_id}/report/pdf")
async def get_pdf_report(
    submission_id: uuid.UUID,
    lang: str = Query("en"),
    user: User = Depends(require_role(Role.ANALYST)),
    db: AsyncSession = Depends(get_db),
):
    from astraea.reports.pdf_report import generate_pdf_report

    locale = get_locale(lang)
    pdf_bytes = await generate_pdf_report(submission_id, db, locale)
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=astraea_report_{submission_id}.pdf"},
    )
