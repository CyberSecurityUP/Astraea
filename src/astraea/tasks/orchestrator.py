"""
Celery task orchestrator for the Astraea analysis pipeline.

Pipeline: preprocess -> triage -> group(detectors) -> fusion -> safety -> evidence -> report
"""
from __future__ import annotations


import logging
import time
import uuid
from typing import Any

from celery import chain, chord, group
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session, sessionmaker

from astraea.config import settings
from astraea.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)

# Sync DB for Celery workers (cannot use asyncpg)
_sync_db_url = settings.database_url.replace("+asyncpg", "+psycopg2")
_engine = create_engine(_sync_db_url, pool_pre_ping=True, pool_size=5)
SyncSession = sessionmaker(bind=_engine, expire_on_commit=False)


def _update_status(submission_id: str, status: str) -> None:
    from astraea.db.models.submission import Submission

    session = SyncSession()
    try:
        session.execute(
            update(Submission).where(Submission.id == uuid.UUID(submission_id)).values(status=status)
        )
        session.commit()
    finally:
        session.close()


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.preprocess_media")
def preprocess_media(self, submission_id: str, media_type: str) -> dict[str, Any]:
    try:
        _update_status(submission_id, "preprocessing")
        logger.info("Preprocessing %s (%s)", submission_id, media_type)
        start = time.monotonic()
        # TODO: wire actual preprocessing from astraea.pipeline.preprocessing
        return {
            "submission_id": submission_id,
            "media_type": media_type,
            "preprocessing_time_ms": int((time.monotonic() - start) * 1000),
        }
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.fast_triage")
def fast_triage(self, preprocess_result: dict) -> dict[str, Any]:
    submission_id = preprocess_result["submission_id"]
    try:
        _update_status(submission_id, "analyzing")
        return {**preprocess_result, "triage_passed": True, "risk_flags": []}
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_image_deepfake")
def run_image_deepfake(self, context: dict) -> dict[str, Any]:
    submission_id = context["submission_id"]
    try:
        start = time.monotonic()
        # TODO: load model via registry
        return {
            "submission_id": submission_id, "model_name": "efficientnet_b4_v1",
            "model_version": "v1", "modality": "image",
            "raw_score": 0.0, "calibrated_score": 0.0,
            "prediction": "pending", "confidence": 0.0,
            "processing_time_ms": int((time.monotonic() - start) * 1000),
        }
    except Exception as exc:
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_video_temporal")
def run_video_temporal(self, context: dict) -> dict[str, Any]:
    submission_id = context["submission_id"]
    try:
        start = time.monotonic()
        return {
            "submission_id": submission_id, "model_name": "temporal_v1",
            "model_version": "v1", "modality": "video",
            "raw_score": 0.0, "calibrated_score": 0.0,
            "prediction": "pending", "confidence": 0.0,
            "processing_time_ms": int((time.monotonic() - start) * 1000),
        }
    except Exception as exc:
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_audio_antispoof")
def run_audio_antispoof(self, context: dict) -> dict[str, Any]:
    submission_id = context["submission_id"]
    try:
        start = time.monotonic()
        return {
            "submission_id": submission_id, "model_name": "ecapa_tdnn_v1",
            "model_version": "v1", "modality": "audio",
            "raw_score": 0.0, "calibrated_score": 0.0,
            "prediction": "pending", "confidence": 0.0,
            "processing_time_ms": int((time.monotonic() - start) * 1000),
        }
    except Exception as exc:
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_forensic_features")
def run_forensic_features(self, context: dict) -> dict[str, Any]:
    submission_id = context["submission_id"]
    try:
        start = time.monotonic()
        return {
            "submission_id": submission_id, "model_name": "ela_v1",
            "model_version": "v1", "modality": "image",
            "raw_score": 0.0, "calibrated_score": 0.0,
            "prediction": "pending", "confidence": 0.0,
            "processing_time_ms": int((time.monotonic() - start) * 1000),
        }
    except Exception as exc:
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_fusion_and_calibration")
def run_fusion_and_calibration(self, detector_results: list[dict]) -> dict[str, Any]:
    if not detector_results:
        return {"fused_score": 0.0, "fused_prediction": "error", "submission_id": "unknown"}
    submission_id = detector_results[0].get("submission_id", "unknown")
    try:
        _update_status(submission_id, "analyzing")
        scores = [r.get("calibrated_score", 0.0) for r in detector_results]
        fused = sum(scores) / len(scores) if scores else 0.0
        return {
            "submission_id": submission_id, "fused_score": fused,
            "fused_prediction": "manipulated" if fused >= 0.5 else "authentic",
            "detector_results": detector_results,
        }
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.run_child_safety_triage")
def run_child_safety_triage(self, fusion_result: dict) -> dict[str, Any]:
    submission_id = fusion_result.get("submission_id", "unknown")
    try:
        return {
            **fusion_result,
            "child_safety": {
                "nsfw_score": 0.0, "age_estimate": None, "age_confidence": None,
                "risk_level": "clear", "policy_applied": "below_thresholds",
                "requires_human_review": False,
            },
        }
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.generate_evidence_pack")
def generate_evidence_pack(self, safety_result: dict) -> dict[str, Any]:
    submission_id = safety_result.get("submission_id", "unknown")
    try:
        return {**safety_result, "evidence_pack": {"decision_log": safety_result}}
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


@celery_app.task(bind=True, max_retries=3, name="astraea.tasks.generate_report")
def generate_report(self, evidence_result: dict) -> dict[str, Any]:
    submission_id = evidence_result.get("submission_id", "unknown")
    try:
        _update_status(submission_id, "complete")
        logger.info("Pipeline complete for %s", submission_id)
        return {"submission_id": submission_id, "status": "complete"}
    except Exception as exc:
        _update_status(submission_id, "error")
        raise self.retry(exc=exc, countdown=2 ** self.request.retries)


# --- Pipeline builder ---

def run_analysis_pipeline(submission_id: str, media_type: str):
    detectors = []
    if media_type in ("image", "video"):
        detectors.extend([run_image_deepfake.s(), run_forensic_features.s()])
    if media_type == "video":
        detectors.append(run_video_temporal.s())
    if media_type in ("audio", "video"):
        detectors.append(run_audio_antispoof.s())
    if not detectors:
        detectors.append(run_forensic_features.s())

    pipeline = chain(
        preprocess_media.s(submission_id, media_type),
        fast_triage.s(),
        chord(group(detectors), run_fusion_and_calibration.s()),
        run_child_safety_triage.s(),
        generate_evidence_pack.s(),
        generate_report.s(),
    )
    return pipeline.apply_async()
