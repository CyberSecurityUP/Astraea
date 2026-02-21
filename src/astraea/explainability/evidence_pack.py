from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone

import numpy as np

from astraea.models.base import DetectionResult, ExplainabilityResult


def _numpy_to_png_bytes(arr: np.ndarray) -> bytes:
    """Convert numpy array to PNG bytes."""
    from PIL import Image

    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_evidence_pack(
    submission_id: str,
    model_name: str,
    detection_result: DetectionResult,
    explain_result: ExplainabilityResult,
    original_image: np.ndarray | None = None,
    chain_of_custody_hash: str = "",
) -> bytes:
    """
    Build a ZIP evidence pack containing all forensic evidence for a single analysis.

    Contents:
    - decision_log.json: structured decision record
    - heatmap.png: GradCAM overlay (if available)
    - spectral.png: FFT magnitude spectrum (if available)
    - original_thumbnail.png: downscaled original for reference
    - chain_of_custody.json: hash linking to audit log

    Returns:
        ZIP file as bytes
    """
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # Decision log
        decision_log = {
            "submission_id": submission_id,
            "model_name": model_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_score": detection_result.raw_score,
            "calibrated_score": detection_result.calibrated_score,
            "prediction": detection_result.prediction,
            "confidence": detection_result.confidence,
            "processing_time_ms": detection_result.processing_time_ms,
            "metadata": detection_result.metadata,
            "explain_log": explain_result.decision_log,
        }
        zf.writestr("decision_log.json", json.dumps(decision_log, indent=2, default=str))

        # Heatmap
        if explain_result.heatmap is not None:
            zf.writestr("heatmap.png", _numpy_to_png_bytes(explain_result.heatmap))

        # Spectral map
        if explain_result.spectral_map is not None:
            zf.writestr("spectral.png", _numpy_to_png_bytes(explain_result.spectral_map))

        # Original thumbnail
        if original_image is not None:
            from PIL import Image

            img = Image.fromarray(original_image)
            img.thumbnail((512, 512))
            thumb_buf = io.BytesIO()
            img.save(thumb_buf, format="PNG")
            zf.writestr("original_thumbnail.png", thumb_buf.getvalue())

        # Chain of custody
        custody = {
            "submission_id": submission_id,
            "evidence_generated_at": datetime.now(timezone.utc).isoformat(),
            "chain_of_custody_hash": chain_of_custody_hash,
            "integrity_note": "This evidence pack is linked to the audit log via chain_of_custody_hash.",
        }
        zf.writestr("chain_of_custody.json", json.dumps(custody, indent=2))

    return buf.getvalue()
