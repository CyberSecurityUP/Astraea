# Astraea — Architecture Document

## System Overview

Astraea is a multimodal AI forensic system for deepfake detection (image/video/audio) and child safety triage. It operates as a staged pipeline with conservative safety policies and full audit trails.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLIENT (Browser/API)                       │
│              POST /v1/submissions  →  GET /v1/submissions/{id}    │
└──────────────────────┬───────────────────────┬───────────────────┘
                       │                       │
┌──────────────────────▼───────────────────────▼───────────────────┐
│                     FastAPI  (uvicorn)                            │
│  ┌────────┐  ┌──────────┐  ┌─────────┐  ┌────────┐  ┌────────┐ │
│  │  Auth  │  │Submissions│  │ Results │  │ Review │  │ Admin  │ │
│  │ (JWT)  │  │ (Upload)  │  │(Reports)│  │(Queue) │  │(Audit) │ │
│  └────┬───┘  └─────┬─────┘  └────┬────┘  └───┬────┘  └───┬────┘ │
│       │            │             │            │            │      │
│  ┌────▼────────────▼─────────────▼────────────▼────────────▼───┐ │
│  │              RBAC  (Role-based Access Control)               │ │
│  │         analyst → reviewer → admin → superadmin              │ │
│  └──────────────────────────────────────────────────────────────┘ │
└──────────────────────┬───────────────────────────────────────────┘
                       │  Celery dispatch
┌──────────────────────▼───────────────────────────────────────────┐
│                   Redis (Message Broker)                          │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                  CELERY WORKERS (GPU-enabled)                     │
│                                                                   │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────────┐    │
│  │ Preprocess  │───▶│  Fast Triage │───▶│  Deep Detection   │    │
│  │  - MTCNN    │    │  - Hash DB   │    │  ┌─────────────┐  │    │
│  │  - Frames   │    │  - File size │    │  │ XceptionNet │  │    │
│  │  - Audio    │    │  - MIME      │    │  │EfficientB4  │  │    │
│  └─────────────┘    └──────────────┘    │  │ Temporal    │  │    │
│                                          │  │ LFCC+LCNN  │  │    │
│  ┌─────────────┐    ┌──────────────┐    │  │ ECAPA-TDNN  │  │    │
│  │  Evidence   │◀───│   Fusion +   │◀───│  │ ELA/Ghost   │  │    │
│  │   Pack      │    │ Calibration  │    │  │ Noise       │  │    │
│  └──────┬──────┘    └──────────────┘    │  └─────────────┘  │    │
│         │                                └───────────────────┘    │
│  ┌──────▼──────┐    ┌──────────────┐                              │
│  │   Report    │    │ Child Safety │    ┌──────────────┐          │
│  │  JSON/PDF   │    │   Triage     │───▶│ Human Review │          │
│  └─────────────┘    │ NSFW + Age   │    │    Queue     │          │
│                     └──────────────┘    └──────────────┘          │
└──────────────────────────────────────────────────────────────────┘
          │                    │                    │
┌─────────▼──────┐  ┌─────────▼──────┐  ┌─────────▼──────┐
│   PostgreSQL   │  │  S3 (MinIO)    │  │  Audit Logger  │
│  - Users       │  │  - Submissions │  │  - Hash chain  │
│  - Submissions │  │  - Quarantine  │  │  - Immutable   │
│  - Results     │  │  - Evidence    │  │  - Append-only │
│  - Reviews     │  │                │  │                │
└────────────────┘  └────────────────┘  └────────────────┘
```

## Pipeline Flow

1. **Ingestion** — Client uploads media via `POST /v1/submissions`. File is validated (magic bytes, size), hashed (SHA-256), and stored in S3.
2. **Preprocessing** — MTCNN face detection for images, uniform frame sampling for video, audio segmentation with LFCC/mel-spectrogram extraction.
3. **Fast Triage** — Known-hash lookup, file validation. Short-circuits clearly benign/malicious files.
4. **Deep Detection** — Parallel execution of modality-specific detectors:
   - **Image**: XceptionNet (baseline) + EfficientNet-B4 (advanced)
   - **Video**: Frame-level EfficientNet + BiLSTM temporal consistency
   - **Audio**: LFCC+LCNN (baseline) + ECAPA-TDNN (advanced)
   - **Forensic**: ELA, JPEG ghost, noise inconsistency analysis
5. **Fusion + Calibration** — Weighted late fusion of calibrated probabilities (Platt/isotonic/temperature scaling). ECE < 0.05 target.
6. **Child Safety Triage** — Generic NSFW classifier + apparent age estimator + conservative policy engine. Uncertain cases → human review.
7. **Evidence Pack** — GradCAM heatmaps, spectral analysis, decision logs, chain-of-custody hash. Bundled as ZIP.
8. **Report** — Structured JSON + PDF (EN/PT-BR) with i18n support.

## Security Model

- **RBAC**: analyst (submit/view own) → reviewer (review queue) → admin (audit/stats) → superadmin (full access)
- **Encryption**: S3 SSE-S3, Fernet envelope encryption for quarantined items, TLS in transit
- **Audit**: Hash-chained append-only log (SHA-256 chain), INSERT+SELECT only permissions
- **Quarantine**: Separate S3 bucket with restricted IAM, sandboxed secure viewer

## Technology Stack

| Component | Technology |
|-----------|-----------|
| API | FastAPI + uvicorn |
| Task Queue | Celery + Redis |
| Database | PostgreSQL + SQLAlchemy 2.0 (async) |
| ML Framework | PyTorch + timm |
| Object Storage | S3-compatible (MinIO for dev) |
| Reports | WeasyPrint + Jinja2 |
| Auth | JWT (python-jose) + bcrypt (passlib) |
