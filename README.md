# Astraea

**Multimodal AI Forensic Detection System** — deepfake detection across image, video, and audio modalities with child safety triage, calibrated fusion, explainability, and immutable audit trails.

## Overview

Astraea is a research-grade forensic analysis platform that:

- Detects manipulated media using multiple deep learning models per modality
- Fuses predictions with calibrated probability scores (Platt, isotonic, temperature scaling)
- Provides explainability via GradCAM heatmaps, spectral analysis, and evidence packs
- Implements conservative child safety triage (NSFW + age estimation) with mandatory human review
- Maintains hash-chained immutable audit logs for chain-of-custody
- Generates structured JSON and PDF forensic reports (EN + PT-BR)

## Architecture

```
Upload → Ingestion → Triage → Preprocessing → Detection Models → Fusion → Safety → Evidence → Report
                                                   │
                                    ┌──────────────┼──────────────┐
                                    │              │              │
                                Image/Video     Audio         Forensic
                              (Xception,     (LFCC+LCNN,    (ELA, JPEG
                              EfficientNet,  ECAPA-TDNN)     Ghost, Noise)
                              Temporal)
```

See [docs/architecture.md](docs/architecture.md) for full details.

## Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + Uvicorn |
| Async Tasks | Celery + Redis |
| Database | PostgreSQL + SQLAlchemy 2.0 (async) |
| ML Framework | PyTorch + timm |
| Object Storage | S3-compatible (MinIO for dev) |
| Reports | WeasyPrint + Jinja2 |
| Containerization | Docker + Docker Compose |

## Quick Start

```bash
# Start infrastructure (Postgres, Redis, MinIO)
make up

# Run database migrations
make migrate

# Start the API server
make api

# Start Celery worker (separate terminal)
make worker
```

## Project Structure

```
src/astraea/
├── api/           # FastAPI endpoints (auth, submissions, results, review, admin)
├── auth/          # JWT tokens, password hashing, RBAC
├── db/            # SQLAlchemy models and async session
├── models/        # Detection models (image, video, audio, forensic, fusion, child_safety)
├── pipeline/      # Ingestion, preprocessing, triage
├── tasks/         # Celery task orchestration
├── explainability/# GradCAM, spectral analysis, evidence packs
├── audit/         # Hash-chained immutable audit logger
├── security/      # Encryption, quarantine
├── storage/       # S3 client wrapper
├── reports/       # JSON + PDF report generation
└── i18n.py        # Internationalization (EN, PT-BR)
```

## Detection Models

| Modality | Model | Description |
|----------|-------|-------------|
| Image | XceptionNet | Baseline deepfake detector (timm) |
| Image | EfficientNet-B4 | Advanced deepfake detector (timm) |
| Video | Temporal BiLSTM | Frame-level embeddings + temporal consistency |
| Audio | LFCC + Light CNN | Baseline anti-spoofing |
| Audio | ECAPA-TDNN | Advanced anti-spoofing with SE-Res2 blocks |
| Forensic | ELA | Error Level Analysis |
| Forensic | JPEG Ghost | Double compression detection |
| Forensic | Noise Analysis | Noise inconsistency detection |

## Evaluation

```bash
# Run all tests
make test

# Run specific evaluation suites
pytest tests/evaluation/test_robustness.py     # 19 degradation transforms
pytest tests/evaluation/test_calibration.py    # ECE, reliability, sharpness
pytest tests/evaluation/test_cross_domain.py   # OOD generalization protocol
```

## Training Scripts

```bash
python scripts/train_xception.py --data-dir /data/ff++ --output-dir ./checkpoints
python scripts/train_efficientnet.py --data-dir /data/ff++ --output-dir ./checkpoints
python scripts/train_lfcc_lcnn.py --data-dir /data/asvspoof --protocol protocol.txt
python scripts/train_ecapa_tdnn.py --data-dir /data/asvspoof --protocol protocol.txt
python scripts/calibrate_models.py --scores-dir ./scores --method platt
python scripts/evaluate_all.py --results-dir ./results
```

## Documentation

- [Architecture (EN)](docs/architecture.md)
- [Arquitetura (PT-BR)](docs/arquitetura.md)
- [Academic Paper Outline](docs/paper_outline.md)
- [Development Roadmap](docs/roadmap.md)

## Ethics

Astraea's child safety module uses **generic NSFW classification** and **apparent age estimation** — it does **not** process, store, or generate CSAM. Conservative thresholds ensure near-zero false negatives, with all uncertain cases routed to human review in secure, audited environments. See [docs/architecture.md](docs/architecture.md) for the full ethical framework.

## License

Proprietary — all rights reserved.
