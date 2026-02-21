# Astraea — Roadmap

## Phase 1: MVP (Scientific Reproducible Baseline) — Weeks 1-6

| Week | Deliverable |
|------|-------------|
| 1 | Project scaffolding, Docker Compose, Alembic migrations, FastAPI skeleton |
| 2 | Preprocessing pipeline: MTCNN face detection, frame extraction, audio segmentation |
| 3 | XceptionNet baseline: training on FaceForensics++, evaluation with AUC/F1 |
| 4 | EfficientNet-B4 + LFCC+LCNN audio baseline on ASVspoof 2019 |
| 5 | Celery pipeline end-to-end, JSON reports, basic RBAC, DB schema |
| 6 | Evaluation suite: 5-fold CV, cross-dataset eval, robustness tests |

**Success Criteria:**
- XceptionNet AUC > 0.95 on FF++ (in-domain)
- EfficientNet-B4 AUC > 0.90 on Celeb-DF (cross-domain)
- LFCC+LCNN EER < 8% on ASVspoof 2019 LA
- End-to-end pipeline: upload image → get JSON result

## Phase 2: Robustness + Calibration + Explainability — Weeks 7-12

| Week | Deliverable |
|------|-------------|
| 7 | Full robustness test suite, augmentation strategies |
| 8 | Video temporal model (BiLSTM), ECAPA-TDNN audio, late fusion |
| 9 | Probability calibration (Platt + isotonic), ECE measurement |
| 10 | GradCAM explainability, spectral analysis, evidence pack generation |
| 11 | Traditional forensic features (ELA, JPEG ghost, noise) + fusion update |
| 12 | NSFW classifier + age estimator + conservative policy engine |

**Success Criteria:**
- AUC degradation < 5% under JPEG Q50
- ECE < 0.05 across all models
- Evidence packs for every analysis
- Fused score >= 2% AUC above best single model

## Phase 3: Production System + Human Review — Weeks 13-18

| Week | Deliverable |
|------|-------------|
| 13 | Human review queue API, secure viewer, reviewer workflow |
| 14 | Quarantine system, immutable hash-chain audit logs |
| 15 | PDF reports (EN + PT-BR), full i18n |
| 16 | Bias monitoring, privacy module, data retention policies |
| 17 | Security hardening, ONNX export, load testing |
| 18 | Paper finalization, documentation, deployment guide |

**Success Criteria:**
- Complete human review workflow
- Audit logs provably immutable (hash chain verified)
- PDF reports in both languages
- 100 concurrent submissions without degradation
- Paper draft complete
