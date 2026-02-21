# Astraea: A Multimodal Forensic System for Deepfake Detection and Child Safety Triage with Calibrated Uncertainty

## Paper Outline

### 1. Introduction
- Proliferation of deepfakes and their societal impact
- Child safety challenge (without direct CSAM handling)
- Gaps addressed: robustness, calibration, multimodal fusion, explainability
- Contributions summary

### 2. Related Work
- Image/video deepfake detection (XceptionNet, EfficientNet, DFDC challenge)
- Audio anti-spoofing (ASVspoof, LFCC+LCNN, ECAPA-TDNN)
- Multimodal fusion strategies (early, late, attention-based)
- Forensic explainability (GradCAM, spectral analysis)
- Ethical AI for child safety (NCMEC guidelines, responsible triage)

### 3. System Architecture
- Layered pipeline design (Fig. 1)
- Microservice decomposition
- Security and governance model
- Async processing with Celery

### 4. Methodology
- **4.1** Image Detection: XceptionNet (baseline), EfficientNet-B4 (advanced)
- **4.2** Video Temporal Analysis: Frame embeddings + BiLSTM
- **4.3** Audio Anti-Spoofing: LFCC+LCNN (baseline), ECAPA-TDNN (advanced)
- **4.4** Traditional Forensic Features: ELA, JPEG ghost, noise analysis
- **4.5** Late Fusion and Calibration: Platt scaling, isotonic regression, temperature scaling
- **4.6** Child Safety Triage: Generic NSFW + uncertainty-based escalation
- **4.7** Explainability: GradCAM + evidence packs

### 5. Experimental Setup
- **5.1** Datasets: FaceForensics++, Celeb-DF v2, DFDC, ASVspoof 2019/2021, WaveFake
- **5.2** Training Protocol: augmentation, learning rate, batch size
- **5.3** Evaluation Metrics: AUC-ROC, F1, EER, ECE, Brier Score
- **5.4** Robustness Testing: 15+ degradation transforms (JPEG, resize, blur, noise, re-encode, frame drop)

### 6. Results
- **6.1** In-Domain Performance (targets: AUC > 0.95)
- **6.2** Cross-Dataset Generalization (target: AUC > 0.85 on Celeb-DF)
- **6.3** Robustness Under Degradation (target: < 5% AUC drop under mild transforms)
- **6.4** Calibration Quality (target: ECE < 0.05)
- **6.5** Fusion Improvement (target: >= 2% AUC gain over best single model)
- **6.6** Explainability Case Studies

### 7. Ethical Considerations
- **7.1** No CSAM in Pipeline
- **7.2** Bias Analysis and Mitigation
- **7.3** Privacy Protections
- **7.4** Governance and Audit

### 8. Limitations and Future Work
- Adversarial robustness
- Real-time processing
- Continual learning
- Federated/privacy-preserving training

### 9. Conclusion

## Scientific Gaps Addressed

1. **Robustness under real-world degradation** — Systematic evaluation under compression, resizing, noise
2. **Calibration of deepfake detectors** — Platt/isotonic calibration with ECE measurement
3. **Multimodal fusion for forensics** — Image + video + audio + traditional forensics with proper calibration
4. **Ethical child safety triage without CSAM** — Generic NSFW + uncertainty + conservative policy as responsible first-pass
