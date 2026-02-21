# Astraea — Documento de Arquitetura

## Visão Geral

Astraea é um sistema forense multimodal com IA para detecção de deepfakes (imagem/vídeo/áudio) e triagem de segurança infantil. Opera como um pipeline em estágios com políticas de segurança conservadoras e trilhas de auditoria completas.

## Fluxo do Pipeline

1. **Ingestão** — Upload de mídia via `POST /v1/submissions`. Arquivo validado (bytes mágicos, tamanho), hash (SHA-256) e armazenado em S3.
2. **Pré-processamento** — Detecção facial MTCNN para imagens, amostragem uniforme de frames para vídeo, segmentação de áudio com extração de LFCC/mel-spectrograma.
3. **Triagem Rápida** — Consulta de hash conhecido, validação de arquivo.
4. **Detecção Profunda** — Execução paralela de detectores por modalidade:
   - **Imagem**: XceptionNet (baseline) + EfficientNet-B4 (avançado)
   - **Vídeo**: EfficientNet por frame + BiLSTM para consistência temporal
   - **Áudio**: LFCC+LCNN (baseline) + ECAPA-TDNN (avançado)
   - **Forense**: ELA, fantasma JPEG, análise de inconsistência de ruído
5. **Fusão + Calibração** — Fusão tardia ponderada de probabilidades calibradas (Platt/isotônica/temperatura).
6. **Triagem de Segurança Infantil** — Classificador NSFW genérico + estimador de idade aparente + motor de políticas conservador. Casos incertos → revisão humana.
7. **Pacote de Evidências** — Heatmaps GradCAM, análise espectral, logs de decisão, hash de cadeia de custódia.
8. **Relatório** — JSON estruturado + PDF (EN/PT-BR) com suporte i18n.

## Modelo de Segurança

- **RBAC**: analista → revisor → administrador → superadministrador
- **Criptografia**: SSE-S3, criptografia Fernet para itens em quarentena, TLS em trânsito
- **Auditoria**: Log append-only com cadeia de hash (SHA-256)
- **Quarentena**: Bucket S3 separado com acesso restrito

## Restrições Éticas

- O sistema NÃO coleta, gera, compartilha ou manipula CSAM
- Usa apenas datasets legais e públicos para deepfake
- Triagem de segurança infantil baseada em classificador NSFW genérico + estimativa de idade + políticas conservadoras
- Todos os casos incertos são roteados para revisão humana em ambiente seguro
- Monitoramento de viés, governança, auditoria e privacidade incluídos

## Stack Tecnológica

| Componente | Tecnologia |
|-----------|-----------|
| API | FastAPI + uvicorn |
| Fila de Tarefas | Celery + Redis |
| Banco de Dados | PostgreSQL + SQLAlchemy 2.0 (async) |
| Framework ML | PyTorch + timm |
| Armazenamento | S3 compatível (MinIO para dev) |
| Relatórios | WeasyPrint + Jinja2 |
| Autenticação | JWT (python-jose) + bcrypt (passlib) |
