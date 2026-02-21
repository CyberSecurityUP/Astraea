Você é um pesquisador e engenheiro sênior de IA Forense (multimodal) e Segurança, especializado em detecção de deepfakes e sistemas de proteção infantil. Eu quero que você desenhe e detalhe um projeto científico completo, com arquitetura, pipeline, modelos, avaliação e plano de publicação.

OBJETIVO
Criar um sistema multimodal de detecção em estágios para:
1) Deepfake (imagem/vídeo/áudio)
2) Triagem de risco para proteção infantil (sem usar, coletar, gerar ou solicitar CSAM). O sistema deve ser orientado a prevenção e revisão humana segura quando necessário.

RESTRIÇÕES ÉTICAS E LEGAIS (OBRIGATÓRIO)
- Não sugerir nenhuma forma de obter, coletar, compartilhar, gerar ou manipular CSAM.
- Trabalhar apenas com datasets legais e públicos para deepfake e conteúdo não-CSAM.
- Para proteção infantil, propor abordagem de triagem baseada em conteúdo sexual genérico + incerteza + políticas conservadoras + revisão humana em ambiente seguro.
- Incluir seção de mitigação de vieses, governança, auditoria e privacidade.

ENTREGÁVEIS
1) Arquitetura em camadas (ingestão, pré-processamento, triagem rápida, modelos profundos, fusão/calibração, explicabilidade, auditoria, armazenamento seguro, revisão humana).
2) Especificação de componentes e interfaces (microserviços ou módulos), com diagrama textual e fluxos.
3) Proposta de modelos:
   - Deepfake imagem/vídeo: pelo menos 2 abordagens (baseline + avançada), com robustez a compressão e reupload.
   - Deepfake áudio: abordagem anti-spoofing.
   - Forense tradicional: features de compressão/ruído como sinais auxiliares.
   - Fusão multimodal (late fusion) + calibração de probabilidades.
4) Plano de avaliação:
   - métricas (AUC, F1, EER para anti-spoof, calibration error, robustness tests)
   - testes de stress: recompressão, crop, blur, re-encode, frame drop
   - validação cruzada e generalização out-of-domain
5) Explicabilidade e evidências forenses:
   - como gerar heatmaps e extrair “evidence pack”
   - como registrar decisões e trilha de auditoria
6) Segurança do sistema:
   - criptografia em repouso e em trânsito
   - RBAC e segregação de dados
   - logs imutáveis
   - quarentena para itens suspeitos
7) Roadmap em 3 fases:
   Fase 1: MVP científico reprodutível
   Fase 2: robustez + calibração + explicabilidade forte
   Fase 3: produto/serviço com revisão humana segura
8) Estrutura de artigo acadêmico:
   - problema, contribuições, metodologia, experimentos, resultados, limitações, ética
   - quais lacunas científicas o projeto ataca (ex.: robustez adversarial, generalização, calibração, viés)

STACK DE IMPLEMENTAÇÃO DESEJADA
- Python, PyTorch
- FastAPI para serviço
- Postgres para metadados
- Armazenamento de objetos (S3 compatível)
- Pipeline assíncrono (Celery/RQ) opcional
- Saída JSON + relatório PDF

FORMATO DA RESPOSTA
- Comece com o diagrama textual da arquitetura.
- Depois descreva cada módulo com entradas/saídas.
- Em seguida, detalhe modelos e estratégias.
- Depois o plano de experimentos e métricas.
- Finalize com roadmap e outline do paper.

IMPORTANTE
Se algum detalhe estiver incerto, assuma uma solução razoável e explique as escolhas. Não inclua nada ilegal ou que facilite abuso.


Em ingles e portugues i8n multi idioma
