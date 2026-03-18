# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Comandos

O projeto usa `uv` para gerenciamento de dependencias e ambiente virtual.

```bash
# Instalar dependencias
uv sync

# Executar a aplicacao
uv run python main.py

# Executar diretamente (com venv ativado)
python main.py
```

Nao ha testes automatizados nem linter configurado no projeto atualmente.

## Arquitetura

Aplicacao de visao computacional em tempo real que usa a webcam para reconhecer gestos de maos, combinando o modelo base do MediaPipe com um classificador customizado sklearn.

**Fluxo de execucao:**
`main.py` -> `core/webcam_recog.py:run_webcam()` -> loop de captura de frames via OpenCV -> `core/processor.py:ImageProcessor.process_frame()` -> exibicao com overlay dos gestos

**Modulos principais (`core/`):**
- `models.py` - `GestureModels`: context manager que carrega e gerencia o ciclo de vida dos tres modelos (MediaPipe `.task`, sklearn `.joblib`, label encoder `.joblib`). Usa `VisionRunningMode.VIDEO` com suporte a 2 maos.
- `processor.py` - `ImageProcessor`: recebe um frame BGR do OpenCV, converte para RGB, passa pelo MediaPipe para extrair 21 landmarks por mao, monta um vetor de features (handedness + x/y/z de cada landmark = 64 valores), executa o classificador customizado e desenha o resultado no frame.
- `webcam_recog.py` - orquestra o loop principal: inicializa `GestureModels` como context manager, instancia `ImageProcessor`, captura frames a 640x480 e exibe com `cv2.imshow`.

**Modelos necessarios (nao versionados, devem estar na raiz do projeto):**
- `gesture_recognizer.task` - modelo base do MediaPipe (download separado)
- `gesture_model.joblib` - classificador sklearn treinado (salvo em `models/`)
- `label_encoder.joblib` - encoder das labels (salvo em `models/`)

Os arquivos `.joblib` existem em `models/`, mas `webcam_recog.py` os referencia pelo caminho relativo a partir da raiz — executar de outro diretorio causa `FileNotFoundError`.

**Stack:** Python 3.12, OpenCV, MediaPipe Tasks API, scikit-learn, joblib, numpy.
