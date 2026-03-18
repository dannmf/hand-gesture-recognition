# Computer Vision App - Reconhecimento de Gestos

Projeto de estudo de **redes neurais convolucionais e visao computacional**, construido para explorar na pratica como modelos de deep learning conseguem interpretar movimentos humanos em tempo real a partir de imagens de camera.

A aplicacao reconhece gestos de maos usando a webcam, combinando o modelo pre-treinado do MediaPipe com um classificador customizado treinado em scikit-learn.

---

## Conceitos Fundamentais

### Redes Neurais Convolucionais (CNNs)

Redes Neurais Convolucionais sao arquiteturas de deep learning especialmente projetadas para processar dados com estrutura de grade, como imagens. Em vez de conectar todos os pixels a todos os neuronios (o que seria computacionalmente inviavel), as CNNs aplicam filtros (kernels) que deslizam sobre a imagem detectando padroes locais.

As tres operacoes principais de uma CNN sao:

- **Convolucao**: o filtro desliza sobre a imagem multiplicando valores pixel a pixel, produzindo um mapa de ativacao que destaca onde aquele padrao aparece
- **Pooling**: reduz a resolucao espacial do mapa de ativacao preservando as informacoes mais relevantes, tornando o modelo mais eficiente e robusto a pequenas translacoes
- **Classificacao (fully connected)**: as ultimas camadas achatam os mapas de ativacao e produzem a predicao final

No contexto deste projeto, o MediaPipe usa internamente uma CNN para detectar a presenca e a posicao das maos no frame de video, extraindo os 21 pontos chave (landmarks) de cada mao.

### MediaPipe e Hand Landmarks

O MediaPipe e um framework do Google que disponibiliza pipelines de ML pre-treinados para tarefas de visao computacional. O modelo de deteccao de maos detecta 21 landmarks por mao, cada um com coordenadas `x`, `y` e `z` normalizadas em relacao ao tamanho do frame:

```
0: WRIST
1-4:  polegar (CMC, MCP, IP, TIP)
5-8:  indicador (MCP, PIP, DIP, TIP)
9-12: medio (MCP, PIP, DIP, TIP)
13-16: anelar (MCP, PIP, DIP, TIP)
17-20: minimo (MCP, PIP, DIP, TIP)
```

O modelo opera no modo `VIDEO`, recebendo frames com timestamps incrementais para aproveitar o rastreamento temporal entre frames.

### Vetor de Features

Para cada mao detectada, o projeto monta um vetor de features com **64 valores**:

```
[handedness, x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]
  1 valor       3 valores por landmark x 21 landmarks = 63 valores
```

O `handedness` codifica qual mao foi detectada: `0` para esquerda, `1` para direita. Esse valor ajuda o classificador a distinguir gestos que sao espelhados entre as maos.

### Classificador Customizado (sklearn)

Sobre os landmarks extraidos pelo MediaPipe, o projeto treina um classificador sklearn que aprende a associar configuracoes especificas de landmarks a nomes de gestos.

O fluxo de predicao e:

1. MediaPipe extrai os 21 landmarks do frame
2. Os landmarks sao montados no vetor de 64 features
3. O classificador sklearn prediz o indice da classe (`predict`)
4. A probabilidade da predicao e obtida com `predict_proba`
5. O `LabelEncoder` converte o indice de volta ao nome do gesto

### Modo VIDEO vs LIVE_STREAM

O MediaPipe oferece tres modos de execucao: `IMAGE` (frame unico), `VIDEO` (frames com timestamps) e `LIVE_STREAM` (callback assincrono). Este projeto usa o modo `VIDEO`, que e sincrono e permite rastreamento temporal entre frames, sendo adequado para loops de captura frame a frame com OpenCV.

---

## Estilizacao com Python

O projeto usa duas interfaces diferentes, cada uma com uma abordagem propria para estilizacao via Python.

### FastHTML (`app.py`)

O [FastHTML](https://fastht.ml) e um framework que permite construir HTML diretamente em Python usando uma API de componentes. Todo o CSS e embutido no proprio codigo Python, sem arquivos `.css` separados:

```python
Style("""
    body {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #ffffff;
    }
    .glass-panel {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
""")
```

O efeito visual principal e o **glassmorphism**: paineis semi-transparentes com `backdrop-filter: blur` sobre um fundo gradiente escuro, criando a sensacao de vidro fosco. Animacoes CSS (`fadeIn`, `slideUp`, `popIn`) sao definidas com `@keyframes` e aplicadas via `animation` nos elementos.

A comunicacao entre frontend e backend e feita por **WebSocket**: o JavaScript captura frames da webcam, envia como base64 via `ws.send()`, e o servidor Python processa o frame com OpenCV + MediaPipe e devolve o frame processado junto com os dados do gesto.

### Streamlit (`app_streamlit.py`)

O Streamlit e um framework que transforma scripts Python em aplicacoes web automaticamente. A estilizacao customizada e injetada via `st.markdown()` com `unsafe_allow_html=True`:

```python
st.markdown("""
    <style>
    h1 {
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
""", unsafe_allow_html=True)
```

O processamento de video usa `streamlit-webrtc`, que abstrai a captura WebRTC e expoe uma interface de `VideoProcessorBase` onde cada frame e processado no metodo `recv`.

---

## Estrutura do Projeto

```
computer_vision_app/
├── main.py                  # Ponto de entrada para execucao via terminal (OpenCV)
├── app.py                   # Interface web com FastHTML e WebSocket
├── app_streamlit.py         # Interface web com Streamlit e WebRTC
├── pyproject.toml           # Dependencias e configuracao do projeto (uv)
│
├── core/                    # Modulos principais da aplicacao
│   ├── __init__.py
│   ├── models.py            # GestureModels: carregamento e ciclo de vida dos modelos
│   ├── processor.py         # ImageProcessor: extracao de landmarks e predicao
│   └── webcam_recog.py      # Loop principal de captura e exibicao via OpenCV
│
├── models/                  # Arquivos de modelo (nao versionados, baixar separadamente)
│   ├── gesture_recognizer.task   # Modelo base do MediaPipe
│   ├── gesture_model.joblib      # Classificador sklearn treinado
│   └── label_encoder.joblib      # Encoder das labels dos gestos
│
└── assets/
    └── images/
        └── gestures/        # Imagens PNG de cada gesto reconhecido
```

---

## Instalacao e Execucao

O projeto usa `uv` para gerenciamento de dependencias.

```bash
# Instalar dependencias
uv sync
```

Antes de executar, baixe o modelo base do MediaPipe:

```bash
curl -L "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task" \
  -o models/gesture_recognizer.task
```

Os arquivos `gesture_model.joblib` e `label_encoder.joblib` sao modelos treinados e devem ser gerados ou obtidos separadamente.

### Interface Terminal (OpenCV)

```bash
uv run python main.py
```

Abre a webcam em uma janela do OpenCV. Pressione `q` para sair.

### Interface Web (FastHTML)

```bash
uv run python app.py
```

Acessa em `http://localhost:5001`. Usa WebSocket para streaming de frames em tempo real.

### Interface Web (Streamlit)

```bash
uv run streamlit run app_streamlit.py
```

---

## Stack

| Tecnologia | Versao | Papel |
|---|---|---|
| Python | 3.12 | Linguagem principal |
| OpenCV | >= 4.13 | Captura e manipulacao de frames |
| MediaPipe Tasks API | >= 0.10 | Deteccao de landmarks de maos |
| scikit-learn | >= 1.8 | Classificador customizado de gestos |
| joblib | >= 1.5 | Serializacao dos modelos treinados |
| numpy | >= 2.4 | Operacoes matriciais nos vetores de features |
| FastHTML | >= 0.12 | Interface web com WebSocket |
| Streamlit | >= 1.55 | Interface web alternativa com WebRTC |
