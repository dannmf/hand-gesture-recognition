import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import cv2
import numpy as np
import time
from core.models import GestureModels
from core.processor import ImageProcessor
import os

# Page configuration
st.set_page_config(
    page_title="Reconhecimento de Gestos AI",
    page_icon="🤖",
    layout="wide",
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #1e1e2f 0%, #121212 100%);
        color: #ffffff;
    }
    .stApp {
        background-color: transparent;
    }
    h1 {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        margin-bottom: 2rem !important;
    }
    .status-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 20px;
    }
    .sidebar .sidebar-content {
        background: #1a1a2e;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Reconhecimento de Gestos em Tempo Real")

# Sidebar
st.sidebar.title("Configurações")
st.sidebar.info("Este aplicativo utiliza MediaPipe e um modelo customizado para reconhecer gestos através da sua webcam.")

# Model Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MP_MODEL_PATH = os.path.join(MODELS_DIR, "gesture_recognizer.task")
CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "gesture_model.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")

# Initialize models and processor in a cached way
@st.cache_resource
def get_processor():
    models = GestureModels(
        mp_model_path=MP_MODEL_PATH,
        custom_model_path=CUSTOM_MODEL_PATH,
        encoder_path=ENCODER_PATH
    )
    models.load_models()
    return ImageProcessor(models)

try:
    processor = get_processor()
    st.sidebar.success("✅ Modelos carregados com sucesso!")
except Exception as e:
    st.error(f"Erro ao carregar modelos: {e}")
    st.stop()

class GestureVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.processor = processor
        self.last_timestamp = -1

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Calculate timestamp in ms, ensuring it is strictly increasing
        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self.last_timestamp:
            timestamp_ms = self.last_timestamp + 1
        self.last_timestamp = timestamp_ms
        
        try:
            # Process the frame
            processed_img = self.processor.process_frame(img, timestamp_ms)
        except Exception as e:
            # Fallback to original image if processing fails
            print(f"Erro no processamento: {e}")
            processed_img = img
        
        import av
        return av.VideoFrame.from_ndarray(processed_img, format="bgr24")

col1, col2 = st.columns([3, 1])

with col1:
    webrtc_ctx = webrtc_streamer(
        key="gesture-recognition",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=GestureVideoProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.markdown("""
    <div class="status-card">
        <h3>Instruções</h3>
        <p>1. Permita o acesso à sua câmera.</p>
        <p>2. Clique em <b>Start</b> para iniciar a captura.</p>
        <p>3. Faça gestos com as mãos na frente da câmera.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if webrtc_ctx.state.playing:
        st.markdown("""
        <div class="status-card" style="border-left: 5px solid #00ff00;">
            <p style="color: #00ff00;">● Live</p>
            <p>Processando frames em tempo real...</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-card" style="border-left: 5px solid #ffaa00;">
            <p style="color: #ffaa00;">○ Standby</p>
            <p>Aguardando início do stream.</p>
        </div>
        """, unsafe_allow_html=True)

st.divider()
st.caption("Desenvolvido por Antigravity AI - 2026")
