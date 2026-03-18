import cv2
import numpy as np
import base64
import time
import os
import json
from fasthtml.common import *
from starlette.responses import FileResponse
from core.models import GestureModels
from core.processor import ImageProcessor

# Model Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MP_MODEL_PATH = os.path.join(MODELS_DIR, "gesture_recognizer.task")
CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "gesture_model.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.joblib")

# Load models
models = GestureModels(
    mp_model_path=MP_MODEL_PATH,
    custom_model_path=CUSTOM_MODEL_PATH,
    encoder_path=ENCODER_PATH
).load_models()
processor = ImageProcessor(models)

app, rt = fast_app()

@rt("/assets/{path:path}")
def serve_assets(path: str):
    return FileResponse(os.path.join(BASE_DIR, "assets", path))

@rt("/")
def get():
    return Title("Reconhecimento de Gestos"), Main(
        Style("""
            body {
                margin: 0;
                padding: 0;
                font-family: 'Inter', 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
                color: #ffffff;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                min-height: 100vh;
            }
            .header-info {
                text-align: center;
                margin-bottom: 30px;
                animation: fadeIn 1s ease-in-out;
            }
            h1 {
                margin: 0;
                font-size: 2.5rem;
                font-weight: 700;
                background: -webkit-linear-gradient(#fff, #a0aec0);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .subtitle {
                font-size: 1.1rem;
                color: #cbd5e0;
                margin-top: 8px;
            }
            .glass-panel {
                display: flex;
                flex-direction: row;
                align-items: center;
                gap: 40px;
                background: rgba(255, 255, 255, 0.05);
                padding: 40px;
                border-radius: 24px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                animation: slideUp 0.8s ease-out;
            }
            .video-wrapper {
                position: relative;
                width: 640px;
                height: 480px;
                border-radius: 16px;
                overflow: hidden;
                box-shadow: 0 10px 25px rgba(0,0,0,0.5);
                background-color: #000;
                border: 2px solid rgba(255,255,255,0.1);
            }
            canvas {
                display: block;
            }
            .result-container {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                width: 320px;
                min-height: 480px;
                background: rgba(0,0,0,0.2);
                border-radius: 16px;
                padding: 20px;
                border: 1px solid rgba(255,255,255,0.05);
                transition: all 0.3s ease;
            }
            .no-gesture {
                color: #a0aec0;
                font-size: 1.2rem;
                font-weight: 500;
                margin: 0;
            }
            .hand-info-text {
                color: #e2e8f0;
                font-size: 1.1rem;
                margin: 5px 0;
                font-weight: 500;
                background: rgba(0,0,0,0.3);
                padding: 8px 15px;
                border-radius: 8px;
                width: 100%;
                text-align: center;
            }
            .gesture-image {
                display: none;
                height: 150px;
                object-fit: contain;
                margin-top: 20px;
                filter: drop-shadow(0 4px 8px rgba(0,0,0,0.4));
                animation: popIn 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            }
            @keyframes fadeIn {
                from { opacity: 0; }
                to { opacity: 1; }
            }
            @keyframes slideUp {
                from { opacity: 0; transform: translateY(30px); }
                to { opacity: 1; transform: translateY(0); }
            }
            @keyframes popIn {
                from { transform: scale(0.5); opacity: 0; }
                to { transform: scale(1); opacity: 1; }
            }
        """),
        Div(
            H1("Reconhecimento de Gestos"),
            P("Sistema Inteligente com Visão Computacional", cls="subtitle"),
            cls="header-info"
        ),
        Div(
            Div(
                Video(id="video", autoplay=True, muted=True, playsinline=True, style="display:none"),
                Canvas(id="canvas", width=640, height=480),
                cls="video-wrapper"
            ),
            Div(
                P("Aguardando gesto...", id="no_gesture_text", cls="no-gesture"),
                Div(id="hands_details", style="width: 100%; display: flex; flex-direction: column; gap: 10px; align-items: center;"),
                Img(id="gesture_image", src="", cls="gesture-image"),
                cls="result-container"
            ),
            cls="glass-panel"
        ),
        Script("""
            const video = document.getElementById('video');
            const canvas = document.getElementById('canvas');
            const ctx = canvas.getContext('2d');
            const ws = new WebSocket(`ws://${location.host}/ws`);
            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = 640;
            tempCanvas.height = 480;
            const tempCtx = tempCanvas.getContext('2d');
            let waiting = false;

            navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } }).then(stream => {
                video.srcObject = stream;
                video.play();
            });

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                createImageBitmap(new Blob([Uint8Array.from(atob(data.image.split(',')[1]), c => c.charCodeAt(0))], { type: 'image/jpeg' }))
                    .then(bitmap => {
                        ctx.drawImage(bitmap, 0, 0);
                        waiting = false;
                        
                        const gestureImg = document.getElementById('gesture_image');
                        const noGestureText = document.getElementById('no_gesture_text');
                        const handsDetails = document.getElementById('hands_details');
                        
                        handsDetails.innerHTML = '';
                        if (data.hands_info && data.hands_info.length > 0) {
                            data.hands_info.forEach(info => {
                                const p = document.createElement('p');
                                p.className = 'hand-info-text';
                                p.innerText = `${info.hand === 'Left' ? 'Esq.' : 'Dir.'}: ${info.gesture} (${Math.round(info.prob * 100)}%)`;
                                handsDetails.appendChild(p);
                            });
                        }

                        if (data.gesture) {
                            gestureImg.src = `/assets/images/gestures/${data.gesture}.png`;
                            gestureImg.style.display = 'block';
                            noGestureText.style.display = 'none';
                        } else {
                            gestureImg.style.display = 'none';
                            noGestureText.style.display = 'block';
                        }
                    });
            };

            const sendFrame = () => {
                if (ws.readyState === WebSocket.OPEN && !waiting) {
                    tempCtx.drawImage(video, 0, 0, 640, 480);
                    ws.send(JSON.stringify({ image: tempCanvas.toDataURL('image/jpeg', 0.8) }));
                    waiting = true;
                }
                requestAnimationFrame(sendFrame);
            };
            video.onplay = () => requestAnimationFrame(sendFrame);
        """)
    )

@app.ws("/ws")
async def ws(image: str, send):
    try:
        # Decode base64 frame
        data = image.split(",")[1]
        nparr = np.frombuffer(base64.b64decode(data), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Process frame
        timestamp_ms = int(time.time() * 1000)
        processed_frame, matched_gesture, hands_info = processor.process_frame(frame, timestamp_ms)

        # Encode frame back to base64
        _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        encoded_image = base64.b64encode(buffer).decode('utf-8')
        
        response_data = {
            "image": f"data:image/jpeg;base64,{encoded_image}",
            "gesture": matched_gesture,
            "hands_info": hands_info
        }
        await send(json.dumps(response_data))
    except Exception as e:
        print(f"Error processing frame: {e}")

if __name__ == "__main__":
    serve(port=5001)
