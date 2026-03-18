import cv2
from pathlib import Path

try:
    from .models import GestureModels
    from .processor import ImageProcessor
except ImportError:
    from models import GestureModels
    from processor import ImageProcessor

def run_webcam():
    # Caminhos para os modelos
    MODELS_DIR = Path(__file__).parent.parent / "models"
    MP_MODEL_PATH = str(MODELS_DIR / "gesture_recognizer.task")
    CUSTOM_MODEL_PATH = str(MODELS_DIR / "gesture_model.joblib")
    ENCODER_PATH = str(MODELS_DIR / "label_encoder.joblib")

    print("--- Inicializando sistema de reconhecimento ---")
    
    try:
        with GestureModels(MP_MODEL_PATH, CUSTOM_MODEL_PATH, ENCODER_PATH) as models:
            processor = ImageProcessor(models)
            
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            print("\nIniciando reconhecimento... Pressione 'q' para sair.")

            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    print("Erro ao acessar a webcam.")
                    break

                # Timestamp para o MediaPipe Tasks (modo VIDEO)
                timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
                
                # PROCESSAMENTO: input frame -> output frame
                output_frame = processor.process_frame(frame, timestamp_ms)

                cv2.imshow('Custom Gesture Recognition', output_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()
            
    except FileNotFoundError as e:
        print(f"Erro: {e}")
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")

if __name__ == "__main__":
    run_webcam()

