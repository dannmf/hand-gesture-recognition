import os
import joblib
import mediapipe as mp

class GestureModels:
    def __init__(self, mp_model_path="gesture_recognizer.task", 
                 custom_model_path="gesture_model.joblib", 
                 encoder_path="label_encoder.joblib"):
        self.mp_model_path = mp_model_path
        self.custom_model_path = custom_model_path
        self.encoder_path = encoder_path
        
        self.clf = None
        self.label_encoder = None
        self.recognizer = None

    def load_models(self):
        """Carrega os modelos se existirem."""
        if not all(os.path.exists(p) for p in [self.mp_model_path, self.custom_model_path, self.encoder_path]):
            raise FileNotFoundError("Erro: Um ou mais arquivos de modelo não foram encontrados.")

        # Carrega o modelo customizado e o encoder
        self.clf = joblib.load(self.custom_model_path)
        self.label_encoder = joblib.load(self.encoder_path)

        # Inicializa o modelo do MediaPipe Tasks
        BaseOptions = mp.tasks.BaseOptions
        GestureRecognizer = mp.tasks.vision.GestureRecognizer
        GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=self.mp_model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        
        self.recognizer = GestureRecognizer.create_from_options(options)
        return self

    def __enter__(self):
        return self.load_models()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.recognizer is not None:
            try:
                self.recognizer.close()
            except Exception as e:
                print(f"Aviso ao fechar recognizer: {e}")
