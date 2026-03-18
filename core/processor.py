import cv2
import numpy as np
import mediapipe as mp

class ImageProcessor:
    def __init__(self, models):
        """
        :param models: Instância de GestureModels já carregada.
        """
        self.models = models
        self.mp_hands = mp.tasks.vision.HandLandmarksConnections
        self.mp_drawing = mp.tasks.vision.drawing_utils
        self.mp_drawing_styles = mp.tasks.vision.drawing_styles

    def process_frame(self, frame, timestamp_ms):
        """
        Recebe uma imagem (bgr de opencv) e retorna a imagem processada com desenhos.
        """
        # Inverte o frame horizontalmente para efeito de espelho
        frame = cv2.flip(frame, 1)
        
        # Converte para RGB para o MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Extrai landmarks usando MediaPipe
        recognition_result = self.models.recognizer.recognize_for_video(mp_image, timestamp_ms)

        matched_gesture = None
        gestures_detected = []
        hands_info = []
        if recognition_result.hand_landmarks:
            for i, hand_landmarks in enumerate(recognition_result.hand_landmarks):
                # 1. Desenha os landmarks
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style())

                # 2. Prepara dados para o modelo customizado
                hand_label = recognition_result.handedness[i][0].category_name
                handedness_val = 0 if hand_label == 'Left' else 1
                
                landmarks_array = [handedness_val]
                for lm in hand_landmarks:
                    landmarks_array.extend([lm.x, lm.y, lm.z])
                
                # Converte para o formato esperado pelo sklearn
                features = np.array(landmarks_array).reshape(1, -1)
                
                # Predição do modelo customizado
                prediction_idx = self.models.clf.predict(features)[0]
                prediction_prob = np.max(self.models.clf.predict_proba(features))
                gesture_name = self.models.label_encoder.inverse_transform([prediction_idx])[0]
                gestures_detected.append(gesture_name)

                # Salva os dados de resultado e não desenha mais na câmera
                hands_info.append({
                    "hand": hand_label,
                    "gesture": gesture_name,
                    "prob": float(prediction_prob)
                })
                            
            if len(gestures_detected) == 2 and gestures_detected[0] == gestures_detected[1]:
                matched_gesture = gestures_detected[0].lower()
        
        return frame, matched_gesture, hands_info
