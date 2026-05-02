







"""
Step 4: Real-Time Sign Language Recognition
Uses MediaPipe Hand Landmarker (Tasks API) for hand detection
and the trained Ensemble model for sign classification.
Features: smoothed prediction (majority vote), confidence threshold.
"""
import os
import pickle
import cv2
import numpy as np
import math
import time
import urllib.request
from collections import Counter
import tensorflow as tf

# MediaPipe Tasks API imports
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ─── Configuration ───────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_META_PATH = os.path.join(BASE_DIR, 'model.p')
KERAS_MODEL_PATH = os.path.join(BASE_DIR, 'cnn_model.keras')
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
HAND_MODEL_FILE = os.path.join(BASE_DIR, 'hand_landmarker.task')

# Label mapping — folder names map directly to letters
labels_dict = {letter: letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}

# ─── Color Palette ───────────────────────────────────────────
BG_DARK       = (25, 25, 30)
BG_PANEL      = (35, 35, 42)
BG_HEADER     = (18, 18, 22)
ACCENT_GREEN  = (100, 255, 180)
ACCENT_CYAN   = (220, 200, 0)
ACCENT_YELLOW = (0, 220, 255)
TEXT_WHITE     = (240, 240, 240)
TEXT_DIM       = (140, 140, 150)
TEXT_MUTED     = (80, 80, 90)
RED_ALERT     = (80, 80, 255)

# ─── MediaPipe Drawing Constants ─────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]


# ─── Drawing Helpers ─────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, thickness, radius=10):
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)


def draw_filled_rounded_rect(img, pt1, pt2, color, radius=10, alpha=1.0):
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    else:
        np.copyto(img, overlay)


def draw_progress_bar(img, x, y, w, h, value, max_val, color, bg_color=(60, 60, 70)):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int((value / max(max_val, 1)) * w)
    fill_w = min(fill_w, w)
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), color, -1)


def draw_hand_landmarks(frame, hand_landmarks, W, H):
    """Draw hand landmarks and connections on the frame."""
    points = []
    for lm in hand_landmarks:
        px = int(lm.x * W)
        py = int(lm.y * H)
        points.append((px, py))

    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 130), 2)

    # Draw landmark points
    for px, py in points:
        cv2.circle(frame, (px, py), 4, (0, 200, 255), -1)
        cv2.circle(frame, (px, py), 6, (0, 150, 200), 1)


# ─── Main Application ────────────────────────────────────────
def main():
    # Check for trained model
    if not os.path.exists(MODEL_META_PATH) or not os.path.exists(KERAS_MODEL_PATH):
        print("Error: Model files not found!")
        print("Please run the pipeline in order:")
        print("  1. python collect_data.py")
        print("  2. python create_dataset.py")
        print("  3. python train_model.py")
        print("  4. python realtime_recognition.py")
        return

    # Download hand landmarker model if needed
    if not os.path.exists(HAND_MODEL_FILE):
        print("Downloading hand landmarker model...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_FILE)
        print("Download complete.")

    # Load trained TensorFlow CNN and LabelEncoder
    meta_dict = pickle.load(open(MODEL_META_PATH, 'rb'))
    label_encoder = meta_dict['label_encoder']
    cnn_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    print("[INFO] TensorFlow CNN loaded.")

    # Setup MediaPipe Hand Landmarker (Tasks API)
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1
    )
    detector = vision.HandLandmarker.create_from_options(options)
    print("[INFO] MediaPipe Hand Landmarker ready.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Canvas layout
    PANEL_W = 320
    CANVAS_W = cam_w + PANEL_W
    CANVAS_H = max(cam_h, 520)

    # State
    prediction_history = []      # word-builder history
    smooth_buffer = []           # smoothing window (last N raw predictions)
    SMOOTH_WINDOW = 7            # majority-vote over 7 frames
    CONFIDENCE_THRESHOLD = 0.40  # only accept predictions ≥ 40% confidence
    current_sign = "—"
    current_confidence = 0.0
    fps_timer = time.time()
    fps = 0
    frame_count = 0
    hand_detected = False

    print("\n  Real-Time Sign Language Recognition")
    print("  Press 'Q' to quit | 'C' to clear history\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1
        H, W, _ = frame.shape

        # FPS
        if time.time() - fps_timer >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_timer = time.time()

        # ── Hand Detection ──
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)

        hand_detected = False
        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            hand_detected = True
            hand_landmarks = result.hand_landmarks[0]

            # Draw landmarks on camera feed
            draw_hand_landmarks(frame, hand_landmarks, W, H)

            # Extract features for prediction
            data_aux = []
            x_ = []
            y_ = []

            for lm in hand_landmarks:
                x_.append(lm.x)
                y_.append(lm.y)

            for lm in hand_landmarks:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))

            # Bounding box
            x1 = int(min(x_) * W) - 15
            y1 = int(min(y_) * H) - 15
            x2 = int(max(x_) * W) + 15
            y2 = int(max(y_) * H) + 15
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(W, x2)
            y2 = min(H, y2)

            # Predict using CNN
            try:
                # Shape for 1D CNN: (batch_size, timesteps, channels) => (1, 42, 1)
                feat = np.asarray(data_aux, dtype=np.float32).reshape(1, len(data_aux), 1)
                proba = cnn_model.predict(feat, verbose=0)[0]
                raw_confidence = float(np.max(proba))
                class_index = np.argmax(proba)
                raw_prediction = label_encoder.inverse_transform([class_index])[0]

                # ── Smoothing: majority vote over last N frames ──
                if raw_confidence >= CONFIDENCE_THRESHOLD:
                    smooth_buffer.append(raw_prediction)
                if len(smooth_buffer) > SMOOTH_WINDOW:
                    smooth_buffer.pop(0)

                if smooth_buffer:
                    smoothed = Counter(smooth_buffer).most_common(1)[0][0]
                    current_sign = smoothed
                    current_confidence = raw_confidence
                else:
                    current_sign = "—"
                    current_confidence = 0.0

                predicted_character = current_sign

                # Bounding box with pulse effect
                pulse = int(abs(math.sin(time.time() * 3)) * 60) + 195
                box_color = (0, pulse, int(pulse * 0.7))
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

                # Label tag above box
                tag_w = 55
                cv2.rectangle(frame, (x1, y1 - 35), (x1 + tag_w, y1), box_color, -1)
                cv2.putText(frame, predicted_character, (x1 + 10, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)

                # Track word-builder history
                if predicted_character not in ("—", "?"):
                    if len(prediction_history) == 0 or prediction_history[-1] != predicted_character:
                        prediction_history.append(predicted_character)
                        if len(prediction_history) > 20:
                            prediction_history.pop(0)
            except Exception:
                current_sign = "?"
                current_confidence = 0.0
        else:
            current_sign = "—"
            current_confidence = 0.0
            smooth_buffer.clear()  # reset smoothing when hand leaves frame

        # ── Build canvas ──
        canvas = np.full((CANVAS_H, CANVAS_W, 3), BG_DARK, dtype=np.uint8)
        canvas[0:cam_h, 0:cam_w] = frame

        # ── RIGHT PANEL ──
        px = cam_w
        draw_filled_rounded_rect(canvas, (px + 8, 8), (px + PANEL_W - 8, CANVAS_H - 8), BG_PANEL, 12)

        # Header
        draw_filled_rounded_rect(canvas, (px + 16, 16), (px + PANEL_W - 16, 70), BG_HEADER, 8)
        cv2.putText(canvas, "ASL RECOGNIZER", (px + 28, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, ACCENT_GREEN, 2, cv2.LINE_AA)

        # Status dot
        status_color = ACCENT_GREEN if hand_detected else RED_ALERT
        cv2.circle(canvas, (px + PANEL_W - 35, 43), 8, status_color, -1)
        cv2.circle(canvas, (px + PANEL_W - 35, 43), 10, status_color, 1)

        # Big letter
        draw_filled_rounded_rect(canvas, (px + 16, 85), (px + PANEL_W - 16, 230), (45, 45, 55), 10)
        letter_color = ACCENT_GREEN if current_sign not in ("—", "?") else TEXT_MUTED
        text_size = cv2.getTextSize(current_sign, cv2.FONT_HERSHEY_SIMPLEX, 4.0, 6)[0]
        text_x = px + (PANEL_W // 2) - (text_size[0] // 2)
        cv2.putText(canvas, current_sign, (text_x, 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 4.0, letter_color, 6, cv2.LINE_AA)

        # Status message
        status_msg = "Hand Detected" if hand_detected else "Show your hand"
        desc_size = cv2.getTextSize(status_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        desc_x = px + (PANEL_W // 2) - (desc_size[0] // 2)
        cv2.putText(canvas, status_msg, (desc_x, 222),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_DIM, 1, cv2.LINE_AA)

        # Confidence bar
        cv2.putText(canvas, "CONFIDENCE", (px + 22, 258),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_DIM, 1, cv2.LINE_AA)
        bar_color = ACCENT_GREEN if current_confidence > 0.6 else ACCENT_YELLOW if current_confidence > 0.3 else RED_ALERT
        draw_progress_bar(canvas, px + 22, 265, PANEL_W - 80, 14, current_confidence, 1.0, bar_color)
        cv2.putText(canvas, f"{current_confidence * 100:.0f}%", (px + PANEL_W - 52, 277),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_WHITE, 1, cv2.LINE_AA)

        cv2.putText(canvas, "DETECTION", (px + 22, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, "MediaPipe + TensorFlow CNN", (px + 22, 332),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ACCENT_CYAN, 1, cv2.LINE_AA)

        # Word builder
        history_y = 360
        cv2.putText(canvas, "WORD BUILDER", (px + 22, history_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_DIM, 1, cv2.LINE_AA)
        draw_filled_rounded_rect(canvas, (px + 16, history_y + 5), (px + PANEL_W - 16, history_y + 50), (30, 30, 38), 6)
        word = " ".join(prediction_history[-12:])
        cv2.putText(canvas, word if word else "...", (px + 24, history_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_WHITE, 1, cv2.LINE_AA)

        # Stats
        stats_y = history_y + 70
        cv2.putText(canvas, "SYSTEM", (px + 22, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"FPS: {fps}", (px + 22, stats_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Resolution: {cam_w}x{cam_h}", (px + 22, stats_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Classes: {list(labels_dict.values())}", (px + 22, stats_y + 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_DIM, 1, cv2.LINE_AA)

        # Footer
        footer_y = CANVAS_H - 30
        draw_filled_rounded_rect(canvas, (px + 16, footer_y - 10), (px + PANEL_W - 16, footer_y + 15), BG_HEADER, 6)
        cv2.putText(canvas, "[Q] Quit  |  [C] Clear History", (px + 28, footer_y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imshow("Real-Time Sign Language Recognition", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('c') or key == ord('C'):
            prediction_history.clear()

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")


if __name__ == "__main__":
    main()
