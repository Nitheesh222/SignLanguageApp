"""
Step 2: Create Dataset
Processes collected images using MediaPipe Hand Landmarker (Tasks API)
to extract hand landmarks. Saves to data.pickle.
"""
import os
import pickle
import cv2
import numpy as np
import urllib.request

# MediaPipe Tasks API imports
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_FILE = os.path.join(BASE_DIR, 'hand_landmarker.task')


def download_model():
    """Download the MediaPipe hand landmarker model if not present."""
    if not os.path.exists(MODEL_FILE):
        print("  Downloading hand_landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("  Download complete.")
    else:
        print("  Model file already exists.")


def main():
    print("=" * 50)
    print("  Creating Dataset from Collected Images")
    print("=" * 50)

    download_model()

    # Create the hand landmarker
    base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1
    )
    detector = vision.HandLandmarker.create_from_options(options)

    data = []
    labels = []

    for dir_ in sorted(os.listdir(DATA_DIR)):
        dir_path = os.path.join(DATA_DIR, dir_)
        if not os.path.isdir(dir_path):
            continue

        img_files = os.listdir(dir_path)
        print(f"\n  Processing class '{dir_}' ({len(img_files)} images)...")
        processed = 0
        skipped = 0

        for img_path in img_files:
            img_full_path = os.path.join(dir_path, img_path)
            img = cv2.imread(img_full_path)
            if img is None:
                skipped += 1
                continue

            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            # Detect hands
            result = detector.detect(mp_image)

            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                data_aux = []
                x_ = []
                y_ = []

                hand_landmarks = result.hand_landmarks[0]

                for landmark in hand_landmarks:
                    x_.append(landmark.x)
                    y_.append(landmark.y)

                for landmark in hand_landmarks:
                    data_aux.append(landmark.x - min(x_))
                    data_aux.append(landmark.y - min(y_))

                data.append(data_aux)
                labels.append(dir_)
                processed += 1
            else:
                skipped += 1

        print(f"    Processed: {processed} | Skipped (no hand found): {skipped}")

    pickle_path = os.path.join(BASE_DIR, 'data.pickle')
    with open(pickle_path, 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)

    print(f"\n  Dataset saved to '{pickle_path}'")
    print(f"  Total samples: {len(data)}")
    print(f"\n  Next step: run train_model.py")


if __name__ == "__main__":
    main()
