"""
Step 1: Collect Images
Opens your webcam and captures images for each ASL letter (A-Z).
Images are saved into data/<letter>/ folders.
"""
import os
import cv2
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# All 26 alphabet letters
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
dataset_size = 200  # 200 images per letter

def main():
    # Clear old data if it exists
    if os.path.exists(DATA_DIR):
        print("  Removing old dataset...")
        shutil.rmtree(DATA_DIR)

    os.makedirs(DATA_DIR)

    # Create folders for each letter
    for letter in CLASSES:
        os.makedirs(os.path.join(DATA_DIR, letter), exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    print("=" * 55)
    print("  ASL Dataset Collection — A to Z")
    print("=" * 55)
    print(f"  Letters: A - Z (26 classes)")
    print(f"  Images per letter: {dataset_size}")
    print(f"  Total images: {len(CLASSES) * dataset_size}")
    print("=" * 55)

    for idx, letter in enumerate(CLASSES):
        class_dir = os.path.join(DATA_DIR, letter)

        # Wait screen — show the user which letter to sign
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Dark overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 25), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

            # Progress
            cv2.putText(frame, f"Letter {idx+1}/26: Show sign for '{letter}'",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2, cv2.LINE_AA)
            cv2.putText(frame, "Press 'Q' when ready to capture",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

            # Big letter display in center
            text_size = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 5.0, 8)[0]
            tx = (w - text_size[0]) // 2
            ty = (h + text_size[1]) // 2 + 30
            cv2.putText(frame, letter, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 5.0, (50, 50, 60), 8, cv2.LINE_AA)
            cv2.putText(frame, letter, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 255, 130), 4, cv2.LINE_AA)

            cv2.imshow('ASL Data Collection', frame)
            if cv2.waitKey(25) == ord('q'):
                break

        # Capture images
        counter = 0
        while counter < dataset_size:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Save the frame
            save_path = os.path.join(class_dir, f'{letter}_{counter}.jpg')
            cv2.imwrite(save_path, frame)

            # Show progress overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 25), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)

            # Progress bar
            progress = int((counter / dataset_size) * 300)
            cv2.rectangle(frame, (20, 60), (320, 72), (50, 50, 60), -1)
            cv2.rectangle(frame, (20, 60), (20 + progress, 72), (0, 255, 130), -1)

            cv2.putText(frame, f"Capturing '{letter}': {counter+1}/{dataset_size}  |  Overall: {idx+1}/26",
                        (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow('ASL Data Collection', frame)
            cv2.waitKey(25)
            counter += 1

        print(f"  [{idx+1:2d}/26]  '{letter}' — {dataset_size} images captured")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print(f"  Done! Captured {len(CLASSES) * dataset_size} total images.")
    print(f"  Saved to: {DATA_DIR}")
    print(f"\n  Next: run create_dataset.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
