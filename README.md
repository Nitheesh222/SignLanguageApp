# Sign Language Recognition App

A complete, end-to-end computer vision project that recognizes sign language gestures in real-time. This application uses Google's MediaPipe Hand Landmarker to detect hand coordinates and a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify the gestures.

## Features

- **Data Collection:** Easily capture custom hand gestures via webcam to build your own dataset.
- **Data Preprocessing:** Extract precise 3D hand landmarks from images using MediaPipe's Tasks API.
- **Model Training:** Train a custom CNN model on your extracted hand landmarks to accurately classify signs.
- **Real-Time Recognition:** Live, low-latency sign language translation using your webcam.

## Project Structure

- `collect_data.py`: Script to capture images from your webcam for each sign class.
- `create_dataset.py`: Processes the raw images, extracts hand landmarks using MediaPipe, and saves them for training.
- `train_model.py`: Builds and trains the CNN classifier using the processed dataset.
- `realtime_recognition.py`: The main application script that captures live video, detects hand landmarks, and predicts the sign using the trained model.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
   cd YOUR_REPOSITORY_NAME
   ```

2. **Install the required dependencies:**
   Make sure you have Python installed. Then, run:
   ```bash
   pip install -r requirements.txt
   ```

## Usage Workflow

If you want to train your own custom signs, follow these steps in order:

1. **Collect Data:** Run `python collect_data.py` to open your webcam and capture image samples for different signs.
2. **Process Dataset:** Run `python create_dataset.py` to convert those images into a structured dataset of hand landmarks (`data.pickle`).
3. **Train Model:** Run `python train_model.py` to train the neural network. This will generate a `cnn_model.keras` file.
4. **Live Recognition:** Run `python realtime_recognition.py` to start the live translation via your webcam!

## Technologies Used

- Python
- OpenCV (cv2)
- MediaPipe (Tasks API)
- TensorFlow / Keras
- NumPy & Scikit-learn

## Important Note

The trained model (`cnn_model.keras`), MediaPipe task file (`hand_landmarker.task`), and raw dataset files are ignored in this repository by `.gitignore` due to their large file sizes. You will need to generate them locally using the steps outlined above.
