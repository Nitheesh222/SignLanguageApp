"""
Step 3: Train Classifier using CNN (TensorFlow/Keras)
Trains a 1D Convolutional Neural Network on the extracted hand landmark data.
Saves the trained TensorFlow model to 'cnn_model.keras' and metadata to 'model.p'.
"""
import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PICKLE_PATH = os.path.join(BASE_DIR, 'data.pickle')
MODEL_META_PATH = os.path.join(BASE_DIR, 'model.p')
KERAS_MODEL_PATH = os.path.join(BASE_DIR, 'cnn_model.keras')

print("=" * 60)
print("  Training Sign Language CNN (TensorFlow)")
print("=" * 60)

if not os.path.exists(PICKLE_PATH):
    print(f"\n  Error: '{PICKLE_PATH}' not found!")
    print("  Please run create_dataset.py first.")
    exit()

data_dict = pickle.load(open(PICKLE_PATH, 'rb'))

# ── 1. Prepare Features (Padding if needed) ──
raw_data = data_dict['data']
max_len = max(len(d) for d in raw_data)
padded_data = []
for d in raw_data:
    padded = list(d) + [0.0] * (max_len - len(d))
    padded_data.append(padded)

X = np.asarray(padded_data, dtype=np.float32)
labels = np.asarray(data_dict['labels'])

# Reshape for 1D CNN: (samples, timesteps/features, channels)
X = X.reshape((X.shape[0], X.shape[1], 1))

# ── 2. Encode Labels to Integers ──
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)
unique_classes = label_encoder.classes_
num_classes = len(unique_classes)

print(f"\n  Total Samples : {len(X)}")
print(f"  Input Shape   : {X.shape[1:]}")
print(f"  Classes ({num_classes}) : {list(unique_classes)}")

# ── 3. Train / Test Split (70% Train, 30% Test) ──
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, shuffle=True, stratify=y, random_state=42
)

print(f"\n  Training set : {len(x_train)} samples  (70%)")
print(f"  Test set     : {len(x_test)} samples  (30%)")

# ── 4. Build CNN Model in TensorFlow ──
model = Sequential([
    Input(shape=(X.shape[1], 1)),
    
    Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    
    Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── 5. Train Model ──
print("\n  Training CNN... (this may take a moment)")
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
checkpoint = ModelCheckpoint(KERAS_MODEL_PATH, monitor='val_accuracy', save_best_only=True)

history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# ── 6. Evaluate ──
print("\n  Evaluating on Test Set...")
# Load the best model from the checkpoint
model = tf.keras.models.load_model(KERAS_MODEL_PATH)
y_predict_prob = model.predict(x_test)
y_predict = np.argmax(y_predict_prob, axis=1)

test_acc = accuracy_score(y_test, y_predict)
print(f"\n{'=' * 60}")
print(f"  Test Accuracy  : {test_acc * 100:.2f}%")
print(f"{'=' * 60}\n")

print("  Per-class Report:")
print(classification_report(y_test, y_predict, target_names=unique_classes))

# ── 7. Save Metadata ──
# We save the max_len and the label encoder to 'model.p' so realtime script can use them
with open(MODEL_META_PATH, 'wb') as f:
    pickle.dump({
        'max_len': max_len,
        'label_encoder': label_encoder
    }, f)

print(f"  TensorFlow Keras Model saved to '{KERAS_MODEL_PATH}'")
print(f"  Metadata saved to '{MODEL_META_PATH}'")
print(f"\n  Next step: run realtime_recognition.py")
