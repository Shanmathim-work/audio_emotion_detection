import sys
import os
import librosa
import numpy as np
import pickle

# -----------------------------
# 1️⃣ Load the trained model and scaler
# -----------------------------
model_path = "Models/audio_emotion_model.pkl"
scaler_path = "Models/audio_scaler.pkl"

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    print("❌ Model or scaler not found. Make sure to train the model first.")
    exit()

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

print("✅ Model and scaler loaded successfully!")

# -----------------------------
# 2️⃣ Feature extraction (must match training)
# -----------------------------
def extract_features(file_path):
    audio, sr = librosa.load(file_path, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# -----------------------------
# 3️⃣ Get audio file path from command line
# -----------------------------
if len(sys.argv) < 2:
    print("❌ Please provide a .wav file path")
    exit()

audio_file = sys.argv[1]

if not os.path.exists(audio_file):
    print(f"❌ Audio file not found: {audio_file}")
    exit()

# -----------------------------
# 4️⃣ Predict emotion
# -----------------------------
features = extract_features(audio_file).reshape(1, -1)
features = scaler.transform(features)  # scale features same as training

prediction = model.predict(features)[0]

print("✅ Detected emotion:", prediction)