import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, sr=None)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
    return mfcc

X = []
y = []

# Folder structure should be:
# audio_data/
#     happy/
#     sad/
#     angry/

DATA_DIR = "audio_data"

for emotion_label in os.listdir(DATA_DIR):
    emotion_folder = os.path.join(DATA_DIR, emotion_label)
    
    for audio_file in os.listdir(emotion_folder):
        file_path = os.path.join(emotion_folder, audio_file)
        features = extract_features(file_path)
        
        X.append(features)
        y.append(emotion_label)

X = np.array(X)
y = np.array(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Save model
joblib.dump(model, "audio_model.pkl")
print("✅ Audio Emotion Model Trained & Saved!")