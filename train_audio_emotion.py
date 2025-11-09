import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# -----------------------------
# 1️⃣ Extract MFCC features
# -----------------------------
def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# -----------------------------
# 2️⃣ Load audio dataset
# -----------------------------
data_path = "C:/Users/shanmathi/Downloads/New folder/audio_data"

features = []
labels = []

for emotion in os.listdir(data_path):
    emotion_folder = os.path.join(data_path, emotion)
    if not os.path.isdir(emotion_folder):
        continue
    for file in os.listdir(emotion_folder):
        file_path = os.path.join(emotion_folder, file)
        try:
            data = extract_features(file_path)
            features.append(data)
            labels.append(emotion)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

X = np.array(features)
y = np.array(labels)

# -----------------------------
# 3️⃣ Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4️⃣ Scale features
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 5️⃣ Train MLP model
# -----------------------------
model = MLPClassifier(hidden_layer_sizes=(200, 100),
                      max_iter=1500,
                      alpha=0.001,
                      random_state=42)

model.fit(X_train, y_train)

# -----------------------------
# 6️⃣ Evaluate model
# -----------------------------
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("✅ Classification Report:")
print(classification_report(y_test, y_pred))
print("✅ Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 7️⃣ Save model and scaler
# -----------------------------
os.makedirs("Models", exist_ok=True)
with open("Models/audio_emotion_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("Models/audio_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and scaler saved in 'Models' folder!")