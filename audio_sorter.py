import os
import shutil

ravdess_path = r"C:/Users/shanmathi/Downloads/Audio_Speech_Actors_01-24"
output_folder = "audio_data"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

for actor in os.listdir(ravdess_path):
    actor_folder = os.path.join(ravdess_path, actor)

    for file in os.listdir(actor_folder):
        if file.endswith(".wav"):
            parts = file.split('-')
            emotion_id = parts[2]
            emotion = emotion_map.get(emotion_id)

            if emotion:
                emotion_folder = os.path.join(output_folder, emotion)
                os.makedirs(emotion_folder, exist_ok=True)

                source = os.path.join(actor_folder, file)
                destination = os.path.join(emotion_folder, file)

                shutil.copy(source, destination)
                print(f"Copied {file} → {emotion}")

print("✅ Sorting Complete!")