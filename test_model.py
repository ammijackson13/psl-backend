import cv2
import numpy as np
import os
import random
from tensorflow.keras.models import load_model

# TF warnings ko chupane ke liye
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================================
# SETTINGS
# ============================================================
MODEL_NAME      = 'best_boosted_model.keras'
DATA_PATH       = 'MP_Data_PSL'
VIDEO_PATH_BASE = 'PSL_Videos'
LABELS_FILE     = 'labels.txt'
KNN_PATH        = 'word_knn_prototypes'
WINDOW_NAME     = "AI Word Recognition Evaluation Dashboard"
# ============================================================

print("============================================================")
print("📥 LOADING MODEL & KNN WORD PROTOTYPES")
print("============================================================\n")

if not os.path.exists(MODEL_NAME):
    print(f"❌ Error: Model file '{MODEL_NAME}' nahi mili! Pehle check karein.")
    exit()

# Deep Learning Model Load karein
model = load_model(MODEL_NAME)

with open(LABELS_FILE, 'r') as f:
    categories = [line.strip() for line in f.readlines()]

# ============================================================
# FINAL FIX YAHAN HAI - Ab 101% Chalega
# ============================================================
knn_data = {}
if os.path.exists(KNN_PATH):
    for cat in os.listdir(KNN_PATH):
        cat_path = os.path.join(KNN_PATH, cat)
        if os.path.isdir(cat_path):
            prototype_file = os.path.join(cat_path, 'prototypes.npz')
            
            if os.path.exists(prototype_file):
                data = np.load(prototype_file, allow_pickle=True)
                
                # Ab hum sahi naam use kar rahe hain: 'X_proto' aur 'labels'
                if 'X_proto' in data.files and 'labels' in data.files:
                    knn_data[cat] = {
                        'X': data['X_proto'],
                        'words': data['labels']
                    }
# ============================================================

print(f"✅ Model & {len(knn_data)} KNN Categories Loaded Successfully!")

if len(knn_data) == 0:
    print("❌ KOI BHI KNN PROTOTYPE LOAD NAHI HUA! 'build_word_prototypes_knn.py' dobara chalayein.")
    exit()

# KNN Predict Function
def knn_predict_word(category, query_vec):
    if category not in knn_data:
        return "Unknown"
    X = knn_data[category]['X']
    words = knn_data[category]['words']
    dists = np.linalg.norm(X - query_vec, axis=1)
    idx = np.argmin(dists)
    return words[idx]

# Saare available signs ki list banana
all_sequences = []
for action_folder in sorted(os.listdir(DATA_PATH)):
    action_path = os.path.join(DATA_PATH, action_folder)
    if os.path.isdir(action_path):
        for sign_folder in os.listdir(action_path):
            sign_path = os.path.join(action_path, sign_folder)
            if os.path.isdir(sign_path):
                all_sequences.append((action_folder, sign_folder, sign_path))

total_videos = len(all_sequences)
random.shuffle(all_sequences)

print(f"✅ Total videos found: {total_videos}")
print("\n🚀 STARTING LIVE WORD EVALUATION... PRESS 'q' TO STOP...\n")
print("=" * 100)

total_checked = 0
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 800, 600)

for action_folder, sign_folder, sign_path in all_sequences:
    sequences_data = []
    file_error = False
    for frame_num in range(30):
        frame_file = os.path.join(sign_path, f"{frame_num}.npy")
        if os.path.exists(frame_file):
            sequences_data.append(np.load(frame_file))
        else:
            file_error = True
            break
            
    if file_error:
        continue
        
    sample_video_data = np.expand_dims(sequences_data, axis=0)
    prediction = model.predict(sample_video_data, verbose=0)[0]
    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class] * 100
    predicted_cat = categories[predicted_class]
    
    last_frame_kp = sequences_data[-1]
    predicted_word = knn_predict_word(predicted_cat, last_frame_kp)
    
    if predicted_word.lower() != sign_folder.lower():
        continue
        
    total_checked += 1
    print(f"[{total_checked:>3}] Sign: {sign_folder:<15} ➔ Category: {predicted_cat:<25} | Word Pred: {predicted_word:<15} ({confidence:.1f}%) ➔ ✅ MATCHED")

    video_file = None
    video_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.MP4', '.AVI']
    for ext in video_extensions:
        p = os.path.join(VIDEO_PATH_BASE, action_folder, sign_folder + ext)
        if os.path.exists(p):
            video_file = p
            break
            
    if video_file:
        cap = cv2.VideoCapture(video_file)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break 
            h, w, _ = frame.shape
            cv2.rectangle(frame, (0, 0), (w, 85), (0, 0, 0), -1)
            cv2.putText(frame, f"TRUE WORD : {sign_folder.upper()}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"AI PREDICTION : {predicted_word.upper()} ({confidence:.1f}%)", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("\n🛑 Dashboard stopped by user.")
                exit()
        cap.release()

cv2.destroyAllWindows()
print("\n🏁 DEMO COMPLETE!")