from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import os
import time
import json
import mediapipe as mp
from tensorflow.keras.models import load_model

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# ============================================================
MODEL_NAME = 'best_boosted_model.keras'
LABELS_FILE = 'labels.txt'
CONFIDENCE_THRESHOLD = 0.30
SEQUENCE_LENGTH = 30
BASE_VIDEO_PATH = "PSL_Videos"
# ============================================================

print("📥 Loading AI Model and Labels for Flutter API...")
model = load_model(MODEL_NAME, compile=False)

with open(LABELS_FILE, 'r') as f:
    actions = [line.strip() for line in f.readlines()]

print(f"✅ Model Loaded! Total Classes: {len(actions)}")

# ✅ Urdu dictionary load
with open('urdu_labels.json', 'r', encoding='utf-8') as f:
    urdu_dict = json.load(f)

print(f"✅ Urdu Dictionary: {len(urdu_dict)} words")
print("✅ API Server is Ready!")

mp_holistic = mp.solutions.holistic

# ============================================================
# ✅ LEARN PSL ROUTES (NEW)
# ============================================================

@app.route('/categories', methods=['GET'])
def get_categories():
    if not os.path.exists(BASE_VIDEO_PATH):
        return jsonify([])

    categories = [
        folder for folder in os.listdir(BASE_VIDEO_PATH)
        if os.path.isdir(os.path.join(BASE_VIDEO_PATH, folder))
    ]

    return jsonify(sorted(categories))


@app.route('/words/<category>', methods=['GET'])
def get_words(category):
    category_path = os.path.join(BASE_VIDEO_PATH, category)

    if not os.path.exists(category_path):
        return jsonify([])

    files = [
        f for f in os.listdir(category_path)
        if f.endswith(".mp4")
    ]

    return jsonify(sorted(files))


@app.route('/video/<category>/<filename>', methods=['GET'])
def get_video(category, filename):
    category_path = os.path.join(BASE_VIDEO_PATH, category)

    if not os.path.exists(category_path):
        return jsonify({"error": "Category not found"}), 404

    return send_from_directory(category_path, filename)


# ✅ NEW: Total Signs Count
@app.route('/total-signs', methods=['GET'])
def total_signs():
    total = 0
    for category in os.listdir(BASE_VIDEO_PATH):
        category_path = os.path.join(BASE_VIDEO_PATH, category)
        if os.path.isdir(category_path):
            total += len([
                f for f in os.listdir(category_path)
                if f.endswith(".mp4")
            ])
    return jsonify({"total": total})


# ============================================================
# ✅ AI PREDICT ROUTE
# ============================================================

def extract_keypoints(results):
    pose = np.zeros(100)
    lh = np.zeros(63)
    rh = np.zeros(63)

    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in results.pose_landmarks.landmark[:25]]).flatten()

        nose_x = pose[0]
        nose_y = pose[1]

        for i in range(0, 100, 4):
            pose[i]   -= nose_x
            pose[i+1] -= nose_y

    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark]).flatten()

    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark]).flatten()

    return np.concatenate([pose, lh, rh])


@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()

    if 'video' not in request.files:
        return jsonify({"error": "Video file missing"}), 400

    video_file = request.files['video']
    video_path = "temp_flutter_video.mp4"
    video_file.save(video_path)

    if not os.path.exists(video_path) or os.path.getsize(video_path) < 1000:
        try:
            os.remove(video_path)
        except:
            pass
        return jsonify({
            "status": "Error",
            "prediction": "Video too short",
            "urdu": "—",
            "confidence": 0.0
        }), 200

    window_frames = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as holistic:

        cap = cv2.VideoCapture(video_path)
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % 2 != 0:
                continue

            if len(window_frames) >= 90:
                break

            frame = cv2.resize(frame, (320, 240))
            frame = cv2.flip(frame, 1)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            keypoints = extract_keypoints(results)
            window_frames.append(keypoints)

        cap.release()

    if os.path.exists(video_path):
        os.remove(video_path)

    if len(window_frames) == 0:
        return jsonify({
            "status": "Error",
            "prediction": "Hand not detected",
            "urdu": "—",
            "confidence": 0.0
        }), 200

    if len(window_frames) > SEQUENCE_LENGTH:
        indices = np.linspace(
            0,
            len(window_frames) - 1,
            SEQUENCE_LENGTH,
            dtype=int
        )
        window_frames = [window_frames[i] for i in indices]
    else:
        while len(window_frames) < SEQUENCE_LENGTH:
            window_frames.append(np.zeros(226))

    data_input = np.array(window_frames, dtype=np.float32)
    data_input = np.expand_dims(data_input, axis=0)

    prediction = model.predict(data_input, verbose=0)[0]
    predicted_class = int(np.argmax(prediction))
    confidence = float(prediction[predicted_class])

    if confidence >= CONFIDENCE_THRESHOLD:
        result_label = actions[predicted_class]
        status = "Success"
    else:
        result_label = "Unknown Sign"
        status = "Filtered"

    return jsonify({
        "status": status,
        "prediction": result_label,
        "urdu": urdu_dict.get(result_label, '—'),
        "confidence": round(confidence * 100, 2)
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "OK",
        "model": MODEL_NAME,
        "total_classes": len(actions)
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)