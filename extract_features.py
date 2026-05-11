import cv2
import numpy as np
import os
import mediapipe as mp
import sys

# ---------------- CONFIG ----------------
VIDEO_PATH = 'PSL_Videos'
DATA_PATH = 'MP_Data_PSL'
SEQUENCE_LENGTH = 30
STEP_SIZE = 5  # Har 5 frames pe naya sequence — 1 video se multiple sequences

if len(sys.argv) < 2:
    sys.exit("❌ Terminal ID missing (1-5)")

term_id = int(sys.argv[1])

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ---------------- MEDIA PIPE ----------------
mp_holistic = mp.solutions.holistic

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=False,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# ---------------- KEYPOINTS (NORMALIZED) ----------------
def extract_keypoints(results):
    pose = np.zeros(100)
    lh = np.zeros(63)
    rh = np.zeros(63)

    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in results.pose_landmarks.landmark[:25]]).flatten()
        
        # --- NORMALIZATION START (Nose ke hisab se) ---
        # Nose landmark index 0 hai (x=0, y=1, z=2)
        nose_x = pose[0]
        nose_y = pose[1]
        
        # Har pose landmark ke x aur y mein se nose ki value minus karein
        # Pattern: x(0), y(1), z(2), vis(3) -> har 4th index pe naya landmark
        for i in range(0, 100, 4):
            pose[i]   = pose[i]   - nose_x  # x normalize
            pose[i+1] = pose[i+1] - nose_y  # y normalize
        # --- NORMALIZATION END ---

    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark]).flatten()

    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark]).flatten()

    return np.concatenate([pose, lh, rh])

# ---------------- PROCESS VIDEO WITH SLIDING WINDOW ----------------
def process_video_sliding(v_path, s_path, v_name):
    """
    Ek video se multiple sequences nikalo using sliding window.
    ABLE.mp4 (60 frames) → 6 sequences (0-29, 5-34, 10-39, ...)
    """
    cap = cv2.VideoCapture(v_path)
    all_keypoints = []
    frame_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        if frame_count % 2 != 0:
            continue

        frame = cv2.resize(frame, (320, 240))
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(img)
        all_keypoints.append(extract_keypoints(results))

    cap.release()

    if len(all_keypoints) < SEQUENCE_LENGTH:
        return 0  # Video bahut choti hai

    # Sliding window: har STEP_SIZE frames pe ek naya sequence
    sequences_saved = 0
    seq_idx = 0

    for start in range(0, len(all_keypoints) - SEQUENCE_LENGTH + 1, STEP_SIZE):
        seq = all_keypoints[start:start + SEQUENCE_LENGTH]

        target_dir = os.path.join(s_path, v_name, str(seq_idx))

        # Agar already exist karta hai to skip
        if os.path.exists(target_dir) and len(os.listdir(target_dir)) >= SEQUENCE_LENGTH:
            seq_idx += 1
            sequences_saved += 1
            continue

        os.makedirs(target_dir, exist_ok=True)

        for i, kp in enumerate(seq):
            np.save(os.path.join(target_dir, f"{i}.npy"), kp)

        seq_idx += 1
        sequences_saved += 1

    return sequences_saved

# ---------------- MAIN ----------------
if __name__ == "__main__":

    os.makedirs(DATA_PATH, exist_ok=True)

    all_cats = sorted([
        f for f in os.listdir(VIDEO_PATH)
        if os.path.isdir(os.path.join(VIDEO_PATH, f))
    ])

    n = len(all_cats)
    chunk = n // 5

    start = (term_id - 1) * chunk
    end = n if term_id == 5 else term_id * chunk

    my_cats = all_cats[start:end]

    print(f"\n🚀 T{term_id} SLIDING WINDOW MODE START ({len(my_cats)} categories)\n")

    total_sequences = 0

    for cat in my_cats:
        v_dir = os.path.join(VIDEO_PATH, cat)
        s_dir = os.path.join(DATA_PATH, cat)
        os.makedirs(s_dir, exist_ok=True)

        videos = [f for f in os.listdir(v_dir) if f.endswith(('.mp4', '.avi'))]

        for v in videos:
            name = os.path.splitext(v)[0]
            count = process_video_sliding(
                os.path.join(v_dir, v),
                s_dir,
                name
            )
            total_sequences += count
            print(f"[T{term_id}] {cat} -> {name}: {count} sequences")

    print(f"\n✅ T{term_id} FINISHED | Total Sequences: {total_sequences}")