import os
import numpy as np

DATA_PATH = 'MP_Data_PSL'
SEQUENCE_LENGTH = 30

actions = []
all_tasks = []

print("🔍 BUILDING WORD-LEVEL DATASET (Sliding Window)...")

for action_folder in sorted(os.listdir(DATA_PATH)):
    action_path = os.path.join(DATA_PATH, action_folder)
    if not os.path.isdir(action_path): continue

    for word_folder in sorted(os.listdir(action_path)):
        word_path = os.path.join(action_path, word_folder)
        if not os.path.isdir(word_path): continue

        if word_folder not in actions:
            actions.append(word_folder)

        label_index = actions.index(word_folder)

        for seq_folder in sorted(os.listdir(word_path)):
            seq_path = os.path.join(word_path, seq_folder)
            if not os.path.isdir(seq_path): continue

            npy_files = [f for f in os.listdir(seq_path) if f.endswith('.npy')]
            if len(npy_files) >= SEQUENCE_LENGTH:
                all_tasks.append((seq_path, label_index))

print(f"📦 Total sequences milein: {len(all_tasks)}")
print(f"⏳ Loading shuru...")

sequences = []
labels = []
total = len(all_tasks)

for idx, (seq_path, label_index) in enumerate(all_tasks):
    window = []
    for i in range(SEQUENCE_LENGTH):
        frame = np.load(os.path.join(seq_path, f'{i}.npy'))
        window.append(frame)
    sequences.append(np.array(window, dtype=np.float32))  # ✅ float32
    labels.append(label_index)

    if idx % 100 == 0 or idx == total - 1:
        percent = (idx + 1) / total * 100
        done = int(percent / 2)
        bar = '█' * done + '░' * (50 - done)
        print(f"\r[{bar}] {percent:.1f}% | {idx+1}/{total}", end='', flush=True)

print(f"\n✅ Total Words: {len(actions)}")
print(f"✅ Total Samples: {len(sequences)}")

X = np.array(sequences, dtype=np.float32)  # ✅ float32
y = np.array(labels)

print(f"📐 X shape: {X.shape}")
print(f"📐 y shape: {y.shape}")

np.save('X.npy', X)
np.save('y.npy', y)

with open('labels.txt', 'w') as f:
    for action in actions:
        f.write(f"{action}\n")

print("💾 Saved X.npy, y.npy, labels.txt")
print("▶ Ab train_perfect.py chalao!")