import numpy as np
import matplotlib.pyplot as plt
import os

DATA_PATH = 'MP_Data_PSL'
SIGN = 'ABLE'  # Jo sign dekhna ho

# Dhundo
for cat in os.listdir(DATA_PATH):
    cat_path = os.path.join(DATA_PATH, cat)
    if not os.path.isdir(cat_path): continue
    for word in os.listdir(cat_path):
        if word == SIGN:
            seq_path = os.path.join(cat_path, word, '0')
            print(f"✅ Found: {seq_path}")

            # Saare frames load karo
            frames = []
            for i in range(30):
                npy_file = os.path.join(seq_path, f'{i}.npy')
                if os.path.exists(npy_file):
                    frame = np.load(npy_file)
                    frames.append(frame)

            print(f"📊 Frames loaded: {len(frames)}")
            print(f"📐 Frame shape: {frames[0].shape}")

            # Pose keypoints plot karo (pehle 99 values = 33 joints x 3)
            fig, axes = plt.subplots(2, 5, figsize=(15, 6))
            fig.suptitle(f'Sign: {SIGN} — First 10 Frames', fontsize=14)

            for idx, ax in enumerate(axes.flat):
                if idx < len(frames):
                    frame = frames[idx]
                    # Pose x,y coordinates (0:99)
                    pose = frame[:99].reshape(33, 3)
                    ax.scatter(pose[:, 0], -pose[:, 1], c='blue', s=20)
                    # Right hand (99+63:99+63+63)
                    rh = frame[99+63:99+63+63].reshape(21, 3)
                    if np.any(rh != 0):
                        ax.scatter(rh[:, 0], -rh[:, 1], c='red', s=20)
                    ax.set_title(f'Frame {idx}')
                    ax.axis('off')

            plt.tight_layout()
            plt.savefig(f'{SIGN}_visualization.png')
            plt.show()
            print(f"💾 Image saved: {SIGN}_visualization.png")