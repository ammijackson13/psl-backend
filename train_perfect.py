import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils import class_weight

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

MODEL_NAME = 'best_boosted_model.keras'
LABELS_FILE = 'labels.txt'

print("🔥 Fresh Training Process Started via train_perfect.py...")

# ─── Purani model file hatao ───────────────────────────────────────────────────
if os.path.exists(MODEL_NAME):
    try:
        os.remove(MODEL_NAME)
        print("🗑️  Purani model file mita di gayi!")
    except Exception:
        pass

# ─── Labels load karo ──────────────────────────────────────────────────────────
with open(LABELS_FILE, 'r') as f:
    actions = np.array([line.strip() for line in f.readlines()])
num_classes = len(actions)
print(f"✅ Labels Loaded: {num_classes} classes")

# ─── Saved dataset load karo ──────────────────────────────────────────────────
print("📂 Saved dataset load ho raha hai (X.npy / y.npy)...")

if not os.path.exists("X.npy") or not os.path.exists("y.npy"):
    print("❌ X.npy ya y.npy nahi mili! Pehle build_dataset_fixed.py chalao.")
    exit(1)

X     = np.load("X.npy")
y_raw = np.load("y.npy")

print(f"📐 Raw X shape: {X.shape}")
print(f"📐 Raw y shape: {y_raw.shape}")

# ─── Sanity check ──────────────────────────────────────────────────────────────
if X.ndim != 3:
    print("❌ X 3D nahi hai! build_dataset_fixed.py dobara chalao.")
    exit(1)

if X.shape[0] == 0:
    print("❌ Dataset empty hai! build_dataset_fixed.py dobara chalao.")
    exit(1)

print(f"✅ Dataset Ready: {X.shape[0]} samples | {X.shape[1]} timesteps | {X.shape[2]} features")
print(f"✅ Unique classes: {len(np.unique(y_raw))}")

# ─── One-hot encoding + Train/Test split ──────────────────────────────────────
y = to_categorical(y_raw, num_classes=num_classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y_raw
)
print(f"📊 Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ─── Class weights ─────────────────────────────────────────────────────────────
y_integers = np.argmax(y_train, axis=1)
w  = class_weight.compute_class_weight('balanced', classes=np.unique(y_integers), y=y_integers)
cw = dict(enumerate(w))

# ─── Model ────────────────────────────────────────────────────────────────────
timesteps    = X.shape[1]
feature_size = X.shape[2]

model = Sequential([
    Input(shape=(timesteps, feature_size)),

    LSTM(128, return_sequences=True, activation='tanh'),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(256, return_sequences=True, activation='tanh'),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(128, return_sequences=False, activation='tanh'),
    BatchNormalization(),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.2),

    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

model.summary()

# ─── Callbacks ────────────────────────────────────────────────────────────────
cp  = ModelCheckpoint(MODEL_NAME, monitor='val_categorical_accuracy',
                      save_best_only=True, mode='max', verbose=1)
es  = EarlyStopping(monitor='val_loss', patience=20,
                    restore_best_weights=True, verbose=1)
rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                        patience=5, min_lr=0.000001, verbose=1)

# ─── Training ─────────────────────────────────────────────────────────────────
print("\n🚀 Training Shuru — Word Level Labels...")
model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[cp, es, rlr],
    class_weight=cw,
    verbose=1
)

print("✅ Model Successfully Train Ho Gaya!")
print(f"💾 Best model save hua: {MODEL_NAME}")