import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import time

# ============================================================
# FAST DEMO SETTINGS
# ============================================================
CACHE_FILE  = 'train_cache.npz'
MODEL_NAME  = 'best_boosted_model.keras' # Yahi naam zaroori hai
BATCH_SIZE  = 64
EPOCHS      = 10 # <-- SIRF 10 BAAR (TAAKI JALDI HO)
# ============================================================

start_time = time.time()
print("="*50)
print("🚀 FAST DEMO TRAINING (10-15 Minute Mein)")
print("="*50)

# Load data from cache
print(f"\n📥 Loading Data From '{CACHE_FILE}'...")
if not os.path.exists(CACHE_FILE):
    print(f"❌ Error: '{CACHE_FILE}' nahi mili! Dataset build nahi hua hai.")
    exit()

cache = np.load(CACHE_FILE)
X = cache['X']
y = cache['y']
num_classes = len(np.unique(y))

print(f"✅ Data Loaded! Shape: {X.shape}, Classes: {num_classes}")

# Prepare data
print("\n⚡ Preparing Data...")
y_cat = to_categorical(y, num_classes=num_classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.1, random_state=42, stratify=y)
print("✅ Data Ready for Training!")

# Build Model
print("\n🔨 Building Model...")
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.3),
    LSTM(128, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Callback to save the best model
checkpoint = ModelCheckpoint(MODEL_NAME, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)

# Train Model
print("\n🚀 Training Started... Please Wait...")
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint]
)

total_time = time.time() - start_time
print("\n" + "="*50)
print("🏁 FAST DEMO TRAINING COMPLETE!")
print(f"✅ Model Saved: {MODEL_NAME}")
print(f"⏱️ Total Time: {total_time/60:.1f} minutes")
print("\n✅ Ab Step 2 karo: `run_final_test.py` chalao!")