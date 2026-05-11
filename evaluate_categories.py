
import numpy as np
import os
from tensorflow.keras.models import load_model
from collections import defaultdict
import time

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================================
# SETTINGS
# ============================================================
MODEL_NAME  = 'best_boosted_model.keras'
LABELS_FILE = 'labels.txt'
CACHE_FILE  = 'train_cache.npz'
BATCH_SIZE  = 128
# ============================================================

start_time = time.time()

print("============================================================")
print("🚀 ULTRA-FAST EVALUATION PROCESS STARTED")
print("============================================================\n")

# ── 1. LOAD MODEL AND LABELS ────────────────────────────────
print(f"📥 Loading Model: {MODEL_NAME}...")
if not os.path.exists(MODEL_NAME):
    print(f"❌ Error: Model file '{MODEL_NAME}' nahi mili! Pehle training poori hone dein.")
    exit()
model = load_model(MODEL_NAME)

with open(LABELS_FILE, 'r') as f:
    actions = [line.strip() for line in f.readlines()]
print(f"✅ Labels loaded: {len(actions)} categories")

# ── 2. INSTANT CACHE LOADING ────────────────────────────────
print("\n⚡ Checking Clean Cache for Instant Loading...")
if os.path.exists(CACHE_FILE):
    cache = np.load(CACHE_FILE, allow_pickle=True)
    X_test = cache['X']
    y_raw = cache['y']
    # Integer indices ko actual string category names mein badlein
    y_true_folders = [actions[idx] for idx in y_raw]
    print(f"✅ Cache Found! Loaded {len(X_test)} videos instantly in {time.time()-start_time:.1f}s!")
    print(f"   Data Shape: {X_test.shape}")
else:
    print(f"❌ Error: Clean cache file '{CACHE_FILE}' nahi mili! Pehle train_perfect.py ko chalne dein.")
    exit()

# ── 3. BATCH PREDICTION ────────────────────────────────────
print(f"\n⚡ Running batch predictions (batch_size={BATCH_SIZE})...")
pred_start = time.time()
predictions = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
print(f"✅ Predictions done in {time.time()-pred_start:.1f}s")

# ── 4. VECTORIZED ACCURACY CALCULATION ────────────────────
predicted_classes = np.argmax(predictions, axis=1)
predicted_labels  = np.array([actions[i] for i in predicted_classes])
true_labels       = np.array(y_true_folders)

matches        = (predicted_labels == true_labels)
total_checked  = len(true_labels)
total_matched  = int(matches.sum())
accuracy_total = (total_matched / total_checked) * 100

# Per-category calculations
category_stats = defaultdict(lambda: {"matched": 0, "mismatched": 0, "total": 0})
for cat in np.unique(true_labels):
    mask = (true_labels == cat)
    tot  = int(mask.sum())
    ok   = int(matches[mask].sum())
    category_stats[cat] = {
        "total": tot,
        "matched": ok,
        "mismatched": tot - ok
    }

total_time = time.time() - start_time

# ── 5. PRINT BEAUTIFUL REPORT ──────────────────────────────
print("\n" + "=" * 100)
print("📊 COMPLETE 78 CATEGORIES EVALUATION REPORT (PERFECT ALIGNMENT)")
print("=" * 100)
print(f"  Total Videos Checked  : {total_checked}")
print(f"  Correctly Matched  ✅ : {total_matched}")
print(f"  Incorrectly Guessed ❌: {total_checked - total_matched}")
print(f"\n  🏆 OVERALL ACCURACY   : {accuracy_total:.2f}%")
print(f"  ⏱️  Total Time Taken   : {total_time:.1f} seconds")
print("=" * 100)

# Sort categories by accuracy descending
sorted_categories = sorted(
    category_stats.items(),
    key=lambda x: x[1]["matched"] / x[1]["total"] if x[1]["total"] > 0 else 0,
    reverse=True
)

print(f"\n📋 ALL 78 CATEGORIES RANKED BY ACCURACY:")
print("-" * 85)
print(f"{'Rank':<6} {'Status':<8} {'Category':<35} {'OK':<7} {'Miss':<7} {'Tot':<7} {'Accuracy'}")
print("-" * 85)

perfect, good, average, poor = [], [], [], []

for rank, (cat, stats) in enumerate(sorted_categories, 1):
    tot  = stats["total"]
    ok   = stats["matched"]
    miss = stats["mismatched"]
    acc  = (ok / tot * 100) if tot > 0 else 0

    if acc == 100:
        status, emoji = "Perfect", "🟢"
        perfect.append(cat)
    elif acc >= 70:
        status, emoji = "Good", "🔵"
        good.append(cat)
    elif acc >= 40:
        status, emoji = "Average", "🟡"
        average.append(cat)
    else:
        status, emoji = "Poor", "🔴"
        poor.append(cat)

    print(f"{rank:<6} {emoji} {status:<6} {cat:<35} {ok:<7} {miss:<7} {tot:<7} {acc:>6.1f}%")

print("-" * 85)
print(f"\n🟢 Perfect 100% : {len(perfect)} categories")
print(f"🔵 Good  70-99% : {len(good)} categories")
print(f"🟡 Avg   40-69% : {len(average)} categories")
print(f"🔴 Poor   <40%  : {len(poor)} categories")

# ── 6. SAVE TO FILE ────────────────────────────────────────
with open('category_report.txt', 'w', encoding='utf-8') as f:
    f.write(f"EVALUATION REPORT | Model: {MODEL_NAME}\n")
    f.write(f"Overall Accuracy : {accuracy_total:.2f}%\n")
    f.write(f"Total Process Time: {total_time:.1f}s\n")
    f.write("=" * 85 + "\n")
    for rank, (cat, stats) in enumerate(sorted_categories, 1):
        tot = stats["total"]
        ok  = stats["matched"]
        acc = (ok / tot * 100) if tot > 0 else 0
        f.write(f"{rank:>3}. {cat:<35} {ok}/{tot}  {acc:.1f}%\n")

print(f"\n💾 Full clean report saved to 'category_report.txt'")
print(f"🏁 Process completed in {total_time:.1f} seconds!")
