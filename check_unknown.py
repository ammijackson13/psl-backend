import numpy as np
from tensorflow.keras.models import load_model

print("📥 Loading Model for Verification...")
model = load_model('best_model.keras')

with open('labels.txt', 'r') as f:
    actions = [line.strip() for line in f.readlines()]

print("\n============================================================")
print("🧐 TESTING UNKNOWN / UNTRAINED GESTURES")
print("============================================================")

# Test 1: Agar camera ke saamne bilkul khali/blank scene ho (Sare features 0 hoon)
print("\n🚫 TEST 1: Simulating No Movement / Empty Scene (All Zeros)")
fake_data_zeros = np.zeros((1, 30, 226)) # 30 frames of pure 0s
pred_zeros = model.predict(fake_data_zeros, verbose=0)[0]
class_zeros = np.argmax(pred_zeros)
print(f"   ➔ Model ne guess kiya:  {actions[class_zeros]}")
print(f"   ➔ Confidence Score:    {pred_zeros[class_zeros]*100:.2f}%")

print("-" * 60)

# Test 2: Agar koi banda camera ke saamne aakar ulte seedhe haath hilaaye (Chaotic Noise)
print("\n🎲 TEST 2: Simulating Random Wrong Gesture (Chaotic Noise)")
fake_data_random = np.random.rand(1, 30, 226) # 30 frames of completely random numbers
pred_random = model.predict(fake_data_random, verbose=0)[0]
class_random = np.argmax(pred_random)
print(f"   ➔ Model ne guess kiya:  {actions[class_random]}")
print(f"   ➔ Confidence Score:    {pred_random[class_random]*100:.2f}%")

print("============================================================")