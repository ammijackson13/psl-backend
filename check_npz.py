import numpy as np
import os

# Sirf yeh check karne ke liye ke .npz file ke andar data ka naam kya hai
npz_file_path = os.path.join('word_knn_prototypes', '1-adjectives', 'prototypes.npz')

print(f"🔍 File check ho rahi hai: {npz_file_path}")

if not os.path.exists(npz_file_path):
    print("❌ File nahi mili! 'build_word_prototypes_knn.py' dobara chalao.")
else:
    try:
        # File load karo
        data = np.load(npz_file_path)
        # Uske andar ke arrays ke naam print karo
        print("\n✅ File ke andar data ke naam yeh hain:")
        print(list(data.keys()))
    except Exception as e:
        print(f"❌ File load karne mein error aaya: {e}")