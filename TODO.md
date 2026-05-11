# PSL Action Model Training - Anti-Overfit (No Ratta!)

## Progress
- [x] Create TODO.md
- [x] Step 1: Install deps (TensorFlow running ✓)
- [x] Step 2: Data loader & verify (78 classes LOADED ✓)
- [RUNNING] Step 3: Train BiLSTM (monitor terminal)
- [PENDING] Step 4: Save model.h5 + curves.png  
- [x] Step 5: inference.py created ✓

## Commands Ready:
```
# Test model after training:
python inference.py PSL_Videos/category/video.mp4

# If no data:
python all_psl_videos.py
python extract_features.py 1   # Run 1-5 in separate terminals
```

## Anti-Overfit Features:
- BiLSTM(128→64) + Dropout(0.5) + L2(0.01)
- EarlyStopping(patience=15, val_acc) + ReduceLR
- Class weights + Data aug (10x per video)
- Normalization + Stratified split

Model: `psl_action_model.h5` saved automatically. Training live!
