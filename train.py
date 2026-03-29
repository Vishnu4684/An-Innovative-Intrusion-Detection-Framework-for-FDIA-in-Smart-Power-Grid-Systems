"""
train.py
=========
Training pipeline for Energy Theft FDIA Detection System.
Run once before starting the Flask app.

Usage:
    python train.py

Steps:
  1. Generate energy-theft dataset (reduction attacks only)
  2. Preprocess (5 features incl. power_error, sliding windows)
  3. MAMO hyperparameter optimization
  4. Train final CNN-LSTM model
  5. Compute dynamic ROC threshold → save to models/threshold.json
  6. Save metrics to models/metrics.json
  7. Initialise SQLite database (with new tables)
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_generator import generate_smart_grid_dataset
from utils.preprocessor   import load_and_preprocess
from utils.model_builder  import train_model, load_threshold
from utils.database       import init_db, insert_log

print("=" * 65)
print("  Energy Theft FDIA Detection — Training Pipeline")
print("=" * 65)

print("\n[Step 1] Generating energy-theft synthetic dataset...")
generate_smart_grid_dataset(n_samples=5000, attack_ratio=0.30)

print("\n[Step 2] Preprocessing (5 features + sliding windows)...")
X, y, scaler = load_and_preprocess("dataset/smart_grid_data.csv")

print("\n[Step 3 & 4] MAMO optimization + CNN-LSTM training...")
model, metrics = train_model(X, y)

print("\n[Step 5] Initialising database (with new theft tables)...")
init_db()
insert_log("Training pipeline completed — Energy Theft detector ready.", level="INFO")

thr = load_threshold()
print("\n" + "=" * 65)
print("  ✅ Training Complete!")
print(f"  Accuracy          : {metrics['accuracy']}")
print(f"  Precision         : {metrics['precision']}")
print(f"  Recall            : {metrics['recall']}")
print(f"  F1-Score          : {metrics['f1_score']}")
print(f"  Optimal Threshold : {thr:.4f}  (ROC/Youden)")
print("  Model  → models/cnn_lstm_fdia.h5")
print("  Scaler → models/scaler.pkl")
print("  Thresh → models/threshold.json")
print("  Now run: python app.py")
print("=" * 65)