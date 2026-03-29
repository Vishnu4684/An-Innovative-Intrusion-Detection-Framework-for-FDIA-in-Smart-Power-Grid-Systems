"""
utils/preprocessor.py
======================
Data preprocessing: normalization + sliding window sequence creation
for CNN-LSTM time-series input.

Change from original:
  FEATURE_COLS now includes 'power_error' (5 features instead of 4).
  N_FEATURES updated accordingly.
  SCALER_PATH unchanged.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle, os

# ── 5 features: original 4 + derived power_error ──
FEATURE_COLS = ["voltage", "current", "power", "frequency", "power_error"]
N_FEATURES   = len(FEATURE_COLS)   # 5
WINDOW_SIZE  = 20
SCALER_PATH  = "models/scaler.pkl"


def load_and_preprocess(csv_path="dataset/smart_grid_data.csv"):
    """
    Load CSV, compute power_error if missing, normalize, and create
    sliding window sequences.

    Returns: X (sequences), y (labels), scaler
    """
    df = pd.read_csv(csv_path)

    # Compute power_error if the column is absent (backward-compat)
    if "power_error" not in df.columns:
        df["power_error"] = (df["power"] - df["voltage"] * df["current"]).abs()

    features = df[FEATURE_COLS].values
    labels   = df["label"].values

    # MinMax normalization — fit on training data
    scaler          = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Persist scaler for inference
    os.makedirs("models", exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    # Sliding window (WINDOW_SIZE time steps → one label)
    X, y = [], []
    for i in range(len(features_scaled) - WINDOW_SIZE):
        X.append(features_scaled[i : i + WINDOW_SIZE])
        y.append(labels[i + WINDOW_SIZE])

    X = np.array(X)   # (samples, WINDOW_SIZE, N_FEATURES)
    y = np.array(y)

    print(f"[Preprocessor] X shape: {X.shape}  |  y shape: {y.shape}")
    print(f"[Preprocessor] Theft samples: {y.sum()}  |  Normal: {(y==0).sum()}")
    return X, y, scaler


def preprocess_live_sample(raw_dict, scaler):
    """
    Scale a single live reading dict for model inference.
    Computes power_error automatically from voltage, current, power.

    raw_dict: {voltage, current, power, frequency}
              power_error is derived here if not supplied.
    Returns: numpy array shape (1, 1, N_FEATURES)
    """
    v = raw_dict["voltage"]
    c = raw_dict["current"]
    p = raw_dict["power"]
    f = raw_dict["frequency"]
    pe = raw_dict.get("power_error", abs(p - v * c))

    vals   = np.array([[v, c, p, f, pe]])
    scaled = scaler.transform(vals)
    return scaled.reshape(1, 1, N_FEATURES)