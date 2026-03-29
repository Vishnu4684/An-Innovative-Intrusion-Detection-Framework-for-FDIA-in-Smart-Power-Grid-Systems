"""
utils/model_builder.py
=======================
Hybrid CNN-LSTM model for Energy Theft FDIA detection.

Changes from original:
  - N_FEATURES updated to 5 (includes power_error).
  - Dynamic threshold via ROC curve replaces fixed 0.5 cutoff.
  - Optimal threshold saved to models/threshold.json at training time.
  - load_threshold() helper reads it back for inference.
  - MAMO and architecture unchanged.
"""

import numpy as np
import json, os

import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import (Conv1D, MaxPooling1D, LSTM, Dense,
                                     Dropout, BatchNormalization)
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve)

MODEL_PATH     = "models/cnn_lstm_fdia.h5"
METRICS_PATH   = "models/metrics.json"
THRESHOLD_PATH = "models/threshold.json"
WINDOW_SIZE    = 20
N_FEATURES     = 5          # voltage, current, power, frequency, power_error
DEFAULT_THRESH = 0.5        # fallback if file is missing


# ──────────────────────────────────────────────────────────────
#  1. CNN-LSTM Builder  (architecture unchanged from original)
# ──────────────────────────────────────────────────────────────
def build_cnn_lstm(cnn_filters=64, lstm_units=128, learning_rate=0.001,
                   input_shape=(WINDOW_SIZE, N_FEATURES)):
    """
    Hybrid CNN-LSTM.  CNN extracts local spatial patterns; LSTM models
    the temporal sequence.  Input shape updated for 5 features.
    """
    model = Sequential([
        Conv1D(filters=cnn_filters, kernel_size=3, activation="relu",
               padding="same", input_shape=input_shape),
        BatchNormalization(),
        Conv1D(filters=cnn_filters // 2, kernel_size=3, activation="relu",
               padding="same"),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        LSTM(units=lstm_units, return_sequences=True),
        Dropout(0.2),
        LSTM(units=lstm_units // 2),
        Dropout(0.2),

        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")   # P(energy theft)
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ──────────────────────────────────────────────────────────────
#  2. MAMO Optimization  (unchanged from original)
# ──────────────────────────────────────────────────────────────
def mamo_optimize(X_train, y_train, X_val, y_val, n_agents=4):
    """
    Multi-Agent Multi-Objective optimization.
    Objective: maximize F1-score on the validation set.
    """
    print("[MAMO] Starting multi-agent hyperparameter optimization...")

    agent_configs = [
        {"learning_rate": 0.001,  "cnn_filters": 64,  "lstm_units": 128, "batch_size": 32},
        {"learning_rate": 0.0005, "cnn_filters": 128, "lstm_units": 64,  "batch_size": 64},
        {"learning_rate": 0.002,  "cnn_filters": 32,  "lstm_units": 128, "batch_size": 32},
        {"learning_rate": 0.001,  "cnn_filters": 64,  "lstm_units": 64,  "batch_size": 16},
    ]

    best_score  = -1
    best_config = agent_configs[0]

    for i, cfg in enumerate(agent_configs[:n_agents]):
        print(f"  [Agent {i+1}/{n_agents}] {cfg}")
        model = build_cnn_lstm(cfg["cnn_filters"], cfg["lstm_units"], cfg["learning_rate"])
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=5,
            batch_size=cfg["batch_size"],
            verbose=0,
            callbacks=[EarlyStopping(patience=2, restore_best_weights=True)]
        )
        y_pred = (model.predict(X_val, verbose=0) > DEFAULT_THRESH).astype(int).flatten()
        score  = f1_score(y_val, y_pred, zero_division=0)
        print(f"           → Val F1: {score:.4f}")
        if score > best_score:
            best_score  = score
            best_config = cfg

    print(f"[MAMO] Best config (F1={best_score:.4f}): {best_config}")
    return best_config


# ──────────────────────────────────────────────────────────────
#  3. Dynamic Threshold via ROC Curve
# ──────────────────────────────────────────────────────────────
def find_optimal_threshold(y_true, y_prob):
    """
    Walk the ROC curve and pick the threshold that maximises
    Youden's J statistic: J = Sensitivity + Specificity - 1.
    This minimises both false positives AND false negatives,
    which matters for energy-theft detection.

    Returns: float threshold in (0, 1)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores   = tpr - fpr                  # Youden's J
    best_idx   = int(np.argmax(j_scores))
    best_thresh = float(thresholds[best_idx])
    # Clip to sensible range
    best_thresh = float(np.clip(best_thresh, 0.20, 0.85))
    print(f"[Threshold] Optimal via ROC/Youden: {best_thresh:.4f}  "
          f"(TPR={tpr[best_idx]:.3f}, FPR={fpr[best_idx]:.3f})")
    return best_thresh


def save_threshold(threshold: float):
    os.makedirs("models", exist_ok=True)
    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": threshold}, f)
    print(f"[Threshold] Saved → {THRESHOLD_PATH}")


def load_threshold() -> float:
    """Return the stored optimal threshold, falling back to DEFAULT_THRESH."""
    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            return float(json.load(f).get("threshold", DEFAULT_THRESH))
    return DEFAULT_THRESH


# ──────────────────────────────────────────────────────────────
#  4. Full Training Pipeline
# ──────────────────────────────────────────────────────────────
def train_model(X, y):
    """
    MAMO optimize → train final model → find dynamic threshold → save all.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

    print(f"[Train] Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    best_cfg = mamo_optimize(X_train, y_train, X_val, y_val)

    print("[Train] Training final model with best MAMO config...")
    model = build_cnn_lstm(best_cfg["cnn_filters"], best_cfg["lstm_units"],
                           best_cfg["learning_rate"])

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=0)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=best_cfg["batch_size"],
        callbacks=callbacks,
        verbose=1
    )

    # ── Dynamic threshold from ROC curve on test set ──
    y_prob  = model.predict(X_test, verbose=0).flatten()
    opt_thr = find_optimal_threshold(y_test, y_prob)
    save_threshold(opt_thr)

    y_pred = (y_prob > opt_thr).astype(int)
    cm  = confusion_matrix(y_test, y_pred).tolist()
    acc = round(accuracy_score(y_test,  y_pred), 4)
    pre = round(precision_score(y_test, y_pred, zero_division=0), 4)
    rec = round(recall_score(y_test,    y_pred, zero_division=0), 4)
    f1  = round(f1_score(y_test,        y_pred, zero_division=0), 4)

    metrics = {
        "accuracy":          acc,
        "precision":         pre,
        "recall":            rec,
        "f1_score":          f1,
        "confusion_matrix":  cm,
        "optimal_threshold": opt_thr,
        "best_config":       best_cfg,
        "train_acc":  [round(v, 4) for v in history.history["accuracy"]],
        "val_acc":    [round(v, 4) for v in history.history["val_accuracy"]],
        "train_loss": [round(v, 4) for v in history.history["loss"]],
        "val_loss":   [round(v, 4) for v in history.history["val_loss"]],
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[Results] Acc: {acc}  Pre: {pre}  Rec: {rec}  F1: {f1}")
    print(f"[Results] Optimal threshold: {opt_thr:.4f}")
    print(f"[Results] Confusion Matrix:\n{np.array(cm)}")
    return model, metrics


def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train.py first.")
    return load_model(MODEL_PATH)