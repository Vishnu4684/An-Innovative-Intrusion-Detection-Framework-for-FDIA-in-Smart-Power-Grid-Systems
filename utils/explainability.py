"""
utils/explainability.py
========================
SHAP-based Explainable AI for the Energy Theft FDIA Detection System.

Replaces the previous rule-based nominal-deviation approach entirely.

Method
------
Uses shap.DeepExplainer, which is the correct explainer for Keras / TensorFlow
deep learning models (CNN-LSTM). It approximates SHAP values via a background
dataset and a DeepLIFT-style backpropagation pass.

Input shape
-----------
The model accepts 3-D tensors: (batch, WINDOW_SIZE, N_FEATURES).
Because a single live reading is only 1 time-step wide, the inference layer
tiles it across WINDOW_SIZE before calling the model — the same tiling is
applied here so SHAP sees consistent input shapes.

SHAP value aggregation
----------------------
shap.DeepExplainer returns an array of shape
    (n_samples, WINDOW_SIZE, N_FEATURES)
for each model output. We take the mean absolute value across the time
dimension (axis=1), yielding a per-feature importance vector of shape
(N_FEATURES,), then normalise to percentages.

Singleton pattern
-----------------
The ShapExplainer class is instantiated once at app startup by calling
init_shap_explainer(model, background_data) and stored in the module-level
variable _EXPLAINER. Subsequent calls to compute_shap_contributions() use
the cached explainer — no model or background data is reloaded per request.

Background dataset
------------------
A representative sample of scaled training windows is saved during training
to  models/shap_background.npy  (shape: (N_BG, WINDOW_SIZE, N_FEATURES)).
load_shap_background() reads it at startup. If the file is absent, a
zero-valued fallback is used (less accurate but always safe).
"""

import os
import threading
import traceback
from datetime import datetime

import numpy as np

# Feature names in the order the model was trained
FEATURE_NAMES = ["voltage", "current", "power", "frequency", "power_error"]
N_FEATURES    = len(FEATURE_NAMES)   # 5
WINDOW_SIZE   = 20                   # must match preprocessor.py

BACKGROUND_PATH = "models/shap_background.npy"
N_BACKGROUND    = 100


# ──────────────────────────────────────────────────────────────
#  Singleton explainer
# ──────────────────────────────────────────────────────────────
class ShapExplainer:
    """
    Thread-safe wrapper around shap.DeepExplainer.
    Holds the explainer, the background tensor, and a threading lock so
    concurrent Flask requests never race on a partially-initialised object.
    """

    def __init__(self, model, background: np.ndarray):
        import shap  # deferred: imported only when explainer is built

        self._background = background.astype(np.float32)
        self._model      = model
        # DeepExplainer is constructed once here — this is the expensive call.
        self._explainer  = shap.DeepExplainer(model, self._background)
        self._lock       = threading.Lock()

        print(
            f"[SHAP] DeepExplainer initialised | "
            f"background shape: {self._background.shape}"
        )

    def explain(self, window: np.ndarray) -> dict:
        """
        Compute SHAP contributions for a single 3-D window.

        Parameters
        ----------
        window : np.ndarray, shape (1, WINDOW_SIZE, N_FEATURES)

        Returns
        -------
        dict  feature_name -> float percentage (values sum to ~100)
        """
        x = window.astype(np.float32)   # (1, WINDOW_SIZE, N_FEATURES)

        with self._lock:
            # Returns list of one ndarray for binary classification:
            # shap_values[0].shape == (1, WINDOW_SIZE, N_FEATURES)
            shap_values = self._explainer.shap_values(x)

        if isinstance(shap_values, list):
            sv = shap_values[0]      # positive class; shape (1, W, F)
        else:
            sv = shap_values

        sv = np.array(sv, dtype=np.float64)

        # Mean |SHAP| across the time dimension → (1, N_FEATURES)
        per_feature = np.mean(np.abs(sv), axis=1)
        importance  = per_feature[0]     # (N_FEATURES,)

        total = float(importance.sum()) or 1.0
        pct   = (importance / total) * 100.0

        return {
            name: round(float(pct[i]), 2)
            for i, name in enumerate(FEATURE_NAMES)
        }


_EXPLAINER = None    # type: ShapExplainer | None


# ──────────────────────────────────────────────────────────────
#  Background dataset loader
# ──────────────────────────────────────────────────────────────
def load_shap_background(scaler=None) -> np.ndarray:
    """
    Load the pre-saved background dataset (models/shap_background.npy).
    Falls back to a synthetic nominal-point background if the file is absent.

    Returns
    -------
    np.ndarray, shape (N_BACKGROUND, WINDOW_SIZE, N_FEATURES), dtype float32.
    """
    if os.path.exists(BACKGROUND_PATH):
        bg = np.load(BACKGROUND_PATH).astype(np.float32)

        if bg.shape[0] > N_BACKGROUND:
            idx = np.random.choice(bg.shape[0], N_BACKGROUND, replace=False)
            bg  = bg[idx]
        elif bg.shape[0] < N_BACKGROUND:
            reps = int(np.ceil(N_BACKGROUND / bg.shape[0]))
            bg   = np.tile(bg, (reps, 1, 1))[:N_BACKGROUND]

        print(f"[SHAP] Background loaded: {BACKGROUND_PATH} -> shape {bg.shape}")
        return bg

    # Fallback
    print(
        f"[SHAP] WARNING: {BACKGROUND_PATH} not found. "
        "Using synthetic fallback background. Re-run train.py to fix this."
    )
    NOMINAL_RAW = np.array([[230.0, 15.0, 3500.0, 50.0, 60.0]])

    if scaler is not None:
        scaled_nominal = scaler.transform(NOMINAL_RAW)
    else:
        scaled_nominal = np.zeros((1, N_FEATURES), dtype=np.float32)

    rng   = np.random.default_rng(seed=42)
    noise = rng.normal(0, 0.02, size=(N_BACKGROUND, N_FEATURES)).astype(np.float32)
    rows  = np.clip(scaled_nominal.astype(np.float32) + noise, 0.0, 1.0)

    bg = np.stack(
        [np.tile(row, (WINDOW_SIZE, 1)) for row in rows],
        axis=0
    )
    return bg.astype(np.float32)


# ──────────────────────────────────────────────────────────────
#  One-time initialisation (called from app.py on startup)
# ──────────────────────────────────────────────────────────────
def init_shap_explainer(model, background: np.ndarray) -> None:
    """
    Build and cache the DeepExplainer singleton.
    Must be called after the Keras model is loaded.
    Safe to call from the main thread before Flask starts serving requests.
    """
    global _EXPLAINER
    try:
        _EXPLAINER = ShapExplainer(model, background)
        print("[SHAP] Explainer ready")
    except Exception:
        print("[SHAP] Failed to initialise DeepExplainer:")
        traceback.print_exc()
        _EXPLAINER = None


# ──────────────────────────────────────────────────────────────
#  Per-request SHAP inference (called in /api/detect)
# ──────────────────────────────────────────────────────────────
def compute_shap_contributions(window: np.ndarray) -> dict:
    """
    Compute SHAP-based feature contributions for one windowed reading.

    Parameters
    ----------
    window : np.ndarray, shape (1, WINDOW_SIZE, N_FEATURES)
             The tiled, scaled window built by _run_inference() in app.py.

    Returns
    -------
    JSON-serialisable dict:
    {
        "voltage":          12.4,
        "current":           5.2,
        "power":            40.1,
        "frequency":         3.7,
        "power_error":      38.6,
        "dominant_feature": "power",
        "method":           "shap_deep_explainer"  # or "fallback_deviation"
    }

    Falls back gracefully to deviation-based estimates if SHAP is
    unavailable or raises at runtime — the endpoint never errors.
    """
    if _EXPLAINER is not None:
        try:
            contribs  = _EXPLAINER.explain(window)
            dominant  = max(
                {k: v for k, v in contribs.items()},
                key=contribs.get
            )
            contribs["dominant_feature"] = dominant
            contribs["method"]           = "shap_deep_explainer"
            return contribs
        except Exception:
            print("[SHAP] explain() error — falling back:")
            traceback.print_exc()

    return _fallback_deviation(window)


def _fallback_deviation(window: np.ndarray) -> dict:
    """
    Deviation-from-centre fallback when SHAP is unavailable.
    Uses the last time-step of the already-scaled window.
    """
    last_step = window[0, -1, :].astype(float)   # (N_FEATURES,)
    devs      = np.abs(last_step - 0.5)
    total     = devs.sum() or 1.0
    pct       = (devs / total) * 100.0

    result = {
        name: round(float(pct[i]), 2)
        for i, name in enumerate(FEATURE_NAMES)
    }
    result["dominant_feature"] = FEATURE_NAMES[int(np.argmax(devs))]
    result["method"]           = "fallback_deviation"
    return result


# ──────────────────────────────────────────────────────────────
#  Alert builder (used by /api/detect)
# ──────────────────────────────────────────────────────────────
def generate_alert(
    confidence: float,
    reading: dict,
    meter_id: str = "METER-07",
    shap_contributions: dict = None,
) -> dict:
    """
    Build a structured alert dict for a confirmed energy theft event.

    Parameters
    ----------
    confidence         : Model output probability (0–1).
    reading            : Raw sensor dict: voltage, current, power,
                         frequency, power_error.
    meter_id           : Smart meter identifier.
    shap_contributions : Optional output of compute_shap_contributions().
                         Included verbatim in the alert when provided.
    """
    severity = (
        "CRITICAL" if confidence > 0.85 else
        "HIGH"     if confidence > 0.65 else
        "MEDIUM"
    )

    v       = reading.get("voltage",  230.0)
    c       = reading.get("current",   15.0)
    p       = reading.get("power",   3500.0)
    gap_w   = max(round(v * c - p, 1), 0.0)
    gap_pct = round((gap_w / max(v * c, 1.0)) * 100.0, 1)

    dominant_label = "unknown"
    if shap_contributions and "dominant_feature" in shap_contributions:
        dominant_label = (
            shap_contributions["dominant_feature"].replace("_", " ").upper()
        )

    mitigation_actions = [
        f"BLOCK meter {meter_id} — suspend supply immediately",
        f"REPORTED power: {p:.0f} W  |  ACTUAL estimated: {v * c:.0f} W",
        f"UNDER-REPORTED by {gap_w:.0f} W ({gap_pct:.1f}%)",
        f"NOTIFY utility billing system (Severity: {severity})",
        "OPEN fraud investigation case",
        "LOCK meter firmware update channel",
        "SEND SMS + email alert to account holder",
    ]

    alert = {
        "alert_triggered":    True,
        "alert_message":      "ENERGY THEFT DETECTED",
        "severity":           severity,
        "confidence_score":   round(confidence * 100, 2),
        "affected_meter":     meter_id,
        "theft_gap_watts":    gap_w,
        "theft_gap_pct":      gap_pct,
        "dominant_feature":   dominant_label,
        "mitigation_actions": mitigation_actions,
        "operator_notification": (
            f"[ENERGY THEFT ALERT] Meter {meter_id} under-reporting "
            f"consumption. Theft: {gap_w:.0f} W ({gap_pct:.1f}%). "
            f"Confidence: {confidence * 100:.1f}%. "
            f"Dominant SHAP feature: {dominant_label}. "
            f"Meter blocked automatically."
        ),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if shap_contributions:
        alert["shap_contributions"] = {
            k: v for k, v in shap_contributions.items()
            if k not in ("dominant_feature", "method")
        }
        alert["shap_method"] = shap_contributions.get("method", "unknown")

    return alert