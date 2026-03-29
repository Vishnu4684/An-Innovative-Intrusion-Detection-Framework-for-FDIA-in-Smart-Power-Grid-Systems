import os, sys, json, pickle, random, threading, time, csv, io
import numpy as np
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))

from utils.database import (
    init_db, insert_reading, insert_log, insert_alert,
    insert_attack_history,
    is_meter_blocked, block_meter, unblock_meter,
    get_blocked_meters, get_recent_readings,
    get_recent_logs, get_recent_alerts, get_attack_history,
    get_sms_logs, get_stats, send_sms_alert,
    get_device_status_table,
    get_attack_logs_for_export, get_sensor_data_for_export
)
from utils.explainability  import (
    compute_shap_contributions,
    init_shap_explainer,
    load_shap_background,
    generate_alert,
)
from utils.preprocessor    import WINDOW_SIZE, N_FEATURES
from utils.email_service   import send_email_alert

app    = Flask(__name__)
MODEL  = None
SCALER = None
THRESHOLD = 0.5    # overwritten by load_resources()

_stop_event = threading.Event()

# ──────────────────────────────────────────────────────────────
#  Resource loader
# ──────────────────────────────────────────────────────────────
def load_resources():
    global MODEL, SCALER, THRESHOLD
    from utils.model_builder import load_trained_model, load_threshold

    try:
        MODEL = load_trained_model()
        print("[App] CNN-LSTM model loaded ✅")
    except FileNotFoundError:
        print("[App] ⚠️  Model not found — run: python train.py")

    scaler_path = "models/scaler.pkl"
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            SCALER = pickle.load(f)
        print("[App] Scaler loaded ✅")
    else:
        print("[App] ⚠️  Scaler not found.")

    THRESHOLD = load_threshold()
    print(f"[App] Inference threshold: {THRESHOLD:.4f} (ROC-optimised)")

    # ── SHAP DeepExplainer — built once, reused per request ──
    if MODEL is not None and SCALER is not None:
        background = load_shap_background(scaler=SCALER)
        init_shap_explainer(MODEL, background)
    else:
        print("[App] SHAP explainer skipped — model or scaler unavailable.")


# ──────────────────────────────────────────────────────────────
#  Inference helper — used by generator + manual_fdia + detect
# ──────────────────────────────────────────────────────────────
def _run_inference(v, c, p, f):
    """
    Scale a (v, c, p, f) tuple, compute power_error, run model.
    Returns: (confidence: float, label: int, power_error: float)
    """
    power_error = abs(p - v * c)
    vals        = np.array([[v, c, p, f, power_error]])
    scaled      = SCALER.transform(vals)
    window      = np.tile(scaled, (WINDOW_SIZE, 1)).reshape(1, WINDOW_SIZE, N_FEATURES)
    confidence  = float(MODEL.predict(window, verbose=0)[0][0])
    label       = 1 if confidence > THRESHOLD else 0
    return confidence, label, power_error


# ──────────────────────────────────────────────────────────────
#  Background healthy-data generator thread
# ──────────────────────────────────────────────────────────────
METER_IDS = ["METER-01", "METER-02", "METER-03", "METER-04", "METER-05","METER-06"]

def _healthy_generator():
    """
    Generates one healthy reading per second per random meter.
    Skips any meter that is currently blocked.
    """
    print("[Generator] Healthy data generator started ✅")
    insert_log("Background healthy-data generator started.", level="INFO")

    while not _stop_event.is_set():
        if MODEL is None or SCALER is None:
            time.sleep(1)
            continue
        try:
            meter_id = random.choice(METER_IDS)

            # Skip blocked meters silently
            if is_meter_blocked(meter_id):
                time.sleep(1)
                continue

            v = 230.0 + random.gauss(0, 2.0)
            c = 15.0  + random.gauss(0, 1.0)
            p = v * c + random.gauss(0, 30.0)   # honest power
            f = 50.0  + random.gauss(0, 0.04)

            confidence, label, pe = _run_inference(v, c, p, f)
            insert_reading(round(v,2), round(c,2), round(p,2), round(f,4),
                           label, confidence, meter_id, power_error=pe)

            if random.random() < 0.10:
                insert_log(f"[AUTO] {meter_id} | V={v:.1f} P={p:.0f} | OK",
                           level="INFO")
        except Exception as exc:
            print(f"[Generator] Error: {exc}")
        time.sleep(1)

    print("[Generator] Stopped.")


def start_background_generator():
    in_reloader_child = os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if (not app.debug) or in_reloader_child:
        t = threading.Thread(target=_healthy_generator, daemon=True,
                             name="HealthyGenerator")
        t.start()
        print(f"[App] Generator thread started (PID {os.getpid()})")
    else:
        print("[App] Reloader parent — skipping generator thread.")


# ──────────────────────────────────────────────────────────────
#  Dashboard
# ──────────────────────────────────────────────────────────────
@app.route("/")
def dashboard():
    metrics = {}
    if os.path.exists("models/metrics.json"):
        with open("models/metrics.json") as f:
            metrics = json.load(f)
    return render_template("index.html", metrics=metrics)


# ──────────────────────────────────────────────────────────────
#  Polling endpoints
# ──────────────────────────────────────────────────────────────
@app.route("/api/readings")
def readings():
    limit = min(int(request.args.get("limit", 50)), 200)
    return jsonify(get_recent_readings(limit))


@app.route("/api/logs")
def logs():
    return jsonify(get_recent_logs(40))


@app.route("/api/alerts")
def alerts():
    return jsonify(get_recent_alerts(20))


@app.route("/api/stats")
def stats():
    return jsonify(get_stats())


@app.route("/api/metrics")
def metrics():
    if not os.path.exists("models/metrics.json"):
        return jsonify({"error": "Metrics not found. Run train.py first."}), 404
    with open("models/metrics.json") as f:
        return jsonify(json.load(f))


@app.route("/api/status")
def status():
    gen_alive = any(t.name == "HealthyGenerator" for t in threading.enumerate())
    return jsonify({
        "model_loaded":      MODEL  is not None,
        "scaler_loaded":     SCALER is not None,
        "threshold":         THRESHOLD,
        "generator_running": gen_alive,
        "n_features":        N_FEATURES,
    })


# ──────────────────────────────────────────────────────────────
#  NEW: Attacked meters — full detail for dashboard table
# ──────────────────────────────────────────────────────────────
@app.route("/api/attacked_meters")
def attacked_meters():
    """
    Returns all records from attack_history.
    Dashboard calls this when user clicks the 'FDIA Detected' stat card.
    Auto-refreshed every second by the frontend.
    """
    limit = min(int(request.args.get("limit", 100)), 500)
    return jsonify(get_attack_history(limit))


# ──────────────────────────────────────────────────────────────
#  NEW: Blocked meters
# ──────────────────────────────────────────────────────────────
@app.route("/api/blocked_meters")
def blocked_meters():
    """Returns currently blocked meters."""
    return jsonify(get_blocked_meters())


@app.route("/api/unblock_meter", methods=["POST"])
def unblock_meter_route():
    """
    Admin endpoint — unblock a meter.
    Body JSON: { "meter_id": "METER-03" }
    """
    data     = request.get_json(force=True) or {}
    meter_id = str(data.get("meter_id", "")).strip()
    if not meter_id:
        return jsonify({"error": "meter_id required"}), 400
    unblock_meter(meter_id)
    return jsonify({"status": "unblocked", "meter_id": meter_id})


# ──────────────────────────────────────────────────────────────
#  SHAP XAI endpoint  (called by dashboard every new reading)
# ──────────────────────────────────────────────────────────────
@app.route("/api/xai")
def xai():
    """
    Compute and return SHAP feature contributions for a single reading.
    Called by dashboard.js updateXAIPanel() via GET with query params:
        voltage, current, power, frequency, power_error

    No side-effects: does NOT write to the database, does NOT block
    meters, does NOT trigger alerts.  Pure SHAP inference only.

    Returns JSON:
    {
        "voltage": 12.4, "current": 5.2, "power": 40.1,
        "frequency": 3.7, "power_error": 38.6,
        "dominant_feature": "power",
        "method": "shap_deep_explainer"
    }
    """
    if MODEL is None or SCALER is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    try:
        voltage     = float(request.args.get("voltage",     230.0))
        current     = float(request.args.get("current",      15.0))
        power       = float(request.args.get("power",      3500.0))
        frequency   = float(request.args.get("frequency",    50.0))
        power_error = float(request.args.get("power_error",
                            abs(power - voltage * current)))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid query parameter: {exc}"}), 400

    # Build the tiled window — identical to _run_inference()
    vals   = np.array([[voltage, current, power, frequency, power_error]])
    scaled = SCALER.transform(vals)
    window = np.tile(scaled, (WINDOW_SIZE, 1)).reshape(1, WINDOW_SIZE, N_FEATURES)

    contribs = compute_shap_contributions(window)
    return jsonify(contribs)


# ──────────────────────────────────────────────────────────────
#  Manual FDIA injection  (external — not called by dashboard UI)
# ──────────────────────────────────────────────────────────────
@app.route("/api/manual_fdia", methods=["POST"])
def manual_fdia():
    """
    External FDIA injection endpoint.

    If the target meter is already BLOCKED, the reading is rejected.
    If theft is detected:
      1. Insert attack_history record
      2. Block the meter
      3. Send SMS alert (simulated)
      4. Insert system logs

    Request  JSON : { voltage, current, power, frequency, meter_id }
    Response JSON : { label, confidence, status, meter_id, blocked, threshold }

    Example theft injection:
        curl -X POST http://127.0.0.1:5000/api/manual_fdia \\
             -H "Content-Type: application/json" \\
             -d '{"voltage":230,"current":15,"power":2000,
                  "frequency":50.0,"meter_id":"METER-03"}'
        → reported 2000W while actual ~3450W  (theft gap ≈ 1450W)
    """
    if MODEL is None or SCALER is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    data      = request.get_json(force=True) or {}
    voltage   = float(data.get("voltage",   230.0))
    current   = float(data.get("current",   15.0))
    power     = float(data.get("power",     3500.0))
    frequency = float(data.get("frequency", 50.0))
    meter_id  = str(data.get("meter_id",    "METER-01"))

    # ── Blocked-meter guard ──
    if is_meter_blocked(meter_id):
        insert_log(f"[BLOCKED] Rejected reading from blocked meter {meter_id}",
                   level="WARN")
        return jsonify({
            "status":    "BLOCKED",
            "meter_id":  meter_id,
            "message":   f"Meter {meter_id} is blocked due to prior theft detection."
        }), 403

    confidence, label, power_error = _run_inference(voltage, current, power, frequency)

    # Persist reading
    insert_reading(voltage, current, power, frequency,
                   label, confidence, meter_id, power_error=power_error)

    if label == 1:
        severity = "CRITICAL" if confidence > 0.85 else "HIGH"

        # ── Attack history ──
        insert_attack_history(
            meter_id, voltage, current, power, frequency,
            power_error, confidence, status="THEFT_DETECTED"
        )
        # ── Alerts table ──
        insert_alert(meter_id, confidence, severity,
                     "ENERGY THEFT DETECTED via manual injection")
        # ── System log ──
        insert_log(
            f"[ALERT] Energy Theft detected on {meter_id} | "
            f"V={voltage} C={current} P={power} | "
            f"Confidence: {confidence:.2%} | Threshold: {THRESHOLD:.3f}",
            level="ALERT"
        )
        # ── Block the meter ──
        block_meter(meter_id, reason="Energy Theft FDIA Detected")
        # ── SMS alert (simulated) ──
        send_sms_alert(meter_id)
        # ── Email alert ──
        send_email_alert(meter_id, confidence)

    else:
        insert_log(
            f"[MANUAL FDIA] No theft on {meter_id} | Conf: {confidence:.2%}",
            level="INFO"
        )

    return jsonify({
        "label":      label,
        "confidence": round(confidence * 100, 2),
        "status":     "THEFT_DETECTED" if label == 1 else "NORMAL",
        "meter_id":   meter_id,
        "blocked":    label == 1,
        "threshold":  round(THRESHOLD * 100, 2),
        "power_error": round(power_error, 2)
    })


# ──────────────────────────────────────────────────────────────
#  Legacy /api/detect  (kept; updated to use THRESHOLD + power_error)
# ──────────────────────────────────────────────────────────────
@app.route("/api/detect", methods=["POST"])
def detect():
    if MODEL is None or SCALER is None:
        return jsonify({"error": "Model not loaded."}), 503

    data      = request.get_json(force=True) or {}
    voltage   = float(data.get("voltage",   230.0))
    current   = float(data.get("current",   15.0))
    power     = float(data.get("power",     3500.0))
    frequency = float(data.get("frequency", 50.0))
    meter_id  = str(data.get("meter_id",    "METER-01"))

    confidence, label, power_error = _run_inference(voltage, current, power, frequency)

    # Build the same tiled window used for inference so SHAP sees
    # identical input (shape: 1, WINDOW_SIZE, N_FEATURES)
    pe     = power_error
    vals   = np.array([[voltage, current, power, frequency, pe]])
    scaled = SCALER.transform(vals)
    window = np.tile(scaled, (WINDOW_SIZE, 1)).reshape(1, WINDOW_SIZE, N_FEATURES)

    # SHAP-based contributions (falls back to deviation if SHAP unavailable)
    shap_contribs = compute_shap_contributions(window)

    reading = {"voltage": voltage, "current": current,
               "power": power, "frequency": frequency,
               "power_error": power_error}
    alert = None

    if label == 1:
        alert = generate_alert(confidence, reading, meter_id,
                               shap_contributions=shap_contribs)
        insert_alert(meter_id, confidence, alert["severity"], alert["alert_message"])
        insert_attack_history(meter_id, voltage, current, power, frequency,
                              power_error, confidence)
        block_meter(meter_id)
        send_sms_alert(meter_id)
        send_email_alert(meter_id, confidence)
        insert_log(f"[ALERT] Energy Theft on {meter_id} | {confidence:.2%}", level="ALERT")
    else:
        insert_log(f"[DETECT] Normal on {meter_id} | {confidence:.2%}", level="INFO")

    insert_reading(voltage, current, power, frequency,
                   label, confidence, meter_id, power_error=power_error)

    return jsonify({
        "label":        label,
        "status":       "THEFT_DETECTED" if label == 1 else "NORMAL",
        "confidence":   round(confidence * 100, 2),
        "threshold":    round(THRESHOLD * 100, 2),
        "power_error":  round(power_error, 2),
        "reading":      reading,
        "xai":          shap_contribs,
        "alert":        alert
    })


# ──────────────────────────────────────────────────────────────
#  Legacy /api/generate_demo  (kept, not used by UI)
# ──────────────────────────────────────────────────────────────
@app.route("/api/generate_demo", methods=["POST"])
def generate_demo():
    if MODEL is None or SCALER is None:
        return jsonify({"error": "Model not loaded."}), 503
    results = []
    for _ in range(10):
        meter_id = random.choice(METER_IDS)
        if is_meter_blocked(meter_id):
            continue
        v = 230 + random.gauss(0, 2)
        c = 15  + random.gauss(0, 1)
        p = v * c + random.gauss(0, 30)
        f = 50  + random.gauss(0, 0.04)
        conf, label, pe = _run_inference(v, c, p, f)
        insert_reading(round(v,2), round(c,2), round(p,2), round(f,4),
                       label, conf, meter_id, power_error=pe)
        results.append({"meter_id": meter_id, "voltage": round(v,2),
                         "current": round(c,2), "power": round(p,2),
                         "frequency": round(f,4), "power_error": round(pe,2),
                         "label": label, "confidence": round(conf*100,2)})
    return jsonify({"results": results, "count": len(results)})


# ──────────────────────────────────────────────────────────────
#  Device Status Table  (Feature 5)
# ──────────────────────────────────────────────────────────────
@app.route("/api/device_status")
def device_status():
    """
    Returns all known meters with their current status:
      Active | Blocked | Suspicious
    Used by the Device Status Table in the dashboard.
    """
    return jsonify(get_device_status_table())


# ──────────────────────────────────────────────────────────────
#  CSV Export endpoints  (Feature 6)
# ──────────────────────────────────────────────────────────────
def _build_csv(rows: list, fieldnames: list) -> str:
    """Helper: convert a list of dicts to a CSV string."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore",
                            lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


@app.route("/api/export/attack_logs")
def export_attack_logs():
    """
    Download a CSV of all confirmed theft events from attack_history.
    Columns: timestamp, device_id, attack_type, detection_confidence, mitigation_action
    """
    rows = get_attack_logs_for_export(limit=5000)
    # Rename keys to match the requested column headers
    renamed = [{
        "timestamp":            r["timestamp"],
        "device_id":            r["meter_id"],
        "attack_type":          r.get("attack_type", "THEFT_DETECTED"),
        "detection_confidence": f"{r['confidence'] * 100:.2f}%",
        "mitigation_action":    r.get("mitigation_action", "METER_BLOCKED"),
    } for r in rows]

    csv_str = _build_csv(renamed, [
        "timestamp", "device_id", "attack_type",
        "detection_confidence", "mitigation_action"
    ])
    return app.response_class(
        response=csv_str,
        status=200,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=attack_logs.csv"}
    )


@app.route("/api/export/sensor_data")
def export_sensor_data():
    """
    Download a CSV of all sensor readings.
    Columns: timestamp, voltage, current, power, device_id, status
    """
    rows = get_sensor_data_for_export(limit=5000)
    renamed = [{
        "timestamp": r["timestamp"],
        "voltage":   r["voltage"],
        "current":   r["current"],
        "power":     r["power"],
        "device_id": r["meter_id"],
        "status":    r["status"],
    } for r in rows]

    csv_str = _build_csv(renamed, [
        "timestamp", "voltage", "current", "power", "device_id", "status"
    ])
    return app.response_class(
        response=csv_str,
        status=200,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sensor_data.csv"}
    )




# ══════════════════════════════════════════════════════════════
#  ATTACKER INTERFACE — new endpoints (no existing code changed)
# ══════════════════════════════════════════════════════════════

@app.route("/attack")
def attack_dashboard():
    """
    Serves the attacker HTML interface.

    HOW TO ACCESS FROM A SECOND DEVICE
    ────────────────────────────────────
    1. Find this machine's LAN IP:
         Windows → ipconfig  (look for IPv4 Address)
         Linux   → ip addr   (look for inet on your WiFi adapter)
    2. On the attacker device (same WiFi network), open:
         http://<THIS_MACHINE_IP>:5000/attack
    3. The SERVER IP in the navbar auto-populates from the browser host.

    Flask binds to 0.0.0.0 in the entry-point below, so all LAN
    interfaces are reachable.

    File locations (relative to app.py):
      static/attack_dashboard.html   ← this file
      static/attack_dashboard.css    ← attacker stylesheet
      static/attack_dashboard.js     ← attacker logic
    """
    from flask import send_from_directory as _sfd
    return _sfd(
        os.path.join(os.path.dirname(__file__), "static"),
        "attack_dashboard.html"
    )


@app.route("/api/sensor-data", methods=["POST"])
def sensor_data():
    """
    Unified sensor-data ingestion endpoint for the attacker interface.

    ┌─────────────────────────────────────────────────────────────────┐
    │  This is the ONLY new route required for the attacker UI.      │
    │  It is a thin wrapper around the existing detection pipeline:   │
    │                                                                 │
    │  1. Normalise field names (device_id ↔ meter_id).              │
    │  2. Call the existing _run_inference() helper.                  │
    │  3. If theft detected → same path as /api/manual_fdia:         │
    │       insert_attack_history, insert_alert, block_meter,         │
    │       send_sms_alert, send_email_alert, insert_log.             │
    │  4. Always insert_reading so the main dashboard graph updates.  │
    │  5. Return a JSON response the attacker UI can parse.           │
    │                                                                 │
    │  Nothing in the existing detection model, mitigation logic,     │
    │  or main dashboard code is touched.                             │
    └─────────────────────────────────────────────────────────────────┘

    Expected JSON body:
    {
      "device_id":  "sensor_1",   ← OR "meter_id"
      "voltage":    230,
      "current":    5,
      "power":      1150,
      "frequency":  50,
      "timestamp":  "2026-03-10 14:30:15"   ← optional
    }
    """
    if MODEL is None or SCALER is None:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    data = request.get_json(force=True) or {}

    # ── Normalise field names ──────────────────────────────────────
    # The attacker UI sends "device_id"; backend uses "meter_id".
    # Accept both so the endpoint is flexible.
    meter_id  = str(data.get("meter_id") or data.get("device_id") or "SENSOR-EXT")
    voltage   = float(data.get("voltage",   230.0))
    current   = float(data.get("current",   15.0))
    power     = float(data.get("power",     3500.0))
    frequency = float(data.get("frequency", 50.0))

    # ── Clamp obviously invalid values to plausible ranges ─────────
    voltage   = max(0.0,  min(voltage,   500.0))
    current   = max(0.0,  min(current,   200.0))
    power     = max(0.0,  min(power,    100000.0))
    frequency = max(40.0, min(frequency, 70.0))

    # ── Blocked-meter guard ────────────────────────────────────────
    # If the targeted meter has already been blocked (due to a prior
    # confirmed theft), reject new data from it, same as /api/manual_fdia.
    if is_meter_blocked(meter_id):
        insert_log(
            f"[SENSOR-DATA] Rejected: meter {meter_id} is blocked.",
            level="WARN"
        )
        return jsonify({
            "status":   "BLOCKED",
            "meter_id": meter_id,
            "message":  f"Meter {meter_id} is currently blocked."
        }), 403

    # ── Inference (uses existing _run_inference — UNCHANGED) ───────
    confidence, label, power_error = _run_inference(voltage, current, power, frequency)

    # ── Persist reading so the defender dashboard graph updates ────
    insert_reading(
        voltage, current, power, frequency,
        label, confidence, meter_id,
        power_error=power_error
    )

    # ── Theft handling (mirrors /api/manual_fdia exactly) ──────────
    if label == 1:
        severity = "CRITICAL" if confidence > 0.85 else "HIGH"

        insert_attack_history(
            meter_id, voltage, current, power, frequency,
            power_error, confidence, status="THEFT_DETECTED"
        )
        insert_alert(
            meter_id, confidence, severity,
            f"ENERGY THEFT via sensor-data endpoint | meter={meter_id}"
        )
        insert_log(
            f"[SENSOR-DATA] THEFT on {meter_id} | "
            f"V={voltage:.1f} C={current:.1f} P={power:.0f} | "
            f"Conf={confidence:.2%} | Threshold={THRESHOLD:.3f}",
            level="ALERT"
        )
        block_meter(meter_id, reason="Energy Theft — detected via /api/sensor-data")
        send_sms_alert(meter_id)
        send_email_alert(meter_id, confidence)

    else:
        insert_log(
            f"[SENSOR-DATA] Normal on {meter_id} | Conf={confidence:.2%}",
            level="INFO"
        )

    return jsonify({
        "label":       label,
        "status":      "THEFT_DETECTED" if label == 1 else "NORMAL",
        "confidence":  round(confidence * 100, 2),
        "threshold":   round(THRESHOLD * 100, 2),
        "meter_id":    meter_id,
        "power_error": round(power_error, 2),
        "blocked":     label == 1,
        "voltage":     round(voltage, 2),
        "current":     round(current, 2),
        "power":       round(power, 2),
        "frequency":   round(frequency, 4),
    })

# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    load_resources()
    insert_log("Flask application started — Energy Theft Detection System.", level="INFO")
    start_background_generator()

    import socket as _socket
    try:
        _s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        _s.connect(("8.8.8.8", 80))
        _lan_ip = _s.getsockname()[0]
        _s.close()
    except Exception:
        _lan_ip = "127.0.0.1"

    print("\n[App] ══════════════════════════════════════════════")
    print(f"[App] Defender Dashboard  → http://127.0.0.1:5000")
    print(f"[App] Defender Dashboard  → http://{_lan_ip}:5000  (LAN)")
    print(f"[App] Attacker Interface  → http://{_lan_ip}:5000/attack  (LAN)")
    print("[App] Thread status       → http://127.0.0.1:5000/api/status")
    print("[App] Attacked meters     → http://127.0.0.1:5000/api/attacked_meters")
    print("[App] Blocked meters      → http://127.0.0.1:5000/api/blocked_meters")
    print("[App] ══════════════════════════════════════════════")
    print("\n[App] To attack from a second device on the same WiFi:")
    print(f"[App]   Open: http://{_lan_ip}:5000/attack")
    print("[App] ══════════════════════════════════════════════\n")
    app.run(debug=True, host="0.0.0.0", port=5000)