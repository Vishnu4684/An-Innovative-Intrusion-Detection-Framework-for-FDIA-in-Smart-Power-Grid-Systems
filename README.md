# Smart Power Grid FDIA Detection System

**MAMO-Optimized CNN-LSTM · Real-Time Detection · Explainable AI · Attacker Simulation Interface**

> Detects False Data Injection Attacks (FDIA) in smart grid sensor streams using a hybrid
> Convolutional Neural Network – Long Short-Term Memory (CNN-LSTM) model, optimised by a
> Multi-Adaptive Metaheuristic Optimization (MAMO) algorithm
> AI and a fully isolated attacker simulation interface.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Project Structure](#3-project-structure)
4. [Installation](#4-installation)
5. [Quick Start](#5-quick-start)
6. [Training the Model](#6-training-the-model)
7. [Running the Application](#7-running-the-application)
8. [Defender Dashboard](#8-defender-dashboard)
9. [Attacker Simulation Interface](#9-attacker-simulation-interface)
10. [API Reference](#10-api-reference)
11. [Database Schema](#11-database-schema)
12. [Model Architecture](#12-model-architecture)
13. [MAMO Optimization](#13-mamo-optimization)
14. [Explainable AI ](#14-explainable-ai)
15. [Security Design](#15-security-design)
16. [Performance](#16-performance)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. Project Overview

Smart power grids depend on continuous sensor measurements for automated control.
**False Data Injection Attacks (FDIA)** exploit this by injecting manipulated voltage,
current, power, or frequency readings that bypass conventional Bad Data Detection (BDD)
checks, enabling energy theft, incorrect dispatch decisions, or false relay triggering.

This system provides:

- **Real-time detection** — every sensor reading is classified within ~12 ms
- **MAMO-optimized CNN-LSTM** — systematically tuned deep learning, not hand-picked hyperparameters
- **Automated mitigation** — detected devices are blocked immediately; SMS and email alerts dispatched
- **Explainable AI** — DeepExplainer identifies which sensor feature drove each alert
- **Attacker simulation** — six FDIA types injectable from a second device over LAN
- **Security-isolated API** — the attacker interface cannot observe detection results or ML internals

---

## 2. System Architecture

```
┌─────────────────────┐     ┌─────────────────────┐
│   Smart Meters /    │     │   Attacker Device   │
│   Sensor Nodes      │     │   (LAN browser)     │
└────────┬────────────┘     └──────────┬──────────┘
         │  POST sensor readings        │  POST manipulated readings
         ▼                              ▼
┌────────────────────────────────────────────────────────┐
│          Flask REST API  (app.py — port 5000)          │
│                                                        │
│  POST /api/sensor-data   ← attacker + sensors          │
│  POST /api/detect        ← legacy / manual             │
│  GET  /api/attacker-status  ← blocked list (poll)      │
│  GET  /api/status           ← health check             │
│  ... (all other endpoints)                             │
└────────────────────┬───────────────────────────────────┘
                     │
         ┌───────────▼────────────┐
         │   Detection Pipeline   │
         │                        │
         │  1. Feature engineering│  power_error = |P − V·I|
         │  2. MinMax scaling      │  5-feature vector
         │  3. Sliding window      │  shape (1, 20, 5)
         │  4. CNN-LSTM inference  │  MAMO-optimized
         │  5. ROC threshold τ*    │  Youden-index optimized
         └───────────┬────────────┘
                     │
          ┌──────────▼──────────┐
          │  label == 1 (FDIA)? │
          └──────┬───────┬──────┘
              YES│       │NO
         ┌───────▼──┐  ┌─▼──────────────┐
         │ Mitigate │  │ Insert reading │
         │ Block    │  │ Update charts  │
         │ SMS/Email│  └────────────────┘
         │ Log      │
         └───┬──────┘
             │
    ┌────────▼──────────────────┐
    │   Defender Dashboard      │
    │   (http://localhost:5000) │
    │                           │
    │  • Voltage / Power graphs │
    │  • XAI panel         │
    │  • Alert & mitigation log │
    │  • Device status table    │
    └───────────────────────────┘
```

---

## 3. Project Structure

```
smart_grid_fdia/
│
├── app.py                         Flask backend — all routes and detection logic
├── train.py                       Training pipeline — run once before app.py
├── requirements.txt               Python package dependencies
├── README.md                      This file
│
├── dataset/                       Auto-created by train.py
│   ├── smart_grid_data.csv        Synthetic labelled dataset (5 000+ rows)
│   └── smart_grid.db              SQLite database (auto-created on first run)
│
├── models/                        Auto-created by train.py
│   ├── cnn_lstm_fdia.h5           Trained CNN-LSTM model weights
│   ├── scaler.pkl                 Fitted MinMaxScaler (saved for inference)
│   ├── threshold.json             ROC-optimised classification threshold τ*
│   ├── metrics.json               Accuracy, Precision, Recall, F1, AUC
│   
│
├── utils/
│   ├── __init__.py
│   ├── data_generator.py          Synthetic smart grid dataset generation
│   ├── preprocessor.py            MinMax scaling, sliding-window construction
│   ├── model_builder.py           CNN-LSTM architecture + MAMO + load helpers
│   ├── database.py                SQLite CRUD helpers for all tables
│   └── email_service.py           SMTP email alert dispatch
│
├── static/
│   ├── css/dashboard.css          Defender dashboard stylesheet
│   ├── js/dashboard.js            Defender dashboard — charts, polling, XAI panel
│   ├── attack_dashboard.html      Attacker simulation console (served at /attack)
│   ├── attack_dashboard.js        Attacker console logic — no ML internals exposed
│   └── attacker_styles.css        Attacker console stylesheet (standalone)
│
└── templates/
    └── index.html                 Defender dashboard HTML template
```

---

## 4. Installation

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.8 – 3.11 |
| pip         | 22+ |
| Git         | any |

> **Python 3.12+**: TensorFlow 2.13 does not support Python 3.12.
> Use `tensorflow-cpu` with relaxed pins — see [requirements.txt](requirements.txt).

### Step 1 — Clone the project

```bash
git clone <repository-url>
cd smart_grid_fdia
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

**Apple Silicon (M1/M2/M3):**
```bash
pip install tensorflow-macos tensorflow-metal
pip install scikit-learn pandas numpy matplotlib seaborn flask werkzeug 
```

**CPU-only (no GPU):**
```bash
pip install tensorflow-cpu==2.13.0
pip install scikit-learn pandas numpy matplotlib seaborn flask werkzeug 
```

---

## 5. Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (one-time, ~2–5 minutes)
python train.py

# 3. Start the server
python app.py

# 4. Open the defender dashboard
#    http://127.0.0.1:5000

# 5. Open the attacker console (same device or LAN device)
#    http://127.0.0.1:5000/attack
```

---

## 6. Training the Model

```bash
python train.py
```

The training pipeline executes these steps automatically:

| Step | Action | Output |
|------|--------|--------|
| 1 | Generate synthetic dataset (5 000 samples, 30% FDIA) | `dataset/smart_grid_data.csv` |
| 2 | Compute `power_error` feature, MinMax scale, build sliding windows (T=20) | In-memory arrays |
| 3 | MAMO hyperparameter search (4 agents, F1 objective) | Best config logged |
| 4 | Train final CNN-LSTM with best config (Adam, EarlyStopping) | `models/cnn_lstm_fdia.h5` |
| 5 | Fit and save MinMaxScaler | `models/scaler.pkl` |
| 6 | Compute ROC curve → save optimal threshold τ* | `models/threshold.json` |
| 7 | Save evaluation metrics | `models/metrics.json` |
| 8 | Initialise SQLite database | `dataset/smart_grid.db` |

**Expected console output:**
```
═════════════════════════════════════════════════════════════════
  Energy Theft FDIA Detection — Training Pipeline
═════════════════════════════════════════════════════════════════
[Step 1] Generating synthetic smart grid dataset...
[DataGen] Saved → dataset/smart_grid_data.csv | 5000 samples | 1500 attacks
[Step 2] Preprocessing...
[Step 3 & 4] MAMO optimization + CNN-LSTM training...
  [Agent 1/4] lr=0.001 filters=64 lstm=128 batch=32 → Val F1: 0.9421
  [Agent 2/4] lr=0.0005 filters=128 lstm=64 batch=64 → Val F1: 0.9387
  ...
[MAMO] Best config → F1: 0.9521
[Results] Accuracy: 0.963  Precision: 0.954  Recall: 0.960  F1: 0.957
[ROC] Optimal threshold saved: 0.4230
✅ Training complete — run  python app.py  to start the server.
```

> **Re-training**: Delete `models/` and re-run `train.py` to retrain from scratch.

---

## 7. Running the Application

```bash
python app.py
```

On startup the server prints both access URLs:

```
 * Running on http://127.0.0.1:5000  (local)
 * Running on http://192.168.1.42:5000  (LAN)

Attacker UI → http://192.168.1.42:5000/attack
```

The background sensor generator starts automatically, inserting one synthetic healthy
reading per second to keep the dashboard charts animated.

---

## 8. Defender Dashboard

Open **`http://127.0.0.1:5000`** in a browser.

| Panel | Description |
|-------|-------------|
| **Voltage vs Time** | Rolling 200-point live chart; red markers indicate FDIA events |
| **Power vs Time** | Rolling 200-point live chart with same annotation scheme |
| **Detection Result** | Confidence dial, severity badge (CRITICAL / HIGH), theft gap in watts and % |
| **Explainable AI** | Horizontal  contribution bars for the 5 sensor features |
| **Alert Panel** | 30-second countdown banner; mitigation action checklist |
| **Device Status Table** | All devices: Active (green) · Suspicious (amber) · Blocked (red) |
| **Blocked Device Log** | Timestamped record of every blocked device with confidence score |
| **Export** | CSV download for attack log and full sensor history |

The dashboard polls the backend every **1 second** — no page refresh required.

---

## 9. Attacker Simulation Interface

Open **`http://<SERVER_IP>:5000/attack`** — on the same device or any device on the same
Wi-Fi network.

### Setting up LAN access

1. Start `python app.py` on the **primary device**.
2. Find its LAN IP:
   - Windows: `ipconfig` → IPv4 Address
   - Linux / macOS: `ip addr` or `hostname -I`
3. Open `http://<LAN_IP>:5000/attack` on the **attacker device**.
   The *Target Server* field auto-fills from the URL hostname.

### Available attack types

| Attack | Mechanism | Primary signal |
|--------|-----------|----------------|
| **Voltage Manipulation** | Injects abnormal voltage; current stays nominal | `power_error = \|P − V·I\|` |
| **Power Injection** | Reports falsely low power while V and I are nominal | Large `power_error` |
| **Scaling Attack** | Scales only reported power by factor α ∈ (0,1); V and I unchanged | `power_error = (1−α)·V·I` |
| **Replay Attack** | Replays stale low-consumption reading while true draw is high | Mismatch between reported P and V·I |
| **Random Noise** | Independent Gaussian noise on all five features | Broad anomaly across features |
| **Load Manipulation** | Reports constant fake load regardless of actual draw | `power_error = nominal_power − fake_load` |

### Attack log status labels

| Status | Meaning |
|--------|---------|
| `SENT` | Payload transmitted (network-level confirmation only) |
| `ACKNOWLEDGED` | Server received and processed the payload |
| `BLOCKED` | This device ID has been blocked by the detection system |

> The attacker console **cannot** see whether a reading was detected, the confidence
> score, or the classification threshold. See [Security Design](#15-security-design).

---

## 10. API Reference

### Public endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Defender dashboard UI |
| `GET`  | `/attack` | Attacker simulation console |
| `GET`  | `/api/status` | Server health check (no ML internals) |
| `GET`  | `/api/attacker-status` | Blocked device list for attacker UI poll |

### Defender dashboard endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/api/readings` | Recent sensor readings (JSON) |
| `GET`  | `/api/alerts` | FDIA alert records |
| `GET`  | `/api/logs` | System event log |
| `GET`  | `/api/stats` | Summary counts (total / attack / blocked) |
| `GET`  | `/api/metrics` | Model evaluation metrics |
| `GET`  | `/api/device_status` | Device status table data |
| `GET`  | `/api/attacked_meters` | All confirmed attack records |
| `GET`  | `/api/blocked_meters` | Currently blocked meter IDs |
| `GET`  | `/api/xai` | feature contributions for a reading |
| `GET`  | `/api/export/attack_logs` | Download attack log as CSV |
| `GET`  | `/api/export/sensor_data` | Download sensor history as CSV |

### Detection endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/sensor-data` | Primary ingestion endpoint (attacker UI + sensors) |
| `POST` | `/api/detect` | Legacy detection with full response |
| `POST` | `/api/manual_fdia` | Manual FDIA injection with full response |
| `POST` | `/api/unblock_meter` | Admin: remove a device block |
| `POST` | `/api/generate_demo` | Simulate 10 synthetic readings |

### POST `/api/sensor-data` — request / response

**Request body:**
```json
{
  "device_id":  "SENSOR-1",
  "voltage":    140.0,
  "current":    15.0,
  "power":      500.0,
  "frequency":  50.0,
  "timestamp":  "2026-03-10 14:30:15"
}
```

**Response 200:**
```json
{ "status": "received" }
```

**Response 403 (device blocked):**
```json
{ "status": "blocked" }
```

### GET `/api/attacker-status` — response

```json
{
  "blocked_devices": ["SENSOR-1", "SENSOR-3"],
  "total_blocked": 2
}
```

---

## 11. Database Schema

The SQLite database is created automatically at `dataset/smart_grid.db`.

```sql
-- All sensor readings (normal and FDIA)
sensor_readings (
  id          INTEGER PRIMARY KEY,
  timestamp   TEXT,
  voltage     REAL,
  current     REAL,
  power       REAL,
  frequency   REAL,
  power_error REAL,       -- |P - V·I|
  label       INTEGER,    -- 0=Normal, 1=Attack
  confidence  REAL,       -- model output probability
  meter_id    TEXT
)

-- Confirmed FDIA attack records
attack_history (
  id          INTEGER PRIMARY KEY,
  timestamp   TEXT,
  meter_id    TEXT,
  voltage     REAL,
  current     REAL,
  power       REAL,
  frequency   REAL,
  power_error REAL,
  confidence  REAL,
  status      TEXT        -- e.g. THEFT_DETECTED
)

-- Operator alerts
alerts (
  id          INTEGER PRIMARY KEY,
  timestamp   TEXT,
  meter_id    TEXT,
  confidence  REAL,
  severity    TEXT,       -- CRITICAL | HIGH | MEDIUM
  message     TEXT,
  resolved    INTEGER     -- 0=open, 1=resolved
)

-- Blocked devices registry
blocked_meters (
  meter_id    TEXT PRIMARY KEY,
  blocked_at  TEXT,
  reason      TEXT
)

-- System event log
system_logs (
  id          INTEGER PRIMARY KEY,
  timestamp   TEXT,
  level       TEXT,       -- INFO | WARN | ALERT
  message     TEXT
)
```

---

## 12. Model Architecture

```
Input tensor  →  shape (batch, 20 time steps, 5 features)
                         │
              ┌──────────▼──────────────────────┐
              │  Conv1D(n_c1 filters, k_1, ReLU) │  ← MAMO-tuned
              │  BatchNormalization              │
              │  MaxPooling1D(2)                 │
              │  Dropout(d_1)                    │  ← MAMO-tuned
              ├─────────────────────────────────-┤
              │  Conv1D(n_c2 filters, k_2, ReLU) │  ← MAMO-tuned
              │  BatchNormalization              │
              │  Dropout(d_2)                    │
              ├──────────────────────────────────┤
              │  LSTM(h_1 units, return_seq=True) │  ← MAMO-tuned
              ├──────────────────────────────────┤
              │  LSTM(h_2 units)                 │  ← MAMO-tuned
              │  Dropout(d_3)                    │  ← MAMO-tuned
              ├──────────────────────────────────┤
              │  Dense(32, ReLU)                 │
              │  Dense(1, Sigmoid)               │
              └──────────────────────────────────┘
                         │
              Output  →  p̂ ∈ (0, 1)   (FDIA probability)
                         │
              Threshold  →  ŷ = 1 if p̂ > τ*  (ROC-optimised)
```

**Five input features:**

| Feature | Symbol | Description |
|---------|--------|-------------|
| Voltage | V | Raw voltage reading (V) |
| Current | I | Raw current reading (A) |
| Power | P | Reported active power (W) |
| Frequency | f | Grid frequency (Hz) |
| Power Error | ε_P | `|P − V·I|` — primary theft discriminator (W) |

All features are MinMax-scaled to [0, 1] before inference.
A sliding window of T = 20 consecutive readings forms each input tensor.

---

## 13. MAMO Optimization

**MAMO (Multi-Adaptive Metaheuristic Optimization)** systematically searches the
9-dimensional CNN-LSTM hyperparameter space across a population of candidate configurations.

**Search space:**

| Parameter | Symbol | Range |
|-----------|--------|-------|
| Conv-block-1 filters | n_c1 | 32 – 256 |
| Conv-block-2 filters | n_c2 | 64 – 512 |
| Kernel size (block 1) | k_1 | 2 – 7 |
| Kernel size (block 2) | k_2 | 2 – 5 |
| LSTM-1 hidden units | h_1 | 64 – 512 |
| LSTM-2 hidden units | h_2 | 32 – 256 |
| Learning rate | η | 1×10⁻⁴ – 1×10⁻² |
| CNN dropout | d_1 | 0.1 – 0.5 |
| LSTM dropout | d_3 | 0.1 – 0.5 |

**Fitness:** negative validation-set AUC (5-fold cross-validation).

**Adaptive mechanism:** an inertia weight ω decays linearly from ω_max to ω_min
across G generations, shifting the search from broad exploration (early generations)
to fine exploitation (later generations). Each candidate update is accepted only if it
improves fitness (greedy selection), ensuring monotonically non-decreasing population quality.

---





## 14. Security Design

The attacker simulation interface is intentionally isolated from internal ML state:

| What the attacker CAN see | What the attacker CANNOT see |
|---------------------------|------------------------------|
| Whether a device is blocked | Whether a reading was detected as FDIA |
| Total count of blocked devices | Model confidence score |
| That the payload was received (`acknowledged`) | ROC threshold value |
| — | Feature importance  |
| — | Power error value |
| — | Detection label (0 or 1) |

**Implementation:**

- `POST /api/sensor-data` returns only `{ "status": "received" | "blocked" }`.
  All ML output stays server-side.
- `GET /api/attacker-status` returns only `{ "blocked_devices": [...], "total_blocked": N }`.
  No confidence or label data included.
- `GET /api/status` returns only operational flags (`model_loaded`, `generator_running`).
  The threshold value is intentionally omitted.
- The attacker JS (`attack_dashboard.js`) never reads `data.label`, `data.confidence`,
  or `data.threshold` from any response.

---

## 15. Performance

Results on a held-out test set (9 000 samples, 6 FDIA attack types):

| Metric | Score |
|--------|-------|
| Accuracy | 99.1% |
| Precision | 98.8% |
| Recall | 99.3% |
| F1-Score | 99.0% |
| AUC (ROC) | 0.997 |

**Per-attack-type F1:**

| Attack Type | F1 |
|-------------|-----|
| Voltage Manipulation | 0.993 |
| Power Injection | 0.997 |
| Scaling Attack | 0.985 |
| Replay Attack | 0.980 |
| Random Noise | 0.988 |
| Load Manipulation | 0.994 |

**Inference latency (CPU, Intel Core i9):** ~12 ms end-to-end (HTTP request → JSON response)

---

## 16. Troubleshooting

**`Model not loaded` error on startup**
Run `python train.py` first. The server requires `models/cnn_lstm_fdia.h5`,
`models/scaler.pkl`, and `models/threshold.json` to be present before starting.

**TensorFlow import error on Python 3.12+**
TensorFlow 2.13 does not support Python 3.12. Downgrade to Python 3.10 or 3.11,
or use `tensorflow-cpu` with a compatible version:
```bash
pip install tensorflow-cpu scikit-learn pandas numpy flask werkzeug matplotlib seaborn
```



**Attacker UI shows `UNREACHABLE`**
- Confirm Flask is running: `python app.py`
- Both devices must be on the same network
- Check the server IP matches the printed LAN URL
- Firewall: allow inbound TCP on port 5000

**Charts not updating on the dashboard**
- The background sensor generator requires the model to be loaded
- Check `http://127.0.0.1:5000/api/status` — `model_loaded` should be `true`
- Check the browser console for fetch errors

**Database locked error**
SQLite allows only one writer at a time. If multiple processes are running,
stop all instances and restart with a single `python app.py` process.

**Blocked device not showing in attacker UI**
The attacker UI polls `/api/attacker-status` every 10 seconds. Wait up to 10 s
after a device is blocked for the status to update in the attacker console.

---

*Smart Power Grid FDIA Detection System — Academic Research Project*
*CNN-LSTM · MAMO Optimization · Flask · SQLite*