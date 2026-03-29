"""
utils/database.py
==================
SQLite database helpers.

Tables (unchanged + new):
  sensor_readings  — all sensor readings + detection results
  system_logs      — system event log
  alerts           — FDIA alert history  (unchanged)
  attack_history   — NEW: detailed log of every confirmed theft event
  blocked_meters   — NEW: meters that have been blocked after theft
  sms_logs         — NEW: simulated SMS alert records

Schema additions to sensor_readings:
  power_error REAL  — derived feature |power - V×I|

New helper functions:
  is_meter_blocked(meter_id) → bool
  block_meter(meter_id, reason) → None
  get_blocked_meters() → list
  unblock_meter(meter_id) → None
  insert_attack_history(...) → None
  insert_sms_log(meter_id, message) → None
  get_attack_history(limit) → list
  get_sms_logs(limit) → list
  send_sms_alert(meter_id) → None  (simulated — prints + stores)
"""

import sqlite3, os
from datetime import datetime

DB_PATH = "dataset/smart_grid.db"

SMS_TEMPLATE = (
    "Your electricity connection has been temporarily suspended "
    "due to detected Energy Theft (FDIA). "
    "For further details contact +91-XXXXXXXXXX."
)


# ──────────────────────────────────────────────
#  Core helpers
# ──────────────────────────────────────────────
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ──────────────────────────────────────────────
#  Schema init
# ──────────────────────────────────────────────
def init_db():
    """Create all tables and add any missing columns to existing ones."""
    os.makedirs("dataset", exist_ok=True)
    conn = get_connection()
    c    = conn.cursor()

    # ── sensor_readings (power_error column added) ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            voltage     REAL,
            current     REAL,
            power       REAL,
            frequency   REAL,
            power_error REAL    DEFAULT 0.0,
            label       INTEGER DEFAULT 0,
            confidence  REAL    DEFAULT 0.0,
            meter_id    TEXT    DEFAULT 'METER-01'
        )
    """)
    # Add column to existing DB if upgrading (safe no-op if already present)
    try:
        c.execute("ALTER TABLE sensor_readings ADD COLUMN power_error REAL DEFAULT 0.0")
    except Exception:
        pass

    # ── system_logs ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS system_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            level     TEXT DEFAULT 'INFO',
            message   TEXT
        )
    """)

    # ── alerts ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT NOT NULL,
            meter_id   TEXT,
            confidence REAL,
            severity   TEXT,
            message    TEXT,
            resolved   INTEGER DEFAULT 0
        )
    """)

    # ── attack_history (NEW) ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS attack_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            meter_id    TEXT,
            voltage     REAL,
            current     REAL,
            power       REAL,
            frequency   REAL,
            power_error REAL,
            confidence  REAL,
            status      TEXT DEFAULT 'THEFT_DETECTED'
        )
    """)

    # ── blocked_meters (NEW) ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS blocked_meters (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            meter_id     TEXT UNIQUE NOT NULL,
            blocked_at   TEXT NOT NULL,
            block_reason TEXT DEFAULT 'Energy Theft FDIA Detected',
            blocked      INTEGER DEFAULT 1
        )
    """)

    # ── sms_logs (NEW) ──
    c.execute("""
        CREATE TABLE IF NOT EXISTS sms_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            meter_id  TEXT,
            message   TEXT,
            status    TEXT DEFAULT 'SIMULATED'
        )
    """)

    conn.commit()
    conn.close()
    print(f"[DB] Database initialised at {DB_PATH}")


# ──────────────────────────────────────────────
#  sensor_readings
# ──────────────────────────────────────────────
def insert_reading(voltage, current, power, frequency,
                   label=0, confidence=0.0, meter_id="METER-01",
                   power_error=None):
    """Insert a sensor reading.  power_error is derived here if not supplied."""
    if power_error is None:
        power_error = abs(power - voltage * current)
    conn = get_connection()
    conn.execute("""
        INSERT INTO sensor_readings
          (timestamp, voltage, current, power, frequency, power_error, label, confidence, meter_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (_now(), voltage, current, power, frequency, round(power_error, 3),
          label, confidence, meter_id))
    conn.commit()
    conn.close()


def get_recent_readings(limit=50):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ──────────────────────────────────────────────
#  system_logs
# ──────────────────────────────────────────────
def insert_log(message, level="INFO"):
    conn = get_connection()
    conn.execute(
        "INSERT INTO system_logs (timestamp, level, message) VALUES (?, ?, ?)",
        (_now(), level, message)
    )
    conn.commit()
    conn.close()


def get_recent_logs(limit=40):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM system_logs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ──────────────────────────────────────────────
#  alerts
# ──────────────────────────────────────────────
def insert_alert(meter_id, confidence, severity, message):
    conn = get_connection()
    conn.execute("""
        INSERT INTO alerts (timestamp, meter_id, confidence, severity, message)
        VALUES (?, ?, ?, ?, ?)
    """, (_now(), meter_id, confidence, severity, message))
    conn.commit()
    conn.close()


def get_recent_alerts(limit=20):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ──────────────────────────────────────────────
#  attack_history  (NEW)
# ──────────────────────────────────────────────
def insert_attack_history(meter_id, voltage, current, power,
                          frequency, power_error, confidence,
                          status="THEFT_DETECTED"):
    conn = get_connection()
    conn.execute("""
        INSERT INTO attack_history
          (timestamp, meter_id, voltage, current, power, frequency,
           power_error, confidence, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (_now(), meter_id, voltage, current, power, frequency,
          round(power_error, 3), confidence, status))
    conn.commit()
    conn.close()


def get_attack_history(limit=50):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attack_history ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ──────────────────────────────────────────────
#  blocked_meters  (NEW)
# ──────────────────────────────────────────────
def is_meter_blocked(meter_id: str) -> bool:
    """Return True if the meter is currently blocked."""
    conn = get_connection()
    row  = conn.execute(
        "SELECT blocked FROM blocked_meters WHERE meter_id=? AND blocked=1",
        (meter_id,)
    ).fetchone()
    conn.close()
    return row is not None


# ──────────────────────────────────────────────
#  Device Status Table  (Feature 5)
# ──────────────────────────────────────────────
def get_device_status_table():
    """
    Returns one row per distinct meter_id seen in sensor_readings.
    Status logic:
      - BLOCKED    → meter is in blocked_meters with blocked=1
      - SUSPICIOUS → last reading had label=1 but meter is not blocked
      - ACTIVE     → last reading was normal (label=0)
    """
    conn = get_connection()

    meters = [r[0] for r in conn.execute(
        "SELECT DISTINCT meter_id FROM sensor_readings ORDER BY meter_id"
    ).fetchall()]

    blocked_set = {r[0] for r in conn.execute(
        "SELECT meter_id FROM blocked_meters WHERE blocked=1"
    ).fetchall()}

    result = []
    for mid in meters:
        row = conn.execute(
            "SELECT timestamp, label FROM sensor_readings "
            "WHERE meter_id=? ORDER BY id DESC LIMIT 1",
            (mid,)
        ).fetchone()
        last_ts    = row["timestamp"] if row else "—"
        last_label = row["label"]     if row else 0

        if mid in blocked_set:
            status = "Blocked"
        elif last_label == 1:
            status = "Suspicious"
        else:
            status = "Active"

        result.append({
            "device_id":   mid,
            "status":      status,
            "last_update": last_ts,
        })

    conn.close()
    return result


# ──────────────────────────────────────────────
#  CSV export helpers  (Feature 6)
# ──────────────────────────────────────────────
def get_attack_logs_for_export(limit=1000):
    """Return attack_history rows for CSV export."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT timestamp, meter_id, status AS attack_type, "
        "confidence, 'METER_BLOCKED' AS mitigation_action "
        "FROM attack_history ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_sensor_data_for_export(limit=1000):
    """Return sensor_readings rows for CSV export."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT timestamp, voltage, current, power, meter_id, "
        "CASE label WHEN 1 THEN 'THEFT' ELSE 'NORMAL' END AS status "
        "FROM sensor_readings ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def block_meter(meter_id: str, reason: str = "Energy Theft FDIA Detected"):
    """
    Mark a meter as blocked.  Uses INSERT OR REPLACE so calling this
    multiple times for the same meter is idempotent.
    """
    conn = get_connection()
    conn.execute("""
        INSERT INTO blocked_meters (meter_id, blocked_at, block_reason, blocked)
        VALUES (?, ?, ?, 1)
        ON CONFLICT(meter_id) DO UPDATE SET
            blocked_at   = excluded.blocked_at,
            block_reason = excluded.block_reason,
            blocked      = 1
    """, (meter_id, _now(), reason))
    conn.commit()
    conn.close()
    insert_log(f"[SECURITY] Meter {meter_id} BLOCKED. Reason: {reason}", level="ALERT")


def unblock_meter(meter_id: str):
    """Admin function: clear a block on a meter."""
    conn = get_connection()
    conn.execute(
        "UPDATE blocked_meters SET blocked=0 WHERE meter_id=?", (meter_id,)
    )
    conn.commit()
    conn.close()
    insert_log(f"[SECURITY] Meter {meter_id} UNBLOCKED by admin.", level="INFO")


def get_blocked_meters():
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM blocked_meters WHERE blocked=1 ORDER BY blocked_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ──────────────────────────────────────────────
#  sms_logs + SMS simulation  (NEW)
# ──────────────────────────────────────────────
def insert_sms_log(meter_id: str, message: str, status: str = "SIMULATED"):
    conn = get_connection()
    conn.execute(
        "INSERT INTO sms_logs (timestamp, meter_id, message, status) VALUES (?, ?, ?, ?)",
        (_now(), meter_id, message, status)
    )
    conn.commit()
    conn.close()


def get_sms_logs(limit=20):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM sms_logs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def send_sms_alert(meter_id: str):
    """
    Simulate SMS dispatch:
      - Prints to console (replaces actual SMS API call)
      - Stores record in sms_logs table
      - Writes to system_logs
    """
    message = SMS_TEMPLATE
    # Console output (replace with Twilio / AWS SNS in production)
    print(f"\n{'='*60}")
    print(f"[SMS] TO: {meter_id}")
    print(f"[SMS] {message}")
    print(f"{'='*60}\n")

    insert_sms_log(meter_id, message)
    insert_log(f"[SMS] Alert sent to {meter_id}", level="INFO")


# ──────────────────────────────────────────────
#  stats
# ──────────────────────────────────────────────
def get_stats():
    conn    = get_connection()
    total   = conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
    fdia    = conn.execute("SELECT COUNT(*) FROM sensor_readings WHERE label=1").fetchone()[0]
    normal  = total - fdia
    alerts  = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
    blocked = conn.execute("SELECT COUNT(*) FROM blocked_meters WHERE blocked=1").fetchone()[0]
    conn.close()
    return {"total": total, "fdia": fdia, "normal": normal,
            "alerts": alerts, "blocked": blocked}