/**
 * attack_dashboard.js
 * ====================
 * Client-side logic for the FDIA Attacker Interface.
 *
 * ┌─────────────────────────────────────────────────────────────────────┐
 * │  HOW THE ATTACKER UI COMMUNICATES WITH THE SERVER                  │
 * │                                                                     │
 * │  1. The user sets SERVER_IP in the navbar input (defaults to the    │
 * │     origin host so it works locally too).                           │
 * │                                                                     │
 * │  2. Every "Send Attack" button calls sendAttack(attackType, payload)│
 * │     which builds a POST to:                                         │
 * │         http://<SERVER_IP>:5000/api/sensor-data                     │
 * │                                                                     │
 * │  3. The server endpoint receives the payload, runs FDIA inference,  │
 * │     and updates the defender dashboard in real time.                │
 * │                                                                     │
 * │  4. The response JSON is logged into the attack log panel with      │
 * │     status: SENT | DETECTED | BLOCKED | FAILED                     │
 * │                                                                     │
 * │  All manipulations stay in the browser — nothing is persisted here. │
 * └─────────────────────────────────────────────────────────────────────┘
 *
 * Attack types and their payload logic
 * ──────────────────────────────────────
 *  VOLTAGE_MANIPULATION  Sends abnormal voltage with valid current/freq.
 *                        Power is faked as voltage * current (no theft gap),
 *                        which confuses the meter's honest reading.
 *
 *  POWER_INJECTION       Sends grossly inflated power value to mask real load.
 *                        power_error = |injected_power - V×I| is very large.
 *
 *  SCALING_ATTACK        Multiplies all sensor values by a scaling factor < 1
 *                        (e.g. 0.6) so the meter reports 60% of true load.
 *
 *  REPLAY_ATTACK         Re-sends the last captured normal reading with a
 *                        fresh timestamp, hoping to mask an ongoing attack.
 *
 *  RANDOM_NOISE          Adds Gaussian-distributed noise to all five features.
 *                        noise_level 0–100 maps to σ of 0–50% of nominal.
 *
 *  LOAD_MANIPULATION     Reports a fake constant load regardless of true draw.
 *                        Equivalent to /api/manual_fdia with fixed power.
 */

"use strict";

// ─────────────────────────────────────────────────────────────
//  Constants — nominal healthy values (same as backend NOMINAL)
// ─────────────────────────────────────────────────────────────
const NOMINAL = {
  voltage:   230.0,
  current:   15.0,
  power:     3500.0,   // honest V×I at nominal operating point
  frequency: 50.0,
};

const ATTACK_LABELS = {
  VOLTAGE_MANIPULATION: "VOLTAGE MANIP",
  POWER_INJECTION:      "POWER INJECT",
  SCALING_ATTACK:       "SCALING ATK",
  REPLAY_ATTACK:        "REPLAY ATK",
  RANDOM_NOISE:         "NOISE INJECT",
  LOAD_MANIPULATION:    "LOAD MANIP",
};

// ─────────────────────────────────────────────────────────────
//  Persistent storage helpers  (localStorage — survives refresh)
// ─────────────────────────────────────────────────────────────
const LS_LOG   = "atk_log_v1";
const LS_STATS = "atk_stats_v1";
const LS_LAST  = "atk_last_reading_v1";
const MAX_STORED_ENTRIES = 200;

function _saveState() {
  try {
    localStorage.setItem(LS_LOG,   JSON.stringify(_attackLog.slice(0, MAX_STORED_ENTRIES)));
    localStorage.setItem(LS_STATS, JSON.stringify(_stats));
    if (_lastNormalReading)
      localStorage.setItem(LS_LAST, JSON.stringify(_lastNormalReading));
  } catch(e) { /* storage full — ignore */ }
}

function _loadState() {
  try {
    const log   = localStorage.getItem(LS_LOG);
    const stats = localStorage.getItem(LS_STATS);
    const last  = localStorage.getItem(LS_LAST);
    if (log)   _attackLog        = JSON.parse(log);
    if (stats) _stats            = JSON.parse(stats);
    if (last)  _lastNormalReading = JSON.parse(last);
  } catch(e) {
    _attackLog = []; _stats = { total:0, detected:0, blocked:0, failed:0 };
  }
}

// ─────────────────────────────────────────────────────────────
//  Module state
// ─────────────────────────────────────────────────────────────
let _lastNormalReading = null;   // cache for replay attack
let _attackLog        = [];      // array of log entry objects
let _stats = {
  total: 0,
  detected: 0,   // will come from backend later
  blocked: 0,
  failed: 0
};

// ─────────────────────────────────────────────────────────────
//  Bootstrap
// ─────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  startClock();
  setupTabs();
  setupRangeInputs();
  _loadState();       // restore log + stats from localStorage on page load
  renderLog();
  updateStats();
  if (_lastNormalReading) updateReplayPreview(_lastNormalReading);
  setStatus("ready", "READY");

  // Pre-populate server IP from current browser host (works when opened via
  // http://SERVER_IP:5000/attack so the user doesn't have to type it)
  const ipInput = document.getElementById("serverIp");
  if (ipInput) {
    const host = window.location.hostname;
    if (host && host !== "127.0.0.1" && host !== "localhost") {
      ipInput.value = host;
    }
  }
});

// ─────────────────────────────────────────────────────────────
//  Clock
// ─────────────────────────────────────────────────────────────
function startClock() {
  const el = document.getElementById("atkClock");
  function tick() {
    if (!el) return;
    const now  = new Date();
    const date = now.toISOString().slice(0, 10);
    const time = now.toTimeString().slice(0, 8);
    el.textContent = `${date}  ${time}`;
  }
  tick();
  setInterval(tick, 1000);
}

// ─────────────────────────────────────────────────────────────
//  Tab switching
// ─────────────────────────────────────────────────────────────
function setupTabs() {
  document.querySelectorAll(".atk-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.target;
      // Deactivate all
      document.querySelectorAll(".atk-tab").forEach(t => t.classList.remove("active"));
      document.querySelectorAll(".attack-pane").forEach(p => p.classList.remove("active"));
      // Activate selected
      tab.classList.add("active");
      const pane = document.getElementById(target);
      if (pane) pane.classList.add("active");
    });
  });
}

// ─────────────────────────────────────────────────────────────
//  Range inputs — live value display
// ─────────────────────────────────────────────────────────────
function setupRangeInputs() {
  document.querySelectorAll("input[type='range']").forEach(input => {
    const displayId = input.dataset.display;
    const display   = displayId ? document.getElementById(displayId) : null;
    if (display) display.textContent = input.value;
    input.addEventListener("input", () => {
      if (display) display.textContent = input.value;
    });
  });
}

// ─────────────────────────────────────────────────────────────
//  Server URL helper
// ─────────────────────────────────────────────────────────────
function getServerUrl() {
  const ipInput = document.getElementById("serverIp");
  const ip      = (ipInput ? ipInput.value.trim() : "") || window.location.hostname;
  // Always use port 5000; handles both http://ip and plain ip
  const base    = ip.startsWith("http") ? ip.replace(/\/$/, "") : `http://${ip}:5000`;
  return base;
}

function getApiUrl(path) {
  return `${getServerUrl()}${path}`;
}

// ─────────────────────────────────────────────────────────────
//  Status indicator
// ─────────────────────────────────────────────────────────────
function setStatus(state, text) {
  const dot  = document.getElementById("statusDot");
  const label = document.getElementById("statusLabel");
  if (dot) {
    dot.className = `atk-dot ${state}`;
  }
  if (label) label.textContent = text;
}

// ─────────────────────────────────────────────────────────────
//  Core send function
//  Called by every attack button with a built payload dict.
// ─────────────────────────────────────────────────────────────
async function sendAttack(attackType, payload, btn) {
  setStatus("sending", "SENDING…");

  if (btn) {
    btn.disabled = true;
    btn.classList.add("sending");
  }

  if (!payload.timestamp) {
    payload.timestamp = new Date().toISOString().slice(0, 19).replace("T", " ");
  }

  if (!payload.device_id && payload.meter_id) {
    payload.device_id = payload.meter_id;
  }

  const url = getApiUrl("/api/sensor-data");

  let logEntry = {
    id: Date.now(),
    attackType: ATTACK_LABELS[attackType] || attackType,
    deviceId: payload.device_id || "UNKNOWN",
    timestamp: payload.timestamp,
    status: "sent",
    payload: { ...payload },
  };

  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();

    // 🔴 BLOCKED CASE
    if (resp.status === 403) {
  logEntry.status = "blocked";
  _stats.blocked++;  // already blocked case
  setStatus("error", "BLOCKED");
}

    // 🟢 NORMAL RESPONSE
else if (resp.ok) {
  logEntry.status = "acknowledged";
  setStatus("ready", "ACK ✓");

  _stats.total++;

  // 🔥 DETECTION
  if (data.label === 1 || data.status === "THEFT_DETECTED") {
    logEntry.status = "detected";
    _stats.detected++;
  }

  // 🔥 BLOCKING (FIRST TIME BLOCK)
  if (data.blocked === true) {
    logEntry.status = "blocked";
    _stats.blocked++;
  }
}

    // ❌ Ignore other errors (no failures counter)
    else {
      logEntry.status = "sent";
      setStatus("error", "ERROR");
    }

  } catch (err) {
    logEntry.status = "sent";
    setStatus("error", "CONNECTION ERROR");
  }

  if (btn) {
    btn.disabled = false;
    btn.classList.remove("sending");
  }

  // Add log
  _attackLog.unshift(logEntry);
  if (_attackLog.length > 200) _attackLog.pop();

  renderLog();
  updateStats();
  _saveState();

  setTimeout(() => setStatus("ready", "READY"), 3000);
}
// ─────────────────────────────────────────────────────────────
//  Attack builders — one per attack type
// ─────────────────────────────────────────────────────────────

/** 1. VOLTAGE MANIPULATION ─────────────────────────────── */
function launchVoltageAttack(btn) {
  const deviceId = v("vm-device") || "SENSOR-1";
  const voltage  = parseFloat(v("vm-voltage"))   || NOMINAL.voltage * 0.6;
  const current  = parseFloat(v("vm-current"))   || NOMINAL.current;
  const freq     = parseFloat(v("vm-frequency")) || NOMINAL.frequency;
  // Power is kept at nominal to create a large voltage-power mismatch
  const power    = voltage * current;   // honest product — mismatch is in voltage

  sendAttack("VOLTAGE_MANIPULATION", {
    device_id: deviceId,
    voltage:   round2(voltage),
    current:   round2(current),
    power:     round2(power),
    frequency: round2(freq),
  }, btn);
}

/** 2. POWER INJECTION ──────────────────────────────────── */
function launchPowerInjection(btn) {
  const deviceId   = v("pi-device")  || "SENSOR-2";
  const injPower   = parseFloat(v("pi-power"))   || 500;
  const voltage    = parseFloat(v("pi-voltage")) || NOMINAL.voltage;
  const current    = parseFloat(v("pi-current")) || NOMINAL.current;
  const frequency  = NOMINAL.frequency;
  // Under-report: injected power is far below V×I
  const actualPwr  = voltage * current;
  const reportPwr  = Math.max(injPower, 10);

  sendAttack("POWER_INJECTION", {
    device_id: deviceId,
    voltage:   round2(voltage),
    current:   round2(current),
    power:     round2(reportPwr),   // falsely low — massive power_error
    frequency: round2(frequency),
  }, btn);
}

/** 3. SCALING ATTACK ──────────────────────────────────────────────── */
function launchScalingAttack(btn) {
  const deviceId = v("sa-device") || "SENSOR-3";
  const factor   = parseFloat(document.getElementById("sa-factor")?.value) || 0.5;

  // HOW A SCALING ATTACK WORKS:
  // V and I remain at nominal (true draw stays high), only P is scaled down.
  // This creates power_error = |reported_power - V*I| which the model detects.
  // Original bug: scaled V, I AND P together:
  //   V=115, I=7.5, P=1750 => V*I=862 => P > V*I (over-report) => NOT detected
  // Fix: only P is scaled, V and I stay at nominal:
  //   V~230, I~15, P=3500*factor => V*I~3450 => power_error=(3450-P) => LARGE => DETECTED
  const voltage  = round2(NOMINAL.voltage  + (Math.random() - 0.5) * 3);
  const current  = round2(NOMINAL.current  + (Math.random() - 0.5) * 0.8);
  const power    = round2(NOMINAL.power    * factor);   // only P scaled down
  const freq     = round2(NOMINAL.frequency + (Math.random() - 0.5) * 0.05);

  sendAttack("SCALING_ATTACK", {
    device_id: deviceId,
    voltage,
    current,
    power,
    frequency: freq,
  }, btn);
}

/** 4. REPLAY ATTACK ──────────────────────────────────────────────── */
function launchReplayAttack(btn) {
  const deviceId = v("ra-device") || "SENSOR-4";

  // HOW A REAL REPLAY ATTACK WORKS:
  // The attacker replays an old low-consumption recording while the customer
  // is ACTUALLY drawing high current (e.g. running heavy industrial equipment).
  // The server computes power_error = |reported_power - V×I|.
  //
  // We send V and I that reflect a HIGH true draw (~18-21A),
  // but P is a stale old low value (35-50% of nominal) - the "replayed" reading.
  // power_error = |P - V*I| can exceed 2000W -> DETECTED as theft.
  const trueVoltage = round2(NOMINAL.voltage  + (Math.random() - 0.5) * 3);
  const trueCurrent = round2(NOMINAL.current  * (1.2 + Math.random() * 0.4));  // 18-21A
  const replayPower = _lastNormalReading
    ? round2(_lastNormalReading.power * (0.35 + Math.random() * 0.15))
    : round2(NOMINAL.power            * (0.35 + Math.random() * 0.15));

  const payload = {
    device_id: deviceId,
    voltage:   trueVoltage,
    current:   trueCurrent,
    power:     replayPower,
    frequency: round2(NOMINAL.frequency + (Math.random() - 0.5) * 0.04),
    timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
  };

  _lastNormalReading = { ...payload };
  updateReplayPreview({ voltage: trueVoltage, current: trueCurrent,
                        power: replayPower, frequency: NOMINAL.frequency });
  sendAttack("REPLAY_ATTACK", payload, btn);
}


/** 5. RANDOM NOISE ──────────────────────────────────────── */
function launchNoiseAttack(btn) {
  const deviceId   = v("rn-device") || "SENSOR-5";
  const noiseLevel = parseFloat(document.getElementById("rn-noise")?.value) || 30;
  // σ scales from 0 (level=0) → 50% of nominal (level=100)
  const sigma = noiseLevel / 100;

  function gauss() {
    // Box-Muller transform
    const u1 = Math.random(), u2 = Math.random();
    return Math.sqrt(-2 * Math.log(u1 + 1e-9)) * Math.cos(2 * Math.PI * u2);
  }

  const voltage  = Math.max(10,  NOMINAL.voltage   + gauss() * NOMINAL.voltage   * sigma);
  const current  = Math.max(0.1, NOMINAL.current   + gauss() * NOMINAL.current   * sigma);
  const power    = Math.max(10,  NOMINAL.power     + gauss() * NOMINAL.power     * sigma);
  const freq     = Math.max(45,  Math.min(55, NOMINAL.frequency + gauss() * 1.5 * sigma));

  sendAttack("RANDOM_NOISE", {
    device_id: deviceId,
    voltage:   round2(voltage),
    current:   round2(current),
    power:     round2(power),
    frequency: round2(freq),
  }, btn);
}

/** 6. LOAD MANIPULATION ────────────────────────────────── */
function launchLoadAttack(btn) {
  const deviceId  = v("lm-device")    || "SENSOR-6";
  const fakeLoad  = parseFloat(v("lm-load")) || 500;
  const voltage   = NOMINAL.voltage + (Math.random() - 0.5) * 4;
  const current   = NOMINAL.current + (Math.random() - 0.5) * 1;

  // Report a fake low load — actual V×I would be ~3450W
  sendAttack("LOAD_MANIPULATION", {
    device_id: deviceId,
    voltage:   round2(voltage),
    current:   round2(current),
    power:     round2(Math.max(fakeLoad, 10)),
    frequency: round2(NOMINAL.frequency),
  }, btn);
}

// ─────────────────────────────────────────────────────────────
//  Connection test
// ─────────────────────────────────────────────────────────────
async function pingServer() {
  const btn = document.getElementById("btnPing");
  if (btn) { btn.textContent = "TESTING…"; btn.disabled = true; }
  setStatus("sending", "PINGING…");

  try {
    const resp = await fetch(getApiUrl("/api/status"), { method: "GET" });
    if (resp.ok) {
      const data = await resp.json();
      setStatus("ready", "CONNECTED ✓");
      addSystemMessage(
        `Server reachable ✓ | Model: ${data.model_loaded ? "loaded" : "not loaded"} | ` +
        `Threshold: ${data.threshold ?? "?"}`
      );
    } else {
      throw new Error(`HTTP ${resp.status}`);
    }
  } catch (err) {
    setStatus("error", "UNREACHABLE");
    addSystemMessage(`Ping failed: ${err.message}. Check SERVER_IP and that Flask is running.`);
  }

  if (btn) { btn.textContent = "TEST CONNECTION"; btn.disabled = false; }
  setTimeout(() => setStatus("ready", "READY"), 4000);
}

// ─────────────────────────────────────────────────────────────
//  Replay preview
// ─────────────────────────────────────────────────────────────
function updateReplayPreview(reading) {
  const el = document.getElementById("replayPreview");
  if (!el || !reading) return;
  el.innerHTML = `
    <strong>Last captured reading:</strong><br/>
    V=${reading.voltage?.toFixed(1)} V &nbsp;|&nbsp;
    I=${reading.current?.toFixed(2)} A &nbsp;|&nbsp;
    P=${reading.power?.toFixed(0)} W &nbsp;|&nbsp;
    f=${reading.frequency?.toFixed(2)} Hz
  `;
}

// ─────────────────────────────────────────────────────────────
//  Log renderer
// ─────────────────────────────────────────────────────────────
function renderLog() {
  const wrap = document.getElementById("logWrap");
  if (!wrap) return;

  if (_attackLog.length === 0) {
    wrap.innerHTML = `
      <div class="log-empty">
        <div class="log-empty-icon">📡</div>
        <div>No attacks launched yet.</div>
        <div class="text-dim">Select an attack type and press Fire.</div>
      </div>`;
    return;
  }

  wrap.innerHTML = _attackLog.map(e => {
    const pillClass   = `pill-${e.status}`;
    const pillText    = e.status.toUpperCase();
    const entryClass  = `status-${e.status}`;
    const confText    = e.confidence != null
      ? `<span class="log-conf">${e.confidence.toFixed ? e.confidence.toFixed(1) : e.confidence}% conf</span>`
      : "";
    const payloadText = Object.entries(e.payload)
      .filter(([k]) => k !== "timestamp" && k !== "device_id")
      .map(([k, v_]) => `${k}=${typeof v_ === "number" ? v_.toFixed(2) : v_}`)
      .join("  ");

    return `
      <div class="log-entry ${entryClass}">
        <div class="log-row1">
          <span class="log-attack-type">${e.attackType}</span>
          <span class="log-status-pill ${pillClass}">${pillText}</span>
        </div>
        <div class="log-row2">
          <span class="log-device">${e.deviceId}</span>
          <span class="text-dim">${e.timestamp}</span>
          ${confText}
        </div>
        <div class="log-payload mt-1">${payloadText}</div>
      </div>`;
  }).join("");
}

// ─────────────────────────────────────────────────────────────
//  Stats update
// ─────────────────────────────────────────────────────────────

function updateStats() {
  setText("statTotal", _stats.total);
  setText("statDetected", _stats.detected);
  setText("statBlocked", _stats.blocked);
}


// ─────────────────────────────────────────────────────────────
//  Clear log
// ─────────────────────────────────────────────────────────────
function clearLog() {
  _attackLog = [];
  _stats     = { total: 0, detected: 0, blocked: 0, failed: 0 };
  _lastNormalReading = null;
  try {
    localStorage.removeItem(LS_LOG);
    localStorage.removeItem(LS_STATS);
    localStorage.removeItem(LS_LAST);
  } catch(e) {}
  renderLog();
  updateStats();
}

// ─────────────────────────────────────────────────────────────
//  System message (appears as a log entry)
// ─────────────────────────────────────────────────────────────
function addSystemMessage(msg) {
  _attackLog.unshift({
    id:         Date.now(),
    attackType: "SYSTEM",
    deviceId:   "—",
    timestamp:  new Date().toISOString().slice(0, 19).replace("T", " "),
    status:     "failed",
    confidence: null,
    serverStatus: null,
    payload:    { message: msg },
  });
  renderLog();
}

// ─────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────
function v(id) {
  const el = document.getElementById(id);
  return el ? el.value.trim() : "";
}

function round2(n) {
  return Math.round(n * 100) / 100;
}

function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}