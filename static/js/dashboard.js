/**
 * dashboard.js  —  Energy Theft FDIA Detection System
 * =====================================================
 * All data arrives by polling backend APIs every 1 second.
 *
 * CHANGES IN THIS VERSION
 * ────────────────────────────────────────────────────
 * 1. MAX_CHART_POINTS raised to 200; READINGS_LIMIT raised to 200.
 *    chartLabels/chartVoltage/chartPower/chartFlags are now a rolling
 *    200-point buffer — older readings no longer disappear prematurely.
 *
 * 2. ALERT_TTL_MS = 30 000 ms (30 s).  showAlertBanner() starts a
 *    per-second countdown that resets whenever a new alert arrives.
 *    clearAlertCountdown() cancels it cleanly.
 *
 * 3. MITIGATION_TTL_MS = 30 000 ms.  updateMitigationPanel() starts
 *    its own countdown in the panel header.  Multiple attacks stack:
 *    each new event re-renders + resets the timer.
 *
 * 4. Full timestamps (YYYY-MM-DD HH:MM:SS) everywhere:
 *      - Blocked Meters panel (blocked_at)
 *      - Latest Readings ticker
 *      - Sensor Readings table
 *      - Attack History modal
 *      - System Logs terminal
 *
 * 5. Device Status Table — GET /api/device_status, rendered into
 *    #deviceStatusBody every poll cycle.  Status rows are coloured:
 *    Active → green, Blocked → red, Suspicious → orange.
 *
 * 6. Export buttons — exportCSV('attack_logs') and
 *    exportCSV('sensor_data') trigger file downloads via anchor click.
 */

"use strict";

// ─────────────────────────────────────────────────────────────
//  Configuration
// ─────────────────────────────────────────────────────────────
const POLL_INTERVAL_MS    = 1000;
const MAX_CHART_POINTS    = 200;   // ← was 60 / 25
const ALERT_TTL_MS        = 30000; // 30 s alert visibility
const MITIGATION_TTL_MS   = 30000; // 30 s mitigation visibility
const READINGS_LIMIT      = 200;   // rows fetched per poll

// ─────────────────────────────────────────────────────────────
//  Module-level state
// ─────────────────────────────────────────────────────────────
let voltageChart, powerChart, confMatrixChart;
let lastSeenReadingId  = 0;
let lastAttackTs       = 0;
let currentAlertState  = "NORMAL";
let metricsLoaded      = false;

// Alert countdown timer handle
let _alertCountdownHandle    = null;
let _alertSecondsLeft        = 0;

// Mitigation countdown timer handle
let _mitCountdownHandle      = null;
let _mitSecondsLeft          = 0;

// Chart rolling buffers — capped at MAX_CHART_POINTS
const chartLabels  = [];
const chartVoltage = [];
const chartPower   = [];
const chartFlags   = [];

// ─────────────────────────────────────────────────────────────
//  Bootstrap
// ─────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  startClock();
  initCharts();
  loadMetrics();
  refreshDashboard();
  setInterval(refreshDashboard, POLL_INTERVAL_MS);
});

// ─────────────────────────────────────────────────────────────
//  Clock — shows full date + time in navbar
// ─────────────────────────────────────────────────────────────
function startClock() {
  const el = document.getElementById("navClock");
  function tick() {
    const now = new Date();
    const date = now.toISOString().slice(0, 10);
    const time = now.toTimeString().slice(0, 8);
    el.textContent = `${date} ${time}`;
  }
  tick();
  setInterval(tick, 1000);
}

// ─────────────────────────────────────────────────────────────
//  Main poll cycle
// ─────────────────────────────────────────────────────────────
function refreshDashboard() {
  Promise.allSettled([
    fetchReadings(),
    fetchAlerts(),
    fetchStats(),
    fetchLogs(),
    fetchBlockedMeters(),
    fetchAttackedMeters(),
    fetchDeviceStatus(),
  ]);
}

// ─────────────────────────────────────────────────────────────
//  1. Readings — charts + table + result panel + XAI
// ─────────────────────────────────────────────────────────────
async function fetchReadings() {
  try {
    const res  = await fetch(`/api/readings?limit=${READINGS_LIMIT}`);
    const rows = await res.json();
    if (!Array.isArray(rows) || rows.length === 0) return;

    // rows newest-first; reverse to process chronologically
    const chronological = [...rows].reverse();
    const newRows = chronological.filter(r => r.id > lastSeenReadingId);

    if (newRows.length > 0) {
      newRows.forEach(r => {
        // Use full timestamp for x-axis label (shows date + time)
        const ts = r.timestamp || new Date().toISOString().slice(0, 19).replace("T", " ");
        // Show only HH:MM:SS on the axis to keep it readable,
        // but tooltip will show the full string via the dataset label
        const axisLabel = ts.slice(11, 19); // HH:MM:SS portion
        chartLabels.push(axisLabel);
        chartVoltage.push(r.voltage);
        chartPower.push(r.power);
        chartFlags.push(r.label === 1 ? 1 : 0);

        // Rolling window: drop oldest when buffer exceeds MAX_CHART_POINTS
        if (chartLabels.length > MAX_CHART_POINTS) {
          chartLabels.shift();
          chartVoltage.shift();
          chartPower.shift();
          chartFlags.shift();
        }
      });

      lastSeenReadingId = newRows[newRows.length - 1].id;
      updateCharts();

      // Update window-size badges
      const pts = chartLabels.length;
      const vBadge = document.getElementById("voltageWindowBadge");
      const pBadge = document.getElementById("powerWindowBadge");
      if (vBadge) vBadge.textContent = `${pts} / ${MAX_CHART_POINTS} pts`;
      if (pBadge) pBadge.textContent = `${pts} / ${MAX_CHART_POINTS} pts`;
    }

    updateReadingsTable(rows);
    const latest = rows[0];
    updateResultPanel(latest);
    updateXAIPanel(latest);

  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  2. Alerts — banner + mitigation + nav status
// ─────────────────────────────────────────────────────────────
async function fetchAlerts() {
  try {
    const res    = await fetch("/api/alerts");
    const alerts = await res.json();
    if (!Array.isArray(alerts)) return;

    if (alerts.length > 0) {
      const latest   = alerts[0];
      const alertAge = Date.now() - new Date(latest.timestamp).getTime();

      if (alertAge < ALERT_TTL_MS) {
        const isNew = currentAlertState !== "ATTACK" ||
                      new Date(latest.timestamp).getTime() > lastAttackTs;
        if (isNew) {
          currentAlertState = "ATTACK";
          lastAttackTs = new Date(latest.timestamp).getTime();
          showAlertBanner(latest);
          updateMitigationPanel(latest);
        }
        setNavStatus("ATTACK");
        return;
      }
    }

    // No recent alert
    if (currentAlertState !== "NORMAL") {
      currentAlertState = "NORMAL";
      hideAlertBanner();
      clearMitigationPanel();
      setNavStatus("NORMAL");
    }

  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  3. Stats
// ─────────────────────────────────────────────────────────────
async function fetchStats() {
  try {
    const res  = await fetch("/api/stats");
    const data = await res.json();
    document.querySelector("#statTotal   .stat-num").textContent = data.total   ?? 0;
    document.querySelector("#statNormal  .stat-num").textContent = data.normal  ?? 0;
    document.querySelector("#statFDIA    .stat-num").textContent = data.fdia    ?? 0;
    document.querySelector("#statAlerts  .stat-num").textContent = data.alerts  ?? 0;
    document.querySelector("#statBlocked .stat-num").textContent = data.blocked ?? 0;
  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  4. Logs — full timestamp in terminal
// ─────────────────────────────────────────────────────────────
async function fetchLogs() {
  try {
    const res  = await fetch("/api/logs");
    const logs = await res.json();
    if (!Array.isArray(logs)) return;

    const term = document.getElementById("logTerminal");
    term.innerHTML = logs.map(l => {
      const lvl  = l.level || "INFO";
      const cls  = lvl === "ALERT" ? "log-alert" : lvl === "WARN" ? "log-warn" : "log-info";
      // Show full date+time
      const ts   = l.timestamp || "";
      return `<div class="log-line">
        <span class="log-time">${ts}</span>
        <span class="${cls}">[${lvl}]</span> ${l.message}
      </div>`;
    }).join("");
    term.scrollTop = 0;
  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  5. Metrics — static, fetched once
// ─────────────────────────────────────────────────────────────
async function loadMetrics() {
  if (metricsLoaded) return;
  try {
    const res  = await fetch("/api/metrics");
    if (!res.ok) return;
    const data = await res.json();
    if (data.error) return;

    setMetricBar("mAcc", "mAccVal", data.accuracy);
    setMetricBar("mPre", "mPreVal", data.precision);
    setMetricBar("mRec", "mRecVal", data.recall);
    setMetricBar("mF1",  "mF1Val",  data.f1_score);

    document.getElementById("footerStatus").textContent =
      `CNN-LSTM | Acc: ${(data.accuracy * 100).toFixed(1)}%` +
      ` | Prec: ${(data.precision * 100).toFixed(1)}%` +
      ` | Rec: ${(data.recall * 100).toFixed(1)}%` +
      ` | F1: ${(data.f1_score * 100).toFixed(1)}%`;

    if (data.confusion_matrix) renderConfusionMatrix(data.confusion_matrix);
    metricsLoaded = true;
  } catch (e) { /* silent */ }
}

function setMetricBar(barId, valId, rawVal) {
  const pct = Math.round(rawVal * 100);
  document.getElementById(barId).style.width = pct + "%";
  document.getElementById(valId).textContent = pct + "%";
}

// ─────────────────────────────────────────────────────────────
//  Charts
// ─────────────────────────────────────────────────────────────
function initCharts() {
  const vCtx = document.getElementById("voltageChart").getContext("2d");
  voltageChart = new Chart(vCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Voltage (V)",
        data: [],
        borderColor: "#00c8ff",
        backgroundColor: "rgba(0,200,255,0.06)",
        borderWidth: 1.5,
        tension: 0.4,
        pointRadius: 0,          // no dots at 200 pts — too cluttered
        pointHoverRadius: 4,
        fill: true,
        segment: {
          borderColor: ctx => chartFlags[ctx.p1DataIndex] === 1 ? "#ff3355" : "#00c8ff",
        },
        pointBackgroundColor: ctx => chartFlags[ctx.dataIndex] === 1 ? "#ff3355" : "#00c8ff",
      }]
    },
    options: buildChartOptions("Voltage (V)", [150, 320], "#00c8ff")
  });

  const pCtx = document.getElementById("powerChart").getContext("2d");
  powerChart = new Chart(pCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Power (W)",
        data: [],
        borderColor: "#00ff88",
        backgroundColor: "rgba(0,255,136,0.06)",
        borderWidth: 1.5,
        tension: 0.4,
        pointRadius: 0,
        pointHoverRadius: 4,
        fill: true,
        segment: {
          borderColor: ctx => chartFlags[ctx.p1DataIndex] === 1 ? "#ff3355" : "#00ff88",
        },
        pointBackgroundColor: ctx => chartFlags[ctx.dataIndex] === 1 ? "#ff3355" : "#00ff88",
      }]
    },
    options: buildChartOptions("Power (W)", [0, 12000], "#00ff88")
  });
}

function buildChartOptions(label, yRange, color) {
  return {
    responsive: true,
    animation:  { duration: 0 },   // no animation at 200 pts — keeps it snappy
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: "#0a1e33",
        borderColor: color,
        borderWidth: 1,
        titleColor: color,
        bodyColor:  "#c8e6ff",
        titleFont: { family: "'Share Tech Mono', monospace", size: 11 },
        bodyFont:  { family: "'Share Tech Mono', monospace", size: 11 },
      }
    },
    scales: {
      x: {
        ticks: {
          color: "#4a7fa0",
          font: { family: "'Share Tech Mono', monospace", size: 9 },
          maxTicksLimit: 10,
          maxRotation: 0,
        },
        grid: { color: "#0d2040" }
      },
      y: {
        suggestedMin: yRange[0],
        suggestedMax: yRange[1],
        ticks: { color: color, font: { family: "'Share Tech Mono', monospace", size: 10 } },
        grid:  { color: "#0d2040" }
      }
    }
  };
}

function updateCharts() {
  voltageChart.data.labels            = [...chartLabels];
  voltageChart.data.datasets[0].data  = [...chartVoltage];
  powerChart.data.labels              = [...chartLabels];
  powerChart.data.datasets[0].data    = [...chartPower];
  // "none" prevents animation jitter at high update rates
  voltageChart.update("none");
  powerChart.update("none");
}

// ─────────────────────────────────────────────────────────────
//  Result panel
// ─────────────────────────────────────────────────────────────
function updateResultPanel(r) {
  if (!r) return;
  const isAtk = r.label === 1;
  const conf  = (r.confidence * 100).toFixed(1);
  const body  = document.getElementById("resultBody");

  const actualPower   = (r.voltage * r.current).toFixed(0);
  const reportedPower = parseFloat(r.power).toFixed(0);
  const theftGapW     = Math.max(0, actualPower - reportedPower).toFixed(0);
  const theftGapPct   = actualPower > 0
    ? ((theftGapW / actualPower) * 100).toFixed(1) : "0.0";

  body.innerHTML = `
    <div class="result-${isAtk ? "attack" : "normal"}">
      <div class="result-status-${isAtk ? "attack" : "normal"} mb-2">
        ${isAtk ? "⚡ ENERGY THEFT" : "✅ NORMAL"}
      </div>
      <div class="result-conf-circle ${isAtk ? "danger" : ""}">
        ${conf}%
      </div>
      <div class="mt-2" style="font-family:'Share Tech Mono',monospace;font-size:11px;color:var(--text-dim);">
        CONFIDENCE SCORE
      </div>
      <div class="mt-3" style="font-family:'Share Tech Mono',monospace;font-size:10px;">
        <div style="color:var(--text-dim);">
          METER: <span style="color:var(--accent)">${r.meter_id || "—"}</span>
        </div>
        <div style="color:var(--text-dim);margin-top:4px;">
          STATUS: <span style="color:${isAtk ? "var(--danger)" : "var(--green)"}">
            ${isAtk ? "🔴 BLOCKED" : "🟢 ONLINE"}
          </span>
        </div>
        <div style="color:var(--text-dim);margin-top:4px;">
          REPORTED: <span style="color:${isAtk ? "var(--danger)" : "var(--accent)"}">
            ${reportedPower} W</span>
          &nbsp;|&nbsp;
          ACTUAL: <span style="color:var(--accent)">${actualPower} W</span>
        </div>
        ${isAtk ? `
        <div class="theft-gap-badge mt-2">
          THEFT GAP: <span style="color:var(--danger)">${theftGapW} W (${theftGapPct}%)</span>
        </div>` : ""}
      </div>
    </div>`;
}

// ─────────────────────────────────────────────────────────────
//  XAI panel — SHAP backend
// ─────────────────────────────────────────────────────────────
const XAI_FEATS = ["voltage", "current", "power", "frequency", "power_error"];

const XAI_COLORS = {
  voltage:     "#00c8ff",
  current:     "#00ff88",
  power:       "#ffa500",
  frequency:   "#cc44ff",
  power_error: "#ff3355"
};

const XAI_LABELS = {
  voltage:     "Voltage",
  current:     "Current",
  power:       "Power Under-Report",
  frequency:   "Frequency",
  power_error: "Power Error (|P−V×I|)"
};

let _lastXaiReadingId = -1;

async function updateXAIPanel(r) {
  if (!r) return;
  const panel = document.getElementById("xaiPanel");
  if (r.id === _lastXaiReadingId) return;
  _lastXaiReadingId = r.id;

  panel.innerHTML = `
    <div style="font-family:'Share Tech Mono',monospace;font-size:10px;
      color:var(--text-dim);padding:12px 0;text-align:center;">
      <i class="fas fa-spinner fa-spin"></i> Computing SHAP values…
    </div>`;

  try {
    const pe = r.power_error != null
      ? parseFloat(r.power_error)
      : Math.abs(parseFloat(r.power) - parseFloat(r.voltage) * parseFloat(r.current));

    const params = new URLSearchParams({
      voltage:     r.voltage,
      current:     r.current,
      power:       r.power,
      frequency:   r.frequency,
      power_error: pe.toFixed(4)
    });

    const res  = await fetch(`/api/xai?${params}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderXAIPanel(panel, data, r);

  } catch (err) {
    panel.innerHTML = `
      <div style="font-family:'Share Tech Mono',monospace;font-size:10px;
        color:var(--danger);padding:8px;">
        SHAP unavailable: ${err.message}
      </div>`;
  }
}

function renderXAIPanel(panel, shap, r) {
  const actualPower = parseFloat(r.voltage) * parseFloat(r.current);
  const reportedPwr = parseFloat(r.power);
  const theftGapW   = Math.max(0, actualPower - reportedPwr).toFixed(1);
  const theftGapPct = actualPower > 0
    ? ((theftGapW / actualPower) * 100).toFixed(1) : "0.0";

  const dominant    = shap.dominant_feature || "";
  const method      = shap.method           || "";
  const methodBadge = method === "shap_deep_explainer"
    ? `<span style="color:#00ff88;font-size:9px;letter-spacing:1px;">SHAP</span>`
    : `<span style="color:#ff9500;font-size:9px;letter-spacing:1px;">FALLBACK</span>`;

  let html = `
    <div style="display:flex;justify-content:space-between;align-items:center;
      margin-bottom:8px;font-family:'Share Tech Mono',monospace;font-size:10px;
      color:var(--text-dim);">
      <span>FEATURE IMPORTANCE</span>${methodBadge}
    </div>`;

  for (const feat of XAI_FEATS) {
    const pct = parseFloat(shap[feat] || 0);
    const col = XAI_COLORS[feat];
    const lbl = XAI_LABELS[feat];
    const isDominant = feat === dominant;

    html += `
      <div class="xai-bar-container" ${isDominant ? 'style="border-left:2px solid var(--warning);padding-left:4px;"' : ""}>
        <div class="xai-feat-name">${lbl}
          ${isDominant ? '<span style="color:var(--warning);font-size:9px;"> ★</span>' : ""}
        </div>
        <div class="xai-bar-row">
          <div class="xai-track">
            <div class="xai-fill"
              style="width:${Math.min(pct, 100)}%;
                     background:linear-gradient(90deg,${col}88,${col});">
            </div>
          </div>
          <span class="xai-pct" style="color:${col}">${pct.toFixed(1)}%</span>
        </div>
      </div>`;
  }

  html += `<div class="xai-dominant">
    ⚠ Dominant:
    <span style="color:var(--warning)">
      ${dominant.replace(/_/g, " ").toUpperCase()}
    </span>
  </div>`;

  if (parseFloat(theftGapW) > 50) {
    html += `<div class="theft-gap-xai mt-2">
      💸 UNDER-REPORTED:
      <span style="color:var(--danger)">${theftGapW} W (${theftGapPct}%)</span>
    </div>`;
  }

  panel.innerHTML = html;
}

// ─────────────────────────────────────────────────────────────
//  Sensor readings table — full timestamps
// ─────────────────────────────────────────────────────────────
function updateReadingsTable(rows) {
  const tbody = document.getElementById("readingsBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="text-center py-4 text-muted">
      Waiting for readings…</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.slice(0, 50).map(r => {
    const isAtk   = r.label === 1;
    const badge   = isAtk
      ? `<span class="badge-fdia">THEFT</span>`
      : `<span class="badge-normal">NORMAL</span>`;
    const confColor = isAtk ? "var(--danger)" : "var(--green)";
    const ts        = r.timestamp || "";  // full YYYY-MM-DD HH:MM:SS
    const pe        = r.power_error != null ? parseFloat(r.power_error).toFixed(1) : "—";
    const peColor   = isAtk ? "var(--danger)" : "var(--text-dim)";
    return `<tr ${isAtk ? 'style="background:#130308;"' : ""}>
      <td style="white-space:nowrap">${ts}</td>
      <td style="color:var(--accent)">${r.meter_id}</td>
      <td>${r.voltage}</td>
      <td>${r.current}</td>
      <td>${r.power}</td>
      <td>${r.frequency}</td>
      <td style="color:${peColor}">${pe}</td>
      <td>${badge}</td>
      <td style="color:${confColor}">${(r.confidence * 100).toFixed(1)}%</td>
    </tr>`;
  }).join("");
  updateTicker(rows);
}

// ─────────────────────────────────────────────────────────────
//  Alert banner — 30 s countdown, resets on new attack
// ─────────────────────────────────────────────────────────────
function showAlertBanner(alert) {
  const box = document.getElementById("alertBox");
  box.classList.remove("d-none");
  document.getElementById("alertTitle").textContent = "⚡ ENERGY THEFT DETECTED";
  document.getElementById("alertSub").textContent   =
    `${alert.severity || "HIGH"} | Meter: ${alert.meter_id} | ${alert.timestamp}`;
  document.getElementById("alertConf").textContent  =
    (alert.confidence * 100).toFixed(1) + "%";
  const mitBadge = document.getElementById("mitBadge");
  if (mitBadge) mitBadge.style.display = "inline-block";

  // Start / reset the countdown
  clearAlertCountdown();
  _alertSecondsLeft = Math.ceil(ALERT_TTL_MS / 1000);
  _updateAlertTimer();
  _alertCountdownHandle = setInterval(() => {
    _alertSecondsLeft--;
    _updateAlertTimer();
    if (_alertSecondsLeft <= 0) clearAlertCountdown();
  }, 1000);
}

function _updateAlertTimer() {
  const el = document.getElementById("alertTimer");
  if (el) el.textContent = `${Math.max(0, _alertSecondsLeft)}s`;
}

function clearAlertCountdown() {
  if (_alertCountdownHandle) {
    clearInterval(_alertCountdownHandle);
    _alertCountdownHandle = null;
  }
}

function hideAlertBanner() {
  clearAlertCountdown();
  document.getElementById("alertBox").classList.add("d-none");
  const mitBadge = document.getElementById("mitBadge");
  if (mitBadge) mitBadge.style.display = "none";
}

// ─────────────────────────────────────────────────────────────
//  Mitigation panel — 30 s countdown, stacks on new attacks
// ─────────────────────────────────────────────────────────────
const THEFT_MITIGATION_ACTIONS = (meterId) => [
  `🔴 BLOCK meter ${meterId} — supply suspended`,
  `📲 SMS alert sent to account holder of ${meterId}`,
  "📉 FLAGGED: Reported power far below actual V×I",
  "📋 OPEN fraud investigation case in billing system",
  "📡 NOTIFY grid operator — energy theft confirmed",
  "🔒 LOCK meter firmware update channel",
  "🔁 SCHEDULE physical meter inspection"
];

function updateMitigationPanel(alert) {
  const panel   = document.getElementById("mitigationPanel");
  const actions = THEFT_MITIGATION_ACTIONS(alert.meter_id);
  const conf    = (alert.confidence * 100).toFixed(1);

  let html = `<div style="font-family:'Share Tech Mono',monospace;font-size:10px;
    color:var(--danger);margin-bottom:8px;letter-spacing:1px;">
    ▶ AUTOMATED THEFT MITIGATION ACTIVE</div>`;

  actions.forEach((action, i) => {
    html += `<div class="mit-action ${i < 2 ? "critical" : ""}"
      style="animation-delay:${i * 0.08}s">${action}</div>`;
  });

  html += `<div class="mit-notify">
    [ENERGY THEFT ALERT] Meter ${alert.meter_id} is under-reporting consumption.
    Confidence: ${conf}%. Meter BLOCKED. Fraud case opened.<br/>
    <span style="color:var(--text-dim)">Timestamp: ${alert.timestamp}</span>
  </div>`;

  panel.innerHTML = html;

  // Start / reset mitigation countdown in panel header
  clearMitigationCountdown();
  _mitSecondsLeft = Math.ceil(MITIGATION_TTL_MS / 1000);
  const mitBadge     = document.getElementById("mitBadge");
  const mitCountdown = document.getElementById("mitCountdown");
  if (mitBadge)     { mitBadge.style.display = "inline-block"; }
  if (mitCountdown) { mitCountdown.classList.remove("d-none"); mitCountdown.textContent = `${_mitSecondsLeft}s`; }

  _mitCountdownHandle = setInterval(() => {
    _mitSecondsLeft--;
    if (mitCountdown) mitCountdown.textContent = `${Math.max(0, _mitSecondsLeft)}s`;
    if (_mitSecondsLeft <= 0) clearMitigationCountdown();
  }, 1000);
}

function clearMitigationCountdown() {
  if (_mitCountdownHandle) {
    clearInterval(_mitCountdownHandle);
    _mitCountdownHandle = null;
  }
}

function clearMitigationPanel() {
  clearMitigationCountdown();
  const mitBadge     = document.getElementById("mitBadge");
  const mitCountdown = document.getElementById("mitCountdown");
  if (mitBadge)     mitBadge.style.display = "none";
  if (mitCountdown) mitCountdown.classList.add("d-none");
  document.getElementById("mitigationPanel").innerHTML = `
    <div class="mitigation-placeholder">
      <i class="fas fa-shield-check fa-2x mb-2"></i>
      <p>No active threats. System secure.</p>
    </div>`;
}

// ─────────────────────────────────────────────────────────────
//  Nav status
// ─────────────────────────────────────────────────────────────
function setNavStatus(state) {
  const el = document.getElementById("systemStatus");
  if (state === "ATTACK") {
    el.innerHTML = '<span class="status-dot status-crit"></span> ATTACK DETECTED';
  } else {
    el.innerHTML = '<span class="status-dot status-ok"></span> SYSTEM ONLINE';
  }
}

// ─────────────────────────────────────────────────────────────
//  Confusion matrix
// ─────────────────────────────────────────────────────────────
function renderConfusionMatrix(cm) {
  const TN = cm[0][0], FP = cm[0][1], FN = cm[1][0], TP = cm[1][1];
  if (confMatrixChart) confMatrixChart.destroy();

  const ctx = document.getElementById("confMatrixChart").getContext("2d");
  confMatrixChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["TN", "FP", "FN", "TP"],
      datasets: [{
        data: [TN, FP, FN, TP],
        backgroundColor: [
          "rgba(0,200,255,0.7)", "rgba(255,149,0,0.7)",
          "rgba(255,51,85,0.7)", "rgba(0,255,136,0.7)"
        ],
        borderColor: ["#00c8ff", "#ff9500", "#ff3355", "#00ff88"],
        borderWidth: 2,
        borderRadius: 4,
      }]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0a1e33",
          borderWidth: 1,
          titleFont: { family: "'Share Tech Mono', monospace", size: 11 },
          bodyFont:  { family: "'Share Tech Mono', monospace", size: 11 },
        }
      },
      scales: {
        x: {
          ticks: { color: "#4a7fa0", font: { family: "'Share Tech Mono',monospace", size: 10 } },
          grid:  { color: "#0d2040" }
        },
        y: {
          ticks: { color: "#4a7fa0", font: { family: "'Share Tech Mono',monospace", size: 10 } },
          grid:  { color: "#0d2040" }
        }
      }
    }
  });
}

// ─────────────────────────────────────────────────────────────
//  Latest Readings Ticker — full timestamp
// ─────────────────────────────────────────────────────────────
function updateTicker(rows) {
  const tbody = document.getElementById("tickerBody");
  if (!tbody) return;
  const top5 = rows.slice(0, 5);
  tbody.innerHTML = top5.map(r => {
    const isAtk    = r.label === 1;
    const badge    = isAtk
      ? `<span class="badge-fdia">THEFT</span>`
      : `<span class="badge-normal">OK</span>`;
    const rowStyle = isAtk ? 'style="background:#1a030a;"' : "";
    const ts       = r.timestamp || "";   // full date+time
    const pe       = r.power_error != null ? parseFloat(r.power_error).toFixed(0) : "—";
    const peColor  = isAtk ? "var(--danger)" : "var(--text-dim)";
    return `<tr ${rowStyle}>
      <td style="white-space:nowrap;font-size:10px">${ts}</td>
      <td style="color:var(--accent)">${r.meter_id}</td>
      <td style="color:${isAtk ? "var(--danger)" : "inherit"}">${r.power}</td>
      <td style="color:${peColor}">${pe}</td>
      <td>${badge}</td>
    </tr>`;
  }).join("");
}

// ─────────────────────────────────────────────────────────────
//  Blocked Meters panel — full date+time timestamp
// ─────────────────────────────────────────────────────────────
async function fetchBlockedMeters() {
  try {
    const res  = await fetch("/api/blocked_meters");
    const rows = await res.json();
    if (!Array.isArray(rows)) return;

    const el = document.getElementById("blockedBody");
    if (!el) return;
    document.getElementById("blockedCount").textContent = rows.length;

    if (!rows.length) {
      el.innerHTML = `<tr><td colspan="3" class="text-center py-3 text-muted">
        No blocked meters.</td></tr>`;
      return;
    }
    el.innerHTML = rows.map(r => {
      // Show full date + time (not split on space anymore)
      const ts = r.blocked_at || "—";
      return `<tr style="background:#110208;">
        <td style="color:var(--danger)">${r.meter_id}</td>
        <td style="white-space:nowrap;font-size:10px">${ts}</td>
        <td style="color:var(--text-dim);font-size:10px;">${r.block_reason || "Theft"}</td>
      </tr>`;
    }).join("");
  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  Attacked Meters modal — full timestamp
// ─────────────────────────────────────────────────────────────
let attackedMetersData = [];
let modalOpen = false;

async function fetchAttackedMeters() {
  try {
    const res  = await fetch("/api/attacked_meters?limit=100");
    const rows = await res.json();
    if (!Array.isArray(rows)) return;
    attackedMetersData = rows;
    if (modalOpen) renderAttackedMetersTable(rows);
  } catch (e) { /* silent */ }
}

function openAttackedMetersModal() {
  modalOpen = true;
  document.getElementById("attackedModal").classList.remove("d-none");
  renderAttackedMetersTable(attackedMetersData);
}

function closeAttackedMetersModal() {
  modalOpen = false;
  document.getElementById("attackedModal").classList.add("d-none");
}

function renderAttackedMetersTable(rows) {
  const tbody = document.getElementById("attackedModalBody");
  if (!tbody) return;
  if (!rows || !rows.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="text-center py-4 text-muted">
      No theft events recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map(r => {
    const ts   = r.timestamp || "—";   // full date + time
    const conf = (r.confidence * 100).toFixed(1);
    const pe   = r.power_error != null ? parseFloat(r.power_error).toFixed(1) : "—";
    return `<tr>
      <td style="white-space:nowrap">${ts}</td>
      <td style="color:var(--danger)">${r.meter_id}</td>
      <td>${r.voltage}</td>
      <td>${r.current}</td>
      <td style="color:var(--danger)">${r.power}</td>
      <td>${r.frequency}</td>
      <td style="color:var(--warning)">${pe}</td>
      <td style="color:var(--danger)">${conf}%</td>
    </tr>`;
  }).join("");
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && modalOpen) closeAttackedMetersModal();
});

// ─────────────────────────────────────────────────────────────
//  Device Status Table — Feature 5
// ─────────────────────────────────────────────────────────────
async function fetchDeviceStatus() {
  try {
    const res  = await fetch("/api/device_status");
    const rows = await res.json();
    if (!Array.isArray(rows)) return;

    const tbody = document.getElementById("deviceStatusBody");
    const countEl = document.getElementById("deviceCount");
    if (!tbody) return;

    if (countEl) countEl.textContent = `${rows.length} device${rows.length !== 1 ? "s" : ""}`;

    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="3" class="text-center py-4 text-muted">
        No devices detected yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows.map(r => {
      const status = r.status || "Active";
      let statusBadge, rowStyle;

      switch (status) {
        case "Blocked":
          statusBadge = `<span class="device-status-badge device-blocked">⛔ BLOCKED</span>`;
          rowStyle    = 'style="background:#130208;"';
          break;
        case "Suspicious":
          statusBadge = `<span class="device-status-badge device-suspicious">⚠ SUSPICIOUS</span>`;
          rowStyle    = 'style="background:#131000;"';
          break;
        default:
          statusBadge = `<span class="device-status-badge device-active">✅ ACTIVE</span>`;
          rowStyle    = "";
      }

      const ts = r.last_update || "—";  // full date+time from DB
      return `<tr ${rowStyle}>
        <td style="color:var(--accent);font-weight:600">${r.device_id}</td>
        <td>${statusBadge}</td>
        <td style="white-space:nowrap;font-size:11px">${ts}</td>
      </tr>`;
    }).join("");

  } catch (e) { /* silent */ }
}

// ─────────────────────────────────────────────────────────────
//  Export — Feature 6
// ─────────────────────────────────────────────────────────────
function exportCSV(type) {
  const urls = {
    attack_logs:  "/api/export/attack_logs",
    sensor_data:  "/api/export/sensor_data",
  };
  const url = urls[type];
  if (!url) return;

  // Visual feedback on the button
  const btn = event.currentTarget;
  const originalHTML = btn.innerHTML;
  btn.innerHTML = btn.innerHTML.replace(
    /<span class="btn-export-title">.*?<\/span>/,
    '<span class="btn-export-title"><i class="fas fa-spinner fa-spin"></i> Preparing…</span>'
  );
  btn.disabled = true;

  // Trigger download via invisible anchor
  const a = document.createElement("a");
  a.href     = url;
  a.download = type === "attack_logs" ? "attack_logs.csv" : "sensor_data.csv";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);

  // Restore button after a short delay
  setTimeout(() => {
    btn.innerHTML = originalHTML;
    btn.disabled  = false;
  }, 2000);
}