"""
utils/email_service.py
=======================
Email notification service for the Energy Theft FDIA Detection System.

Sends an HTML + plain-text alert email via Gmail SMTP (TLS, port 587)
whenever a meter is blocked after a confirmed theft detection.

Configuration — set these environment variables before starting the app:
    export EMAIL_SENDER="your-system-account@gmail.com"
    export EMAIL_PASSWORD="your-gmail-app-password"
    export EMAIL_RECIPIENT="recipient@example.com"   # optional override

Gmail App Password setup (required — Gmail blocks plain passwords):
    1. Enable 2-Step Verification on the sender account.
    2. Go to Google Account → Security → App Passwords.
    3. Create a new App Password (select "Mail" / "Other").
    4. Use the generated 16-character password as EMAIL_PASSWORD.

Usage:
    from utils.email_service import send_email_alert
    send_email_alert(meter_id="METER-03", confidence=0.947)

The function is fully exception-safe: any failure is logged to stdout
and to the system_logs table; it never raises an exception to the caller.
"""

import os
import smtplib
import traceback
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text      import MIMEText
import os

sender_email = os.getenv("EMAIL_SENDER")
sender_password = os.getenv("EMAIL_PASSWORD")
receiver_email = os.getenv("EMAIL_RECIPIENT")

# ──────────────────────────────────────────────────────────────
#  SMTP configuration  (sourced entirely from environment)
# ──────────────────────────────────────────────────────────────
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587                              # STARTTLS


def _get_config() -> dict:
    """
    Read SMTP credentials from environment variables.
    Returns a dict; values may be None if vars are unset.
    """
    return {
        "sender":    os.environ.get("EMAIL_SENDER"),
        "password":  os.environ.get("EMAIL_PASSWORD"),
        # Recipient defaults to sender if EMAIL_RECIPIENT is not set.
        # In a real deployment this would be looked up from a customer DB.
        "recipient": os.environ.get("EMAIL_RECIPIENT") or os.environ.get("EMAIL_SENDER"),
    }


# ──────────────────────────────────────────────────────────────
#  Email body builders
# ──────────────────────────────────────────────────────────────
def _build_plain_text(meter_id: str, confidence_pct: float, timestamp: str) -> str:
    return f"""\
ENERGY THEFT ALERT — Smart Grid FDIA Detection System
======================================================

Dear Electricity Consumer,

This is an automated security notification from the Smart Grid
Energy Theft Detection System.

Our AI-powered monitoring system has detected a False Data Injection
Attack (FDIA) on your smart meter and your electricity connection
has been temporarily suspended.

INCIDENT DETAILS
----------------
  Meter ID          : {meter_id}
  Detection Time    : {timestamp}
  Model Confidence  : {confidence_pct:.1f}%
  Status            : CONNECTION SUSPENDED

WHAT THIS MEANS
---------------
A False Data Injection Attack occurs when a smart meter reports
artificially low power consumption (energy theft). Our CNN-LSTM
detection model identified anomalous readings on your meter with
high confidence.

NEXT STEPS
----------
Your connection will remain suspended until our technical team
completes a physical inspection of your meter.

To resolve this matter, please contact our support team:
  • Phone : +91-XXXXXXXXXX
  • Email : support@smartgrid.example.com
  • Hours : Monday–Saturday, 9 AM – 6 PM

If you believe this alert was triggered in error, please call
our helpline immediately and quote your Meter ID: {meter_id}

---
This is an automated message. Do not reply to this email.
Smart Grid FDIA Detection System | Powered by CNN-LSTM + Explainable AI
"""


def _build_html(meter_id: str, confidence_pct: float, timestamp: str) -> str:
    return f"""\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <style>
    body      {{ font-family: Arial, sans-serif; background:#f4f4f4;
                 color:#222; margin:0; padding:0; }}
    .wrapper  {{ max-width:620px; margin:30px auto; background:#fff;
                 border-radius:8px; overflow:hidden;
                 box-shadow:0 2px 12px rgba(0,0,0,0.12); }}
    .header   {{ background:#b30000; padding:28px 32px; color:#fff; }}
    .header h1{{ margin:0; font-size:20px; letter-spacing:1px; }}
    .header p {{ margin:6px 0 0; font-size:13px; opacity:0.85; }}
    .body     {{ padding:28px 32px; }}
    .alert-box{{ background:#fff3f3; border-left:4px solid #b30000;
                 padding:14px 18px; border-radius:4px; margin-bottom:20px; }}
    .alert-box p{{ margin:4px 0; font-size:14px; }}
    table     {{ width:100%; border-collapse:collapse; margin:18px 0; }}
    th        {{ background:#f0f0f0; text-align:left; padding:9px 12px;
                 font-size:12px; color:#555; letter-spacing:0.5px; }}
    td        {{ padding:9px 12px; border-bottom:1px solid #eee;
                 font-size:14px; }}
    .badge    {{ display:inline-block; background:#b30000; color:#fff;
                 padding:3px 10px; border-radius:12px; font-size:12px;
                 font-weight:bold; letter-spacing:0.5px; }}
    .section-title{{ font-size:14px; font-weight:bold; color:#333;
                     margin:20px 0 8px; border-bottom:1px solid #eee;
                     padding-bottom:6px; }}
    .steps    {{ background:#f9f9f9; border-radius:4px; padding:14px 18px;
                 font-size:13px; line-height:1.7; }}
    .footer   {{ background:#f4f4f4; padding:16px 32px; font-size:11px;
                 color:#888; text-align:center; }}
  </style>
</head>
<body>
<div class="wrapper">

  <!-- Header -->
  <div class="header">
    <h1>⚡ ENERGY THEFT ALERT</h1>
    <p>Smart Grid FDIA Detection System — Automated Security Notification</p>
  </div>

  <!-- Body -->
  <div class="body">
    <p>Dear Electricity Consumer,</p>
    <p>
      Our AI-powered monitoring system has detected a
      <strong>False Data Injection Attack (FDIA)</strong> on your smart meter.
      As a result, your electricity connection has been
      <strong style="color:#b30000;">temporarily suspended</strong>.
    </p>

    <!-- Alert summary box -->
    <div class="alert-box">
      <p>🔴 <strong>Connection Status:</strong> SUSPENDED</p>
      <p>📋 <strong>Reason:</strong> Energy Theft (FDIA) Detected</p>
    </div>

    <!-- Incident details table -->
    <div class="section-title">INCIDENT DETAILS</div>
    <table>
      <tr><th>Field</th><th>Value</th></tr>
      <tr>
        <td>Meter ID</td>
        <td><strong>{meter_id}</strong></td>
      </tr>
      <tr>
        <td>Detection Time</td>
        <td>{timestamp}</td>
      </tr>
      <tr>
        <td>Model Confidence</td>
        <td><span class="badge">{confidence_pct:.1f}%</span></td>
      </tr>
      <tr>
        <td>Detection Method</td>
        <td>CNN-LSTM + Explainable AI (ROC-Optimised Threshold)</td>
      </tr>
      <tr>
        <td>Action Taken</td>
        <td style="color:#b30000;font-weight:bold;">Meter Blocked — Supply Suspended</td>
      </tr>
    </table>

    <!-- Explanation -->
    <div class="section-title">WHAT IS FDIA?</div>
    <p style="font-size:13px;color:#444;line-height:1.6;">
      A False Data Injection Attack occurs when a smart meter is tampered
      to report artificially low power consumption, resulting in underpayment
      for electricity. Our system detected that the reported power on meter
      <strong>{meter_id}</strong> was significantly lower than the actual
      consumption computed from voltage and current readings.
    </p>

    <!-- Next steps -->
    <div class="section-title">NEXT STEPS</div>
    <div class="steps">
      1. Your supply will remain suspended pending a physical inspection.<br/>
      2. Contact our support team to schedule an inspection.<br/>
      3. If you believe this is an error, call us immediately with your
         Meter ID: <strong>{meter_id}</strong>.<br/>
      4. Unauthorised meter tampering is a criminal offence under the
         Electricity Act.
    </div>

    <!-- Contact -->
    <div class="section-title">CONTACT SUPPORT</div>
    <p style="font-size:13px;">
      📞 Phone &nbsp;: <strong>+91-XXXXXXXXXX</strong><br/>
      📧 Email &nbsp;: <strong>support@smartgrid.example.com</strong><br/>
      🕐 Hours &nbsp;: Monday–Saturday, 9 AM – 6 PM
    </p>
  </div>

  <!-- Footer -->
  <div class="footer">
    This is an automated message generated by the Smart Grid FDIA Detection System.<br/>
    Powered by CNN-LSTM | MAMO-Optimised | Explainable AI<br/>
    Do not reply to this email.
  </div>

</div>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────
def send_email_alert(meter_id: str, confidence: float) -> bool:
    """
    Send an HTML + plain-text email alert when a meter is blocked
    after energy theft detection.

    Parameters
    ----------
    meter_id   : Smart meter identifier, e.g. "METER-03"
    confidence : Model output probability (0.0–1.0).
                 The function converts it to a percentage internally.

    Returns
    -------
    bool : True if the email was sent successfully, False otherwise.
           Callers may safely ignore the return value — this function
           never raises an exception.

    Environment variables required
    ------------------------------
    EMAIL_SENDER    : Gmail address used as the From / login address.
    EMAIL_PASSWORD  : Gmail App Password (not the account password).
    EMAIL_RECIPIENT : (Optional) Destination address.
                      Defaults to EMAIL_SENDER if not set.
    """
    # ── Lazy import to keep startup time fast ──
    try:
        from utils.database import insert_log
    except ImportError:
        insert_log = lambda msg, level="INFO": print(f"[{level}] {msg}")

    config = _get_config()

    # ── Guard: credentials must be set ──
    if not config["sender"] or not config["password"]:
        msg = (
            "[EMAIL] Skipped — EMAIL_SENDER or EMAIL_PASSWORD env vars not set. "
            "Set them to enable email alerts."
        )
        print(msg)
        try:
            insert_log(msg, level="WARN")
        except Exception:
            pass
        return False

    if not config["recipient"]:
        msg = "[EMAIL] Skipped — no recipient address could be determined."
        print(msg)
        try:
            insert_log(msg, level="WARN")
        except Exception:
            pass
        return False

    # ── Build message content ──
    timestamp      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    confidence_pct = confidence * 100 if confidence <= 1.0 else confidence

    subject   = f"[ACTION REQUIRED] Electricity Supply Suspended — Meter {meter_id}"
    plain_txt = _build_plain_text(meter_id, confidence_pct, timestamp)
    html_body = _build_html(meter_id, confidence_pct, timestamp)

    # ── Assemble MIME message ──
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"Smart Grid FDIA System <{config['sender']}>"
    msg["To"]      = config["recipient"]
    msg["X-Priority"] = "1"   # high priority flag

    # Attach plain-text first (fallback), then HTML (preferred)
    msg.attach(MIMEText(plain_txt, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html",  "utf-8"))

    # ── Send via Gmail SMTP with STARTTLS ──
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as server:
            server.ehlo()
            server.starttls()          # upgrade to encrypted connection
            server.ehlo()
            server.login(config["sender"], config["password"])
            server.sendmail(
                from_addr=config["sender"],
                to_addrs=[config["recipient"]],
                msg=msg.as_string()
            )

        success_msg = (
            f"[EMAIL] Alert sent for meter {meter_id} → {config['recipient']}"
        )
        print(success_msg)
        try:
            insert_log(success_msg, level="INFO")
        except Exception:
            pass
        return True

    except smtplib.SMTPAuthenticationError:
        err = (
            f"[EMAIL] Authentication failed for {config['sender']}. "
            "Check EMAIL_PASSWORD (must be a Gmail App Password, not account password)."
        )
        print(err)
        try:
            insert_log(err, level="WARN")
        except Exception:
            pass
        return False

    except smtplib.SMTPException as exc:
        err = f"[EMAIL] SMTP error for meter {meter_id}: {exc}"
        print(err)
        try:
            insert_log(err, level="WARN")
        except Exception:
            pass
        return False

    except OSError as exc:
        # Covers socket timeouts, DNS failures, connection refused, etc.
        err = f"[EMAIL] Network error for meter {meter_id}: {exc}"
        print(err)
        try:
            insert_log(err, level="WARN")
        except Exception:
            pass
        return False

    except Exception:
        # Catch-all: log the full traceback but never crash the caller
        err = (
            f"[EMAIL] Unexpected error for meter {meter_id}:\n"
            + traceback.format_exc()
        )
        print(err)
        try:
            insert_log(
                f"[EMAIL] Unexpected error for meter {meter_id} — see console.",
                level="WARN"
            )
        except Exception:
            pass
        return False
