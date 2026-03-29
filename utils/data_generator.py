"""
utils/data_generator.py
========================
Synthetic Smart Grid Dataset Generator
Scope: Energy Theft FDIA — Consumption REDUCTION attacks only.

Attack types (all reduce reported power below actual):
  1. sudden_reduction   : Power drops 50–80 % in one step
  2. proportional_scale : All values scaled down by 0.4–0.7 factor
  3. correlation_break  : Power reported ≠ Voltage × Current
  4. gradual_stealth    : Power drifts down slowly over many samples

Removed: voltage_spike, voltage_drop, freq_deviation,
         current_manipulation, power_falsification (upward)

Added derived feature:
  power_error = abs(reported_power - voltage × current)
  In normal readings this is ~0–60 W (measurement noise).
  In theft attacks it rises to hundreds or thousands of watts.

Label: 0 = Normal, 1 = Energy Theft FDIA
"""

import numpy as np
import pandas as pd
import os


def generate_smart_grid_dataset(
        n_samples=5000,
        attack_ratio=0.30,
        save_path="dataset/smart_grid_data.csv"):
    """
    Generate synthetic smart grid data with energy-theft FDIA injection.

    Returns DataFrame with columns:
        timestamp, voltage, current, power, frequency, power_error, label
    """
    np.random.seed(42)

    timestamps = pd.date_range(start="2024-01-01", periods=n_samples, freq="1s")

    # ── Normal nominal values with realistic Gaussian noise ──
    voltage   = np.random.normal(loc=230.0, scale=2.5,  size=n_samples)
    current   = np.random.normal(loc=15.0,  scale=1.2,  size=n_samples)
    frequency = np.random.normal(loc=50.0,  scale=0.05, size=n_samples)
    # True power = V × I + small measurement noise
    true_power = voltage * current + np.random.normal(0, 30, n_samples)
    power      = true_power.copy()   # reported power — tampered for attack samples

    labels = np.zeros(n_samples, dtype=int)

    # ── Inject energy-theft FDIA (consumption REDUCTION only) ──
    n_attacks     = int(n_samples * attack_ratio)
    attack_indices = np.random.choice(n_samples, n_attacks, replace=False)

    # Track which indices get the gradual-stealth treatment (needs a window)
    gradual_used = set()

    for idx in attack_indices:
        # Distribute attack types with realistic proportions
        attack_type = np.random.choice(
            ["sudden_reduction", "proportional_scale",
             "correlation_break", "gradual_stealth"],
            p=[0.30, 0.35, 0.20, 0.15]
        )

        if attack_type == "sudden_reduction":
            # Reporter under-counts power by 50–80 %
            reduction = np.random.uniform(0.50, 0.80)
            power[idx] = power[idx] * (1.0 - reduction)

        elif attack_type == "proportional_scale":
            # All meter readings scaled down (0.4–0.7× actual)
            scale = np.random.uniform(0.40, 0.70)
            voltage[idx]  *= scale
            current[idx]  *= scale
            power[idx]     = power[idx] * scale

        elif attack_type == "correlation_break":
            # Voltage and current look normal; reported power is far below V×I
            # Attacker tampers only the power register
            power[idx] = power[idx] * np.random.uniform(0.30, 0.55)
            # Voltage and current are NOT changed → power_error will be large

        elif attack_type == "gradual_stealth":
            # Slow drift: power under-reported over a 5-step window
            # Apply the reduction to this index and the 4 preceding ones
            start = max(0, idx - 4)
            for j in range(start, idx + 1):
                step_reduction = 0.05 * (j - start + 1)   # 5 % … 25 % drift
                power[j] = power[j] * (1.0 - step_reduction)
                gradual_used.add(j)

        labels[idx] = 1

    # Mark gradual-stealth indices as attacks too
    for idx in gradual_used:
        labels[idx] = 1

    # ── Derived feature: power_error ──
    # For honest readings:  |power - V×I| ≈ 0–60 W  (noise only)
    # For correlation_break attacks: hundreds to thousands of W
    # For reduction attacks: moderate error (proportional to reduction size)
    power_error = np.abs(power - voltage * current)

    df = pd.DataFrame({
        "timestamp":   timestamps,
        "voltage":     np.round(voltage,     3),
        "current":     np.round(current,     3),
        "power":       np.round(power,       3),
        "frequency":   np.round(frequency,   4),
        "power_error": np.round(power_error, 3),
        "label":       labels
    })

    # Summary
    n_total_attacks = int(labels.sum())
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[DataGen] Saved → {save_path}")
    print(f"[DataGen] Samples: {n_samples}  |  Theft attacks: {n_total_attacks}"
          f"  ({100*n_total_attacks/n_samples:.1f}%)")
    return df


if __name__ == "__main__":
    generate_smart_grid_dataset()