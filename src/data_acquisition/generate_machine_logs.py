# src/data_acquisition/generate_machine_logs.py
# Generate RAW industrial-like sensor logs (original dataset) for Predictive Maintenance.
#
# Output:
#   data/generated/machine_logs.csv
#
# One row = one sensor reading for one machine at one timestamp.
#
# This script creates realistic behavior:
# - RPM mostly stable (controlled), with small noise
# - Temperature/vibration/load vary with operation + degrade with "health"
# - Occasional spikes/outliers (sensor noise / transient events)
#
# Next steps (later):
# - Build time-window features from this RAW log
# - Create 3-class labels (NORMAL/WARNING/FAILURE_SOON) in processed dataset

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd


@dataclass
class GenConfig:
    n_machines: int = 10
    days: int = 30
    sample_minutes: int = 5

    # Base operating ranges (industrial-ish)
    base_rpm: int = 1500
    rpm_noise_std: float = 8.0

    base_temp_C: float = 62.0
    temp_noise_std: float = 0.35

    base_vib_mm_s: float = 0.22
    vib_noise_std: float = 0.03

    base_load_pct: float = 55.0
    load_noise_std: float = 4.5

    # Degradation dynamics
    # health in [0..1], where 0 = healthy, 1 = very degraded
    # drift_per_day controls how fast health increases on average
    drift_per_day_mean: float = 0.010
    drift_per_day_std: float = 0.004

    # How degradation affects signals (tunable)
    temp_health_gain: float = 28.0          # temp increases up to ~ +28C at full degradation
    vib_health_gain: float = 1.10           # vib increases up to ~ +1.10 mm/s at full degradation
    load_health_gain: float = 10.0          # load increases slightly with degradation (inefficiency)

    # Transient spikes (sensor or mechanical transient)
    spike_prob_per_sample: float = 0.0025   # per machine per timestamp
    spike_temp_add: float = 8.0
    spike_vib_add: float = 0.35

    # Random seed for reproducibility
    seed: int = 42


def ensure_dirs() -> None:
    os.makedirs("data/generated", exist_ok=True)


def machine_ids(n: int) -> List[str]:
    return [f"M{idx:02d}" for idx in range(1, n + 1)]


def generate_logs(cfg: GenConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    start_time = datetime(2025, 3, 1, 8, 0, 0)  # arbitrary fixed start
    step = timedelta(minutes=cfg.sample_minutes)
    n_steps = int((cfg.days * 24 * 60) / cfg.sample_minutes)

    ids = machine_ids(cfg.n_machines)

    rows = []

    # Per-machine latent state
    # - health drifts upward slowly (wear), with slight day-to-day variation
    # - hours_total increases
    machine_health = {mid: float(rng.uniform(0.0, 0.20)) for mid in ids}  # start mostly healthy
    machine_hours = {mid: int(rng.integers(200, 2500)) for mid in ids}    # different ages

    # Per-machine drift rate
    # Convert drift per day -> per sample
    drift_per_day = {
        mid: max(0.002, float(rng.normal(cfg.drift_per_day_mean, cfg.drift_per_day_std)))
        for mid in ids
    }
    drift_per_sample = {
        mid: drift_per_day[mid] / (24 * 60 / cfg.sample_minutes)
        for mid in ids
    }

    # Optional: some machines degrade faster (introduces variety)
    fast_degraders = set(rng.choice(ids, size=max(1, cfg.n_machines // 5), replace=False).tolist())

    t = start_time
    for _ in range(n_steps):
        for mid in ids:
            # Update machine hours (continuous operation, but allow slight pauses)
            # About 90-100% duty cycle
            if rng.random() < 0.95:
                machine_hours[mid] += cfg.sample_minutes / 60.0

            # Update health
            extra = 1.6 if mid in fast_degraders else 1.0
            machine_health[mid] = float(np.clip(
                machine_health[mid] + extra * drift_per_sample[mid] + rng.normal(0, drift_per_sample[mid] * 0.25),
                0.0, 1.0
            ))

            h = machine_health[mid]

            # Load: varies with operation schedule (slow daily wave) + noise + slight health effect
            # Use time-of-day sinusoidal variation (two shifts)
            day_frac = ((t.hour * 60 + t.minute) / (24 * 60))
            load_wave = 8.0 * np.sin(2 * np.pi * day_frac) + 4.0 * np.sin(4 * np.pi * day_frac)
            load = cfg.base_load_pct + load_wave + cfg.load_health_gain * (h ** 1.2) + rng.normal(0, cfg.load_noise_std)
            load = float(np.clip(load, 5.0, 100.0))

            # RPM: controlled, mostly stable; slight influence of load, but small
            rpm = cfg.base_rpm + 0.12 * (load - cfg.base_load_pct) + rng.normal(0, cfg.rpm_noise_std)
            rpm = float(np.clip(rpm, 1350.0, 1650.0))

            # Temperature: increases with load + health + noise
            temp = (
                cfg.base_temp_C
                + 0.22 * (load - cfg.base_load_pct)     # load effect
                + cfg.temp_health_gain * (h ** 1.4)     # wear effect
                + rng.normal(0, cfg.temp_noise_std)
            )

            # Vibration: increases strongly with health + slightly with load + noise
            vib = (
                cfg.base_vib_mm_s
                + 0.003 * (load - cfg.base_load_pct)
                + cfg.vib_health_gain * (h ** 2.2)
                + rng.normal(0, cfg.vib_noise_std)
            )

            # Occasional spikes (transient shock, sensor glitch)
            if rng.random() < cfg.spike_prob_per_sample:
                temp += cfg.spike_temp_add * float(rng.uniform(0.6, 1.4))
                vib += cfg.spike_vib_add * float(rng.uniform(0.7, 1.6))

            # Clip to plausible ranges
            temp = float(np.clip(temp, 10.0, 140.0))
            vib = float(np.clip(vib, 0.01, 5.0))

            rows.append({
                "timestamp": t.strftime("%Y-%m-%d %H:%M:%S"),
                "machine_id": mid,
                "temp_C": round(temp, 3),
                "vibration_mm_s": round(vib, 4),
                "load_pct": round(load, 2),
                "rpm": round(rpm, 1),
                "hours_total": round(float(machine_hours[mid]), 2),
                # keep health as hidden debug signal; you can drop it later if you want
                "health_latent": round(h, 5),
            })

        t += step

    df = pd.DataFrame(rows)
    return df


def main() -> None:
    cfg = GenConfig(
        n_machines=10,
        days=30,
        sample_minutes=5,
        seed=42
    )

    ensure_dirs()
    df = generate_logs(cfg)

    out_path = "data/generated/machine_logs.csv"
    df.to_csv(out_path, index=False)

    print(f"[OK] Generated RAW logs: {out_path}")
    print(f"Rows: {len(df):,} | Machines: {cfg.n_machines} | Days: {cfg.days} | Sampling: {cfg.sample_minutes} min")
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
