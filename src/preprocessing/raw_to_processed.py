from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class PreprocessConfig:
    input_csv: str = "data/generated/machine_logs.csv"
    output_csv: str = "data/processed/features.csv"

    # Time-window settings
    window_size: int = 12          # 12 samples * 5 min = ~1 hour (if sampling is 5 minutes)
    min_periods: int = 12          # require full window for stable features

    # Basic validity ranges (industrial plausible)
    temp_min: float = 0.0
    temp_max: float = 150.0
    vib_min: float = 0.0
    vib_max: float = 10.0
    load_min: float = 0.0
    load_max: float = 100.0
    rpm_min: float = 500.0
    rpm_max: float = 4000.0

    # Label thresholds (3 classes)
    # 0 = NORMAL, 1 = WARNING, 2 = FAILURE_SOON
    normal_vib_max: float = 0.45
    warning_vib_max: float = 0.80

    normal_temp_max: float = 75.0
    warning_temp_max: float = 90.0

    # Trend boost: if temperature trend is high, increase class by 1 (max 2)
    temp_trend_boost_threshold: float = 0.12   # degC per sample (~0.6°C per 5 samples) - tuneable


def ensure_dirs() -> None:
    os.makedirs("data/processed", exist_ok=True)


def clean_raw(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    # Parse timestamp if present
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Drop rows with missing critical fields
    required = ["machine_id", "temp_C", "vibration_mm_s", "load_pct", "rpm", "hours_total"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"RAW is missing required columns: {missing}")

    df = df.dropna(subset=required)

    # Basic range filtering (keep it simple)
    df = df[
        (df["temp_C"].between(cfg.temp_min, cfg.temp_max)) &
        (df["vibration_mm_s"].between(cfg.vib_min, cfg.vib_max)) &
        (df["load_pct"].between(cfg.load_min, cfg.load_max)) &
        (df["rpm"].between(cfg.rpm_min, cfg.rpm_max))
    ].copy()

    # Keep only useful columns (health_latent is debug; we drop it for realism)
    keep_cols = ["timestamp", "machine_id", "temp_C", "vibration_mm_s", "load_pct", "rpm", "hours_total"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    # Sort for rolling windows
    sort_cols = ["machine_id"]
    if "timestamp" in df.columns:
        sort_cols.append("timestamp")
    df = df.sort_values(sort_cols).reset_index(drop=True)

    return df


def rolling_trend(series: pd.Series) -> float:
    """
    Compute a simple linear trend (slope) across the window.
    Uses least squares slope for y vs index [0..n-1].
    Returns slope per sample.
    """
    y = series.to_numpy(dtype=float)
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        return 0.0
    slope = np.sum((x - x_mean) * (y - y_mean)) / denom
    return float(slope)


def build_features(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """
    Build time-window features per machine using rolling windows.
    Output rows correspond to each timestamp (after window is full),
    with features computed over the last `window_size` rows.
    """
    g = df.groupby("machine_id", group_keys=False)

    # Rolling features
    temp_mean = g["temp_C"].rolling(cfg.window_size, min_periods=cfg.min_periods).mean().reset_index(level=0, drop=True)
    temp_max  = g["temp_C"].rolling(cfg.window_size, min_periods=cfg.min_periods).max().reset_index(level=0, drop=True)

    vib_mean  = g["vibration_mm_s"].rolling(cfg.window_size, min_periods=cfg.min_periods).mean().reset_index(level=0, drop=True)
    vib_max   = g["vibration_mm_s"].rolling(cfg.window_size, min_periods=cfg.min_periods).max().reset_index(level=0, drop=True)
    vib_std   = g["vibration_mm_s"].rolling(cfg.window_size, min_periods=cfg.min_periods).std(ddof=0).reset_index(level=0, drop=True)

    load_mean = g["load_pct"].rolling(cfg.window_size, min_periods=cfg.min_periods).mean().reset_index(level=0, drop=True)
    rpm_mean  = g["rpm"].rolling(cfg.window_size, min_periods=cfg.min_periods).mean().reset_index(level=0, drop=True)

    # "Last known" hours_total in the window (use rolling apply with last value)
    hours_last = g["hours_total"].rolling(cfg.window_size, min_periods=cfg.min_periods).apply(lambda x: x.iloc[-1], raw=False).reset_index(level=0, drop=True)

    # Trend feature (computed by rolling apply)
    temp_trend = g["temp_C"].rolling(cfg.window_size, min_periods=cfg.min_periods).apply(rolling_trend, raw=False).reset_index(level=0, drop=True)

    feats = pd.DataFrame({
        "machine_id": df["machine_id"].values,
        "timestamp": df["timestamp"].values if "timestamp" in df.columns else pd.NaT,

        "temp_mean": temp_mean,
        "temp_max": temp_max,
        "temp_trend": temp_trend,

        "vib_mean": vib_mean,
        "vib_max": vib_max,
        "vib_std": vib_std,

        "load_mean": load_mean,
        "rpm_mean": rpm_mean,

        "hours_total": hours_last,
    })

    # Drop rows where window isn't complete (NaNs)
    feats = feats.dropna().reset_index(drop=True)
    return feats


def assign_label(row: pd.Series, cfg: PreprocessConfig) -> int:
    """
    3-class labeling based on max temperature and max vibration in the window.
    Optional trend boost: if temperature trend is high, increase risk by 1 (cap at 2).
    """
    vib_max = float(row["vib_max"])
    temp_max = float(row["temp_max"])
    temp_trend = float(row["temp_trend"])

    # Base class by thresholds
    if (vib_max < cfg.normal_vib_max) and (temp_max < cfg.normal_temp_max):
        label = 0
    elif (vib_max < cfg.warning_vib_max) and (temp_max < cfg.warning_temp_max):
        label = 1
    else:
        label = 2

    # Trend boost (upgrade): increasing temperature trend indicates worsening condition
    if temp_trend >= cfg.temp_trend_boost_threshold:
        label = min(2, label + 1)

    return int(label)


def add_labels(features: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    features = features.copy()
    features["label"] = features.apply(lambda r: assign_label(r, cfg), axis=1)
    return features


def finalize(features_labeled: pd.DataFrame) -> pd.DataFrame:
    """
    Return final PROCESSED dataset ready for ML/DL:
    - drop machine_id/timestamp (optional for training)
    - keep them in file for analysis; training scripts can drop them later if needed
    """
    # We'll keep machine_id + timestamp for analysis/EDA; model training can drop them.
    # That helps you in Etapa 3 (graphs by machine/time).
    return features_labeled


def main() -> None:
    cfg = PreprocessConfig()

    ensure_dirs()

    df_raw = pd.read_csv(cfg.input_csv)
    df_clean = clean_raw(df_raw, cfg)

    df_feat = build_features(df_clean, cfg)
    df_labeled = add_labels(df_feat, cfg)
    df_out = finalize(df_labeled)

    df_out.to_csv(cfg.output_csv, index=False)

    # Helpful console summary
    counts = df_out["label"].value_counts().sort_index()
    total = int(df_out.shape[0])

    print(f"[OK] PROCESSED features written: {cfg.output_csv}")
    print(f"Rows: {total:,} | window_size={cfg.window_size} | min_periods={cfg.min_periods}")
    print("Label distribution (0=NORMAL, 1=WARNING, 2=FAILURE_SOON):")
    for k in [0, 1, 2]:
        n = int(counts.get(k, 0))
        pct = (n / total * 100.0) if total else 0.0
        print(f"  {k}: {n:,} ({pct:.1f}%)")

    print("Columns:", list(df_out.columns))


if __name__ == "__main__":
    main()
