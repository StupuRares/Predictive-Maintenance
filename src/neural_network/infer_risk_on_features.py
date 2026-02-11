from __future__ import annotations

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from src.neural_network.risk_utils import RiskConfig, compute_risk_score, recommend_action, compute_trend_slope, trend_alert


def main() -> None:
    # Inputs
    features_path = "data/processed/features.csv"
    model_path = "models/trained_model.h5"
    prep_path = "config/preprocessing_params.pkl"
    out_path = "results/risk_timeline.csv"

    os.makedirs("results", exist_ok=True)

    # Load processed features (has timestamp + machine_id + features + label)
    df = pd.read_csv(features_path)
    if "timestamp" not in df.columns or "machine_id" not in df.columns:
        raise ValueError("features.csv trebuie să conțină timestamp și machine_id (le-am păstrat intenționat).")

    # Load preprocessing params to get feature column order
    with open(prep_path, "rb") as f:
        params = pickle.load(f)
    feature_cols = params["feature_columns"]
    scaler = params["scaler"]

    # Build X in correct order, scale with saved scaler
    X = df[feature_cols].values.astype(np.float32)
    Xs = scaler.transform(X).astype(np.float32)

    # Load trained model
    model = tf.keras.models.load_model(model_path)

    # Predict probabilities
    probs = model.predict(Xs, verbose=0)  # shape (N, 3)

    # Compute risk score
    rcfg = RiskConfig()
    risk = compute_risk_score(probs, rcfg)

    # Build output base
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["timestamp"], errors="coerce"),
        "machine_id": df["machine_id"].astype(str),
        "p_normal": probs[:, 0],
        "p_warning": probs[:, 1],
        "p_failure": probs[:, 2],
        "risk_score": risk,
    })

    # Per-machine trend + action + alert
    out = out.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    actions = []
    alerts = []
    slopes_all = np.full(len(out), np.nan, dtype=float)

    for mid, idx in out.groupby("machine_id").groups.items():
        idx = np.array(list(idx), dtype=int)
        rs = out.loc[idx, "risk_score"].values.astype(float)

        slopes = compute_trend_slope(rs, window=rcfg.trend_window)
        slopes_all[idx] = slopes

        for i in range(len(idx)):
            r = float(rs[i])
            s = float(slopes[i]) if not np.isnan(slopes[i]) else np.nan
            actions.append((idx[i], recommend_action(r, rcfg)))
            alerts.append((idx[i], trend_alert(r, s, rcfg)))

    out["risk_slope"] = slopes_all

    # place action/alert back in correct order
    action_col = np.empty(len(out), dtype=object)
    alert_col = np.empty(len(out), dtype=object)
    for i, a in actions:
        action_col[i] = a
    for i, al in alerts:
        alert_col[i] = al

    out["recommended_action"] = action_col
    out["trend_alert"] = alert_col

    out.to_csv(out_path, index=False)

    print(f"[OK] Risk timeline saved: {out_path}")
    print("Columns:", list(out.columns))
    print("\nExample rows:")
    print(out.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
