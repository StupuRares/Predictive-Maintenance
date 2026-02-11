from __future__ import annotations

import json
import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)


def main() -> None:
    os.makedirs("results", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    model_path = "models/trained_model_optimized.h5"
    X_test = pd.read_csv("data/test/X_test.csv").values.astype(np.float32)
    y_test = pd.read_csv("data/test/y_test.csv")["label"].values.astype(np.int64)

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    metrics = {
        "model_path": model_path,
        "test_accuracy": acc,
        "test_f1_macro": f1,
        "test_precision_macro": prec,
        "test_recall_macro": rec,
    }
    with open("results/final_metrics_stage6.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    fig = plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (optimized)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1, 2], ["0", "1", "2"])
    plt.yticks([0, 1, 2], ["0", "1", "2"])
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig("docs/confusion_matrix_optimized.png", dpi=160)
    plt.close(fig)

    # top 5 wrong (highest confidence but wrong)
    wrong_idx = np.where(y_pred != y_test)[0]
    if len(wrong_idx) > 0:
        wrong_sorted = wrong_idx[np.argsort(-conf[wrong_idx])]
        top = wrong_sorted[:5]

        # Optional: inverse scale to more readable values
        inv_df = None
        try:
            with open("config/preprocessing_params.pkl", "rb") as f:
                params = pickle.load(f)
            scaler = params.get("scaler", None)
            cols = params.get("feature_columns", None)
            if scaler is not None and cols is not None:
                X_inv = scaler.inverse_transform(X_test[top])
                inv_df = pd.DataFrame(X_inv, columns=cols)
        except Exception:
            inv_df = None

        rows = []
        for k, idx in enumerate(top, start=1):
            row = {
                "rank": k,
                "sample_index": int(idx),
                "y_true": int(y_test[idx]),
                "y_pred": int(y_pred[idx]),
                "confidence": float(conf[idx]),
            }
            rows.append(row)

        df_err = pd.DataFrame(rows)
        df_err.to_csv("results/top5_errors_stage6.csv", index=False)

        # save readable features if inverse worked
        if inv_df is not None:
            inv_df.insert(0, "sample_index", [int(i) for i in top])
            inv_df.to_csv("results/top5_errors_features_stage6.csv", index=False)

    print("[OK] Saved metrics: results/final_metrics_stage6.json")
    print("[OK] Saved CM: docs/confusion_matrix_optimized.png")
    print("[OK] Saved top errors: results/top5_errors_stage6.csv")


if __name__ == "__main__":
    main()
