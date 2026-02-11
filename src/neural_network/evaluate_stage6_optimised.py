from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # Fișiere
    model_path = "models/trained_model_optimized.h5"
    x_test_path = "data/test/X_test.csv"
    y_test_path = "data/test/y_test.csv"

    out_json = "results/test_metrics_optimised.json"

    # Încărcare date
    X_test = pd.read_csv(x_test_path).values.astype(np.float32)
    y_test = pd.read_csv(y_test_path)["label"].values.astype(np.int64)

    # Încărcare model
    model = tf.keras.models.load_model(model_path)

    # Predicții
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    # Metrici
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    metrics = {
        "test_accuracy_o": acc,
        "test_f1_macro_o": f1,
        "test_precision_macro_o": prec,
        "test_recall_macro_o": rec,
        "model_path": model_path,
        "notes": "Stage 5 baseline model evaluation"
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Test Results ===")
    print("Accuracy_o:", acc)
    print("F1 macro_o:", f1)
    print("Precision_o:", prec)
    print("Recall_o:", rec)
    print("\nSaved to:", out_json)


if __name__ == "__main__":
    main()
