from __future__ import annotations

import argparse
import os
import pickle
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

@dataclass
class TrainConfig:
    x_train_path: str = "data/train/X_train.csv"
    y_train_path: str = "data/train/y_train.csv"
    x_val_path: str = "data/validation/X_val.csv"
    y_val_path: str = "data/validation/y_val.csv"

    out_model_path: str = "models/trained_model_optimized.h5"
    out_history_csv: str = "results/training_history_optimized.csv"
    out_experiments_csv: str = "results/optimization_experiments.csv"
   
    seed: int = 42


def load_xy(x_path: str, y_path: str) -> tuple[np.ndarray, np.ndarray]:
    X = pd.read_csv(x_path).values.astype(np.float32)
    y = pd.read_csv(y_path)["label"].values.astype(np.int64)
    return X, y


def run_experiment(
    exp_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    dropout: float,
    h1: int,
    h2: int,
    h3: int,
    use_class_weight: bool,
    use_callbacks: bool,
    out_model_path: str,
    out_history_csv: str,
    append_csv_path: str,
) -> dict:
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    tf.keras.utils.set_random_seed(42)

    X_train, y_train = load_xy("data/train/X_train.csv", "data/train/y_train.csv")
    X_val, y_val = load_xy("data/validation/X_val.csv", "data/validation/y_val.csv")

    # input size
    with open("config/preprocessing_params.pkl", "rb") as f:
        params = pickle.load(f)
    n_features = len(params["feature_columns"])

    from src.neural_network.model import ModelConfig, build_mlp

    model = build_mlp(
        ModelConfig(
            n_features=n_features,
            n_classes=3,
            hidden1=h1,
            hidden2=h2,
            hidden3=h3,
            dropout=dropout,
            learning_rate=lr,
        )
    )

    class_weight = None
    if use_class_weight:
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    callbacks = []
    if use_callbacks:
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-5),
        ]

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )
    train_time_s = time.time() - t0

    # save history + model
    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(out_history_csv, index=False)
    model.save(out_model_path)

    # validation metrics (for experiment table)
    probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    val_acc = float(accuracy_score(y_val, y_pred))
    val_f1 = float(f1_score(y_val, y_pred, average="macro"))

    row = {
        "exp_name": exp_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "dropout": dropout,
        "h1": h1, "h2": h2, "h3": h3,
        "class_weight": int(use_class_weight),
        "callbacks": int(use_callbacks),
        "val_accuracy": val_acc,
        "val_f1_macro": val_f1,
        "train_time_sec": float(train_time_s),
        "model_path": out_model_path,
        "history_path": out_history_csv,
    }

    # append to results/optimization_experiments.csv
    df_row = pd.DataFrame([row])
    if os.path.exists(append_csv_path):
        df_old = pd.read_csv(append_csv_path)
        df_new = pd.concat([df_old, df_row], ignore_index=True)
        df_new.to_csv(append_csv_path, index=False)
    else:
        df_row.to_csv(append_csv_path, index=False)

    print(f"[OK] Saved model: {out_model_path}")
    print(f"[OK] Saved history: {out_history_csv}")
    print(f"[OK] Appended experiment row: {append_csv_path}")
    print(f"[VAL] accuracy={val_acc:.4f}  f1_macro={val_f1:.4f}  time={train_time_s:.1f}s")

    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="optimized", help="Experiment name (used in filenames/table).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--h1", type=int, default=64)
    p.add_argument("--h2", type=int, default=32)
    p.add_argument("--h3", type=int, default=16)
    p.add_argument("--no_class_weight", action="store_true")
    p.add_argument("--no_callbacks", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    exp_name = args.name
    out_model = f"models/exp_{exp_name}.h5" if exp_name != "optimized" else "models/optimized_model.h5"
    out_hist = f"results/history_{exp_name}.csv" if exp_name != "optimized" else "results/training_history_optimized.csv"

    run_experiment(
        exp_name=exp_name,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        dropout=args.dropout,
        h1=args.h1, h2=args.h2, h3=args.h3,
        use_class_weight=not args.no_class_weight,
        use_callbacks=not args.no_callbacks,
        out_model_path=out_model,
        out_history_csv=out_hist,
        append_csv_path="results/optimization_experiments.csv",
    )


if __name__ == "__main__":
    main()
