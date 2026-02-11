from __future__ import annotations

import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


@dataclass
class TrainConfig:
    x_train_path: str = "data/train/X_train.csv"
    y_train_path: str = "data/train/y_train.csv"
    x_val_path: str = "data/validation/X_val.csv"
    y_val_path: str = "data/validation/y_val.csv"

    # ETAPA 5 (baseline) – folosim exact numele cerut în README
    out_model_path: str = "models/trained_model.h5"
    out_history_csv: str = "results/training_history.csv"

    # Baseline = minim 10 epoci, batch 8–32 (cerință)
    epochs: int = 10
    batch_size: int = 32
    seed: int = 42


def load_xy(x_path: str, y_path: str) -> tuple[np.ndarray, np.ndarray]:
    X = pd.read_csv(x_path).values.astype(np.float32)
    y = pd.read_csv(y_path)["label"].values.astype(np.int64)
    return X, y


def main() -> None:
    cfg = TrainConfig()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    tf.keras.utils.set_random_seed(cfg.seed)

    X_train, y_train = load_xy(cfg.x_train_path, cfg.y_train_path)
    X_val, y_val = load_xy(cfg.x_val_path, cfg.y_val_path)
    

    with open("config/preprocessing_params.pkl", "rb") as f:
        params = pickle.load(f)
    n_features = len(params["feature_columns"])

    from src.neural_network.model_baseline import ModelConfig, build_mlp

    # Baseline = arhitectura simplă, fără callbacks, fără class_weight
    model = build_mlp(ModelConfig(n_features=n_features, n_classes=3))

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}


    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-5),
    ]

    history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=cfg.epochs,
    batch_size=cfg.batch_size,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1,
)


    model.save(cfg.out_model_path)

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(cfg.out_history_csv, index=False)

    print(f"[OK] Baseline model saved: {cfg.out_model_path}")
    print(f"[OK] Baseline history saved: {cfg.out_history_csv}")
    print(f"Final val_accuracy: {hist_df['val_accuracy'].iloc[-1]:.4f}")


if __name__ == "__main__":
    main()
