from __future__ import annotations

import os
from dataclasses import dataclass

import tensorflow as tf


@dataclass
class ModelConfig:
    n_features: int
    n_classes: int = 3
    hidden1: int = 64
    hidden2: int = 32
    hidden3: int = 16 
    dropout: float = 0.20
    learning_rate: float = 1e-3


def build_mlp(cfg: ModelConfig) -> tf.keras.Model:
    """
    Deep Learning model (MLP / DNN) for multi-class classification (3 classes).
    """
    inputs = tf.keras.Input(shape=(cfg.n_features,), name="features")

    x = tf.keras.layers.Dense(cfg.hidden1, activation="relu", name="dense_1")(inputs)
    x = tf.keras.layers.Dropout(cfg.dropout, name="dropout_1")(x)

    x = tf.keras.layers.Dense(cfg.hidden2, activation="relu", name="dense_2")(x)
    x = tf.keras.layers.Dropout(cfg.dropout, name="dropout_2")(x)

    x = tf.keras.layers.Dense(cfg.hidden3, activation="relu", name="dense_3")(x)

    outputs = tf.keras.layers.Dense(cfg.n_classes, activation="softmax", name="class_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="predictive_maintenance_mlp")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_untrained_model(model: tf.keras.Model, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model.save(out_path)


if __name__ == "__main__":
    # Small self-test build (doesn't train)
    cfg = ModelConfig(n_features=9, n_classes=3)
    m = build_mlp(cfg)
    m.summary()
