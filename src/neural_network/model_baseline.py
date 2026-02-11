from __future__ import annotations
from dataclasses import dataclass
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


@dataclass
class ModelConfig:
    n_features: int
    n_classes: int
    learning_rate: float = 1e-3


def build_mlp(cfg: ModelConfig) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(cfg.n_features,)),

        # MODEL SIMPLU (baseline)
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(cfg.n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
