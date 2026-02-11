from __future__ import annotations

import os
import pickle

import pandas as pd

from src.neural_network.model import ModelConfig, build_mlp, save_untrained_model


def main() -> None:
    # Load feature column list from preprocessing params (so input size is correct)
    with open("config/preprocessing_params.pkl", "rb") as f:
        params = pickle.load(f)

    feature_cols = params["feature_columns"]
    n_features = len(feature_cols)

    cfg = ModelConfig(n_features=n_features, n_classes=3)
    model = build_mlp(cfg)

    out_path = "models/untrained_model.h5"
    save_untrained_model(model, out_path)

    print(f"[OK] Saved untrained model to: {out_path}")
    print(f"n_features = {n_features} | feature_cols = {feature_cols}")


if __name__ == "__main__":
    main()
