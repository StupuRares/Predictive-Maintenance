from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitScaleConfig:
    input_csv: str = "data/processed/features.csv"

    # Output dirs
    train_dir: str = "data/train"
    val_dir: str = "data/validation"
    test_dir: str = "data/test"
    config_dir: str = "config"

    # Split ratios
    test_size: float = 0.15
    val_size_from_remaining: float = 0.17647058823529413
    # Explanation:
    # We want 70/15/15.
    # First split off test=15%. Remaining=85%.
    # Then val should be 15% total => 15/85 = 0.176470588...

    random_state: int = 42

    # Columns not used for training
    drop_cols: Tuple[str, ...] = ("timestamp", "machine_id")

    # Target column
    target_col: str = "label"


def ensure_dirs(cfg: SplitScaleConfig) -> None:
    for d in [cfg.train_dir, cfg.val_dir, cfg.test_dir, cfg.config_dir]:
        os.makedirs(d, exist_ok=True)


def load_features(cfg: SplitScaleConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.input_csv)
    if cfg.target_col not in df.columns:
        raise ValueError(f"Missing target column '{cfg.target_col}' in {cfg.input_csv}")
    return df


def split_data(df: pd.DataFrame, cfg: SplitScaleConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns (train_df, val_df, test_df) with stratification by label.
    """
    # First: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=df[cfg.target_col],
    )

    # Second: train vs val from remaining
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=cfg.val_size_from_remaining,
        random_state=cfg.random_state,
        stratify=train_val_df[cfg.target_col],
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_xy(df: pd.DataFrame, cfg: SplitScaleConfig) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Drops non-feature columns and returns X, y, feature_columns.
    """
    y = df[cfg.target_col].astype(int)
    X = df.drop(columns=[cfg.target_col], errors="ignore").copy()

    # Drop id/time columns if present
    for c in cfg.drop_cols:
        if c in X.columns:
            X = X.drop(columns=[c])

    # Keep only numeric columns for safety
    X = X.select_dtypes(include=["number"]).copy()

    feature_cols = list(X.columns)
    if not feature_cols:
        raise ValueError("No numeric feature columns found after dropping non-features.")

    return X, y, feature_cols


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train.values)
    return scaler


def transform_with_scaler(scaler: StandardScaler, X: pd.DataFrame) -> pd.DataFrame:
    arr = scaler.transform(X.values)
    return pd.DataFrame(arr, columns=X.columns)


def save_xy(out_dir: str, X: pd.DataFrame, y: pd.Series, prefix: str) -> None:
    X_path = os.path.join(out_dir, f"X_{prefix}.csv")
    y_path = os.path.join(out_dir, f"y_{prefix}.csv")
    X.to_csv(X_path, index=False)
    y.to_frame("label").to_csv(y_path, index=False)


def label_distribution(y: pd.Series) -> dict:
    vc = y.value_counts().sort_index()
    total = int(vc.sum())
    return {int(k): {"count": int(v), "pct": (float(v) / total * 100.0 if total else 0.0)} for k, v in vc.items()}


def main() -> None:
    cfg = SplitScaleConfig()
    ensure_dirs(cfg)

    df = load_features(cfg)

    # Split
    train_df, val_df, test_df = split_data(df, cfg)

    # Build X/y
    X_train, y_train, feature_cols = make_xy(train_df, cfg)
    X_val, y_val, feature_cols_val = make_xy(val_df, cfg)
    X_test, y_test, feature_cols_test = make_xy(test_df, cfg)

    # Sanity: columns match
    if feature_cols != feature_cols_val or feature_cols != feature_cols_test:
        raise ValueError("Feature columns mismatch between splits. Check preprocessing.")

    # Fit scaler on TRAIN only, apply to all
    scaler = fit_scaler(X_train)

    X_train_s = transform_with_scaler(scaler, X_train)
    X_val_s = transform_with_scaler(scaler, X_val)
    X_test_s = transform_with_scaler(scaler, X_test)

    # Save splits
    save_xy(cfg.train_dir, X_train_s, y_train, "train")
    save_xy(cfg.val_dir, X_val_s, y_val, "val")
    save_xy(cfg.test_dir, X_test_s, y_test, "test")

    # Save preprocessing params (scaler + feature columns)
    params = {
        "scaler": scaler,
        "feature_columns": feature_cols,
        "drop_cols": cfg.drop_cols,
        "target_col": cfg.target_col,
    }
    with open(os.path.join(cfg.config_dir, "preprocessing_params.pkl"), "wb") as f:
        pickle.dump(params, f)

    # Save split info (handy for README / reproducibility)
    info = {
        "input_csv": cfg.input_csv,
        "random_state": cfg.random_state,
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "sizes": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "total_rows": int(len(df)),
        },
        "label_distribution": {
            "train": label_distribution(y_train),
            "validation": label_distribution(y_val),
            "test": label_distribution(y_test),
        },
        "feature_columns": feature_cols,
        "scaler": "StandardScaler(fit on train only)",
    }
    with open(os.path.join(cfg.config_dir, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    # Console summary
    print("[OK] Split + scaling completed.")
    print("Saved:")
    print(f"  {cfg.train_dir}/X_train.csv, {cfg.train_dir}/y_train.csv")
    print(f"  {cfg.val_dir}/X_val.csv, {cfg.val_dir}/y_val.csv")
    print(f"  {cfg.test_dir}/X_test.csv, {cfg.test_dir}/y_test.csv")
    print(f"  {cfg.config_dir}/preprocessing_params.pkl")
    print(f"  {cfg.config_dir}/split_info.json")
    print("\nLabel distribution (train):", info["label_distribution"]["train"])
    print("Num features:", len(feature_cols))


if __name__ == "__main__":
    main()
