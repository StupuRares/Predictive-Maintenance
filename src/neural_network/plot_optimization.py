from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt


EXPERIMENTS_CSV = "results/optimization_experiments.csv"
OUT_DIR = "docs/optimization"


def ensure_out_dir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)


def plot_metric_bar(df: pd.DataFrame, metric_col: str, title: str, out_name: str) -> None:
    # Sort by metric desc for readability
    df2 = df.sort_values(metric_col, ascending=False).copy()

    fig = plt.figure(figsize=(10, 4))
    plt.bar(df2["exp_name"].astype(str), df2[metric_col].astype(float))
    plt.title(title)
    plt.xlabel("Experiment")
    plt.ylabel(metric_col)
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, out_name), dpi=170)
    plt.close(fig)


def plot_learning_curves(history_csv: str, out_name: str) -> None:
    hist = pd.read_csv(history_csv)

    # Uneori coloanele pot lipsi, verificăm:
    has_acc = "accuracy" in hist.columns
    has_val_acc = "val_accuracy" in hist.columns
    has_loss = "loss" in hist.columns
    has_val_loss = "val_loss" in hist.columns

    fig = plt.figure(figsize=(10, 4.5))

    x = range(1, len(hist) + 1)

    # Accuracy curves (dacă există)
    if has_acc:
        plt.plot(x, hist["accuracy"].values, label="train_accuracy")
    if has_val_acc:
        plt.plot(x, hist["val_accuracy"].values, label="val_accuracy")

    # Loss curves (dacă există)
    if has_loss:
        plt.plot(x, hist["loss"].values, label="train_loss")
    if has_val_loss:
        plt.plot(x, hist["val_loss"].values, label="val_loss")

    plt.title("Learning curves (best model)")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend(ncol=2)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, out_name), dpi=170)
    plt.close(fig)


def main() -> None:
    ensure_out_dir()

    if not os.path.exists(EXPERIMENTS_CSV):
        raise FileNotFoundError(f"Nu găsesc {EXPERIMENTS_CSV}. Rulează întâi optimize/train.")

    df = pd.read_csv(EXPERIMENTS_CSV)

    # --- 1) accuracy per experiment
    if "val_accuracy" in df.columns:
        plot_metric_bar(
            df=df,
            metric_col="val_accuracy",
            title="Validation accuracy per experiment",
            out_name="accuracy_comparison.png",
        )
    else:
        print("[WARN] Lipseste coloana val_accuracy in optimization_experiments.csv")

    # --- 2) f1 per experiment
    f1_col = "val_f1_macro" if "val_f1_macro" in df.columns else None
    if f1_col:
        plot_metric_bar(
            df=df,
            metric_col=f1_col,
            title="Validation F1-macro per experiment",
            out_name="f1_comparison.png",
        )
    else:
        print("[WARN] Lipseste coloana val_f1_macro in optimization_experiments.csv")

    # --- 3) learning curves for best model (by F1 macro if possible, else by accuracy)
    best_row = None
    if f1_col:
        best_row = df.sort_values(f1_col, ascending=False).iloc[0]
    elif "val_accuracy" in df.columns:
        best_row = df.sort_values("val_accuracy", ascending=False).iloc[0]

    if best_row is None:
        print("[WARN] Nu pot determina best experiment. Nu generez learning_curves_best.png")
        return

    history_path = str(best_row.get("history_path", "")).strip()
    if not history_path or not os.path.exists(history_path):
        # fallback la history-ul standard (dacă există)
        fallback = "results/training_history_optimized.csv"
        if os.path.exists(fallback):
            history_path = fallback
        else:
            raise FileNotFoundError(
                f"Nu găsesc history pentru best experiment: '{best_row.get('exp_name')}'. "
                f"history_path='{best_row.get('history_path')}'."
            )

    plot_learning_curves(history_csv=history_path, out_name="learning_curves_best.png")

    print("[OK] Saved:")
    print(f" - {OUT_DIR}/accuracy_comparison.png")
    print(f" - {OUT_DIR}/f1_comparison.png")
    print(f" - {OUT_DIR}/learning_curves_best.png")
    print(f"[INFO] Best experiment: {best_row.get('exp_name')}")


if __name__ == "__main__":
    main()
