from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt


HISTORY_CSV = "results/training_history_optimized.csv"
DOCS_DIR = "docs"


def ensure_dirs() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)


def main() -> None:
    ensure_dirs()

    if not os.path.exists(HISTORY_CSV):
        raise FileNotFoundError(
            f"Nu găsesc {HISTORY_CSV}. Verifică să existe results/training_history.csv."
        )

    hist = pd.read_csv(HISTORY_CSV)

    # Uneori Keras salvează metrici diferit; noi ne așteptăm la:
    # loss, val_loss, accuracy, val_accuracy
    required_cols = ["loss", "val_loss", "accuracy", "val_accuracy"]
    missing = [c for c in required_cols if c not in hist.columns]
    if missing:
        raise ValueError(f"Lipsesc coloane în training_history.csv: {missing}\nColoane găsite: {list(hist.columns)}")

    hist.insert(0, "epoch", range(1, len(hist) + 1))

    # ===== 1) LOSS CURVE (OBLIGATORIU) =====
    plt.figure()
    plt.plot(hist["epoch"], hist["loss"], label="loss (train)")
    plt.plot(hist["epoch"], hist["val_loss"], label="loss (val)")
    plt.xlabel("Epocă")
    plt.ylabel("Loss")
    plt.title("Loss vs Val Loss")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    loss_path = os.path.join(DOCS_DIR, "loss_curve_optimized.png")
    plt.savefig(loss_path, dpi=200, bbox_inches="tight")
    plt.close()

    # ===== 2) ACCURACY CURVE (util pt raport) =====
    plt.figure()
    plt.plot(hist["epoch"], hist["accuracy"], label="accuracy (train)")
    plt.plot(hist["epoch"], hist["val_accuracy"], label="accuracy (val)")
    plt.xlabel("Epocă")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Val Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    acc_path = os.path.join(DOCS_DIR, "accuracy_curve_optimized.png")
    plt.savefig(acc_path, dpi=200, bbox_inches="tight")
    plt.close()

    # ===== 3) Tabel complet cu epoci =====
    # Rotunjim pentru prezentare
    table = hist[["epoch", "loss", "accuracy", "val_loss", "val_accuracy"]].copy()
    table[["loss", "val_loss"]] = table[["loss", "val_loss"]].round(6)
    table[["accuracy", "val_accuracy"]] = table[["accuracy", "val_accuracy"]].round(6)

    csv_path = os.path.join(DOCS_DIR, "epoch_table_optimised.csv")
    md_path = os.path.join(DOCS_DIR, "epoch_table_optimised.md")
    table.to_csv(csv_path, index=False)

    # Markdown table (pt raport/README)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(table.to_markdown(index=False))

    # ===== Rezumat util =====
    best_val_acc_idx = table["val_accuracy"].idxmax()
    best_row = table.loc[best_val_acc_idx]

    print("[OK] Grafice + tabele generate:")
    print(f" - {loss_path}")
    print(f" - {acc_path}")
    print(f" - {csv_path}")
    print(f" - {md_path}")
    print("\nBest val_accuracy:")
    print(best_row.to_string(index=False))


if __name__ == "__main__":
    main()
