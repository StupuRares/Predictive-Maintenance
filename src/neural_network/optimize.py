from __future__ import annotations

import os
from src.neural_network.train import run_experiment


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Baseline for comparison (Etapa 5-like, but still runnable here)
    run_experiment(
        exp_name="baseline_like",
        epochs=10,
        batch_size=32,
        lr=1e-3,
        dropout=0.50,
        h1=16, h2=8, h3=4,   # small capacity
        use_class_weight=False,
        use_callbacks=False,
        out_model_path="models/exp_baseline_like.h5",
        out_history_csv="results/history_baseline_like.csv",
        append_csv_path="results/optimization_experiments.csv",
    )

    # Exp 1: learning rate
    run_experiment(
        exp_name="exp1_lr_1e-4",
        epochs=30, batch_size=32,
        lr=1e-4, dropout=0.20,
        h1=64, h2=32, h3=16,
        use_class_weight=True,
        use_callbacks=True,
        out_model_path="models/exp_exp1_lr_1e-4.h5",
        out_history_csv="results/history_exp1_lr_1e-4.csv",
        append_csv_path="results/optimization_experiments.csv",
    )

    # Exp 2: batch size
    run_experiment(
        exp_name="exp2_batch_64",
        epochs=30, batch_size=64,
        lr=1e-3, dropout=0.20,
        h1=64, h2=32, h3=16,
        use_class_weight=True,
        use_callbacks=True,
        out_model_path="models/exp_exp2_batch_64.h5",
        out_history_csv="results/history_exp2_batch_64.csv",
        append_csv_path="results/optimization_experiments.csv",
    )

    # Exp 3: bigger network
    run_experiment(
        exp_name="exp3_bigger_net",
        epochs=30, batch_size=32,
        lr=1e-3, dropout=0.20,
        h1=128, h2=64, h3=32,
        use_class_weight=True,
        use_callbacks=True,
        out_model_path="models/exp_exp3_bigger_net.h5",
        out_history_csv="results/history_exp3_bigger_net.csv",
        append_csv_path="results/optimization_experiments.csv",
    )

    # Exp 4: dropout change
    run_experiment(
        exp_name="exp4_dropout_0_3",
        epochs=30, batch_size=32,
        lr=1e-3, dropout=0.30,
        h1=64, h2=32, h3=16,
        use_class_weight=True,
        use_callbacks=True,
        out_model_path="models/exp_exp4_dropout_0_3.h5",
        out_history_csv="results/history_exp4_dropout_0_3.csv",
        append_csv_path="results/optimization_experiments.csv",
    )

    print("\n[OK] All experiments finished. See results/optimization_experiments.csv")


if __name__ == "__main__":
    main()
