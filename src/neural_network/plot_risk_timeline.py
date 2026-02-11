from __future__ import annotations

import os
import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    inp = "results/risk_timeline.csv"
    out_dir = "docs"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(inp)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()

    # Choose machine with highest avg risk (nice demo)
    avg = df.groupby("machine_id")["risk_score"].mean().sort_values(ascending=False)
    top_machine = str(avg.index[0])

    sub = df[df["machine_id"] == top_machine].sort_values("timestamp").copy()
    sub = sub.set_index("timestamp")

    # --- 1) Clean time-series plot: resample + rolling mean ---
    # 1H mean to reduce noise + show trend clearly
    hourly = sub["risk_score"].resample("1H").mean()

    # Smooth (rolling window) over 6 hours
    smooth = hourly.rolling(window=6, min_periods=1).mean()

    plt.figure()
    plt.plot(hourly.index, hourly.values, label="Hourly mean risk")
    plt.plot(smooth.index, smooth.values, label="Smoothed (6h rolling mean)")

    # Decision thresholds
    plt.axhline(0.30, linestyle="--", linewidth=1, label="Inspection threshold (0.30)")
    plt.axhline(0.60, linestyle="--", linewidth=1, label="Plan stop threshold (0.60)")

    plt.xlabel("Time")
    plt.ylabel("Risk score")
    plt.title(f"Risk score over time (machine {top_machine})")

    # Make date labels readable
    plt.xticks(rotation=30, ha="right")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()

    path1 = os.path.join(out_dir, f"risk_timeline_{top_machine}_clean.png")
    plt.savefig(path1, dpi=200, bbox_inches="tight")
    plt.close()

    # --- 2) Distribution plot: better bins + log y to see rare high-risk ---
    plt.figure()
    plt.hist(df["risk_score"], bins=60)
    plt.yscale("log")  # helps show rare high-risk tail
    plt.xlabel("Risk score")
    plt.ylabel("Count (log scale)")
    plt.title("Distribution of risk score (all machines) - log scale")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    path2 = os.path.join(out_dir, "risk_score_distribution_log.png")
    plt.savefig(path2, dpi=200, bbox_inches="tight")
    plt.close()

    print("[OK] Improved risk plots saved:")
    print(" -", path1)
    print(" -", path2)
    print("Top machine by avg risk:", top_machine)


if __name__ == "__main__":
    main()
