from __future__ import annotations

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Schimbă aici dacă EDA trebuie făcut pe alt fișier:
INPUT_CSV = "data/generated/machine_logs.csv"
OUT_DIR = "docs/datasets"


def _to_markdown_table(df: pd.DataFrame) -> str:
    # safe markdown without extra dependencies
    try:
        return df.to_markdown()
    except Exception:
        # fallback minimal markdown
        lines = []
        cols = list(df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join(lines)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(
            f"Nu găsesc {INPUT_CSV}. Verifică dacă ai rulat generatorul de date sau calea fișierului."
        )

    df = pd.read_csv(INPUT_CSV)

    # timestamp -> datetime (dacă există)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Separăm numeric vs non-numeric
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

    # ======================
    # 3.2 Missing values %
    # ======================
    missing_pct = (df.isna().mean() * 100).round(3).to_frame("missing_%")

    # ======================
    # 3.1 Statistici descriptive (numeric)
    # include: mean, std, min, 25%, 50%, 75%, max
    # ======================
    if numeric_cols:
        desc = df[numeric_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
        desc = desc.rename(
            columns={"25%": "q1", "50%": "median", "75%": "q3"}
        )
        # păstrăm ordinea „ca la prof”
        keep_cols = ["count", "mean", "median", "std", "min", "q1", "q3", "max"]
        desc = desc[[c for c in keep_cols if c in desc.columns]].round(4)
    else:
        desc = pd.DataFrame()

    # ======================
    # Outlieri (IQR)
    # ======================
    outlier_rows = []
    if numeric_cols:
        for col in numeric_cols:
            s = df[col].dropna()
            if s.empty:
                outlier_rows.append([col, 0, np.nan, np.nan])
                continue
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            out_count = int(((s < low) | (s > high)).sum())
            outlier_rows.append([col, out_count, float(low), float(high)])

    outliers = pd.DataFrame(outlier_rows, columns=["feature", "outlier_count", "low_IQR", "high_IQR"])
    if not outliers.empty:
        outliers["low_IQR"] = outliers["low_IQR"].round(4)
        outliers["high_IQR"] = outliers["high_IQR"].round(4)

    # ======================
    # Corelații (numeric)
    # ======================
    corr = df[numeric_cols].corr().round(3) if len(numeric_cols) >= 2 else pd.DataFrame()

    # ======================
    # Distribuții (histograme)
    # ======================
    for col in numeric_cols:
        plt.figure(figsize=(7.5, 3.5))
        plt.hist(df[col].dropna(), bins=40)
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.title(f"Histogram: {col}")
        plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        plt.savefig(os.path.join(OUT_DIR, f"hist_{col}.png"), dpi=200, bbox_inches="tight")
        plt.close()

    # ======================
    # Scriere raport Markdown
    # ======================
    report_path = os.path.join(OUT_DIR, "eda_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# EDA Summary (Etapa 3)\n\n")
        f.write(f"**Fișier analizat:** `{INPUT_CSV}`\n\n")
        f.write(f"- Număr observații: **{len(df)}**\n")
        f.write(f"- Număr coloane: **{df.shape[1]}**\n\n")

        f.write("## Missing values (% per coloană)\n\n")
        f.write(_to_markdown_table(missing_pct))
        f.write("\n\n")

        f.write("## Statistici descriptive (numeric)\n\n")
        if desc.empty:
            f.write("_Nu există coloane numerice._\n\n")
        else:
            f.write(_to_markdown_table(desc))
            f.write("\n\n")

        f.write("## Outlieri (IQR)\n\n")
        if outliers.empty:
            f.write("_Nu există coloane numerice pentru calcul outlieri._\n\n")
        else:
            f.write(_to_markdown_table(outliers))
            f.write("\n\n")

        f.write("## Corelații (numeric)\n\n")
        if corr.empty:
            f.write("_Nu există suficiente coloane numerice pentru corelații._\n\n")
        else:
            f.write(_to_markdown_table(corr))
            f.write("\n\n")

        f.write("## Probleme identificate (sinteză)\n")
        f.write("- Dataset industrial: posibil dezechilibru de clase (normal >> warning/failure).\n")
        f.write("- Scări diferite între variabile → necesară standardizare înainte de RN.\n")
        f.write("- Outlierii pot reprezenta evenimente rare → nu se elimină automat fără justificare.\n")
        f.write("- Caracteristicile derivate pot fi corelate moderat (aceeași sursă fizică).\n")

    print(f"[OK] EDA report generated: {report_path}")
    print(f"[OK] Histograms saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
