from __future__ import annotations

import os
import json
import pandas as pd


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # Inputs (există deja la tine)
    split_info_path = "config/split_info.json"
    history_path = "results/training_history.csv"
    risk_csv = "results/risk_timeline.csv"

    # Optional images
    img_paths = [
        "docs/loss_curve.png",
        "docs/accuracy_curve.png",
        "docs/risk_score_distribution_log.png",
    ]

    split_info = json.load(open(split_info_path, "r", encoding="utf-8")) if os.path.exists(split_info_path) else None
    hist = pd.read_csv(history_path) if os.path.exists(history_path) else None
    risk = pd.read_csv(risk_csv) if os.path.exists(risk_csv) else None

    md = []
    md.append("# Predictive Maintenance — Raport scurt\n")

    if split_info:
        md.append("## Date & Split\n")
        md.append(f"- Total rânduri: **{split_info['sizes']['total_rows']}**\n")
        md.append(f"- Train/Val/Test: **70/15/15**\n")
        md.append(f"- Distribuție clase (train): `{split_info['label_distribution']['train']}`\n")

    if hist is not None and "val_accuracy" in hist.columns:
        md.append("\n## Antrenare model (DL)\n")
        md.append(f"- Epoci rulate: **{len(hist)}**\n")
        md.append(f"- Val accuracy final: **{hist['val_accuracy'].iloc[-1]:.4f}**\n")
        if "val_loss" in hist.columns:
            md.append(f"- Val loss final: **{hist['val_loss'].iloc[-1]:.4f}**\n")

    if risk is not None and "risk_score" in risk.columns:
        md.append("\n## Risk score & Decizie (upgrade)\n")
        md.append("- Risk score ∈ [0,1] calculat din probabilități softmax: `risk = 0.5*P(warning) + 1.0*P(failure)`\n")
        md.append("- Praguri acțiune: `<0.30 normal`, `0.30–0.60 inspecție`, `>=0.60 oprire planificată`\n")
        md.append(f"- Risk score mediu global: **{risk['risk_score'].mean():.3f}**\n")
        md.append(f"- Risk score max global: **{risk['risk_score'].max():.3f}**\n")

    md.append("\n## Grafice\n")
    for p in img_paths:
        if os.path.exists(p):
            md.append(f"- {p}\n")

    out_md = "results/report.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"[OK] Markdown report saved: {out_md}")

    # Optional PDF
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        out_pdf = "results/report.pdf"
        c = canvas.Canvas(out_pdf, pagesize=A4)
        w, h = A4
        y = h - 50

        for line in "\n".join(md).split("\n"):
            if y < 50:
                c.showPage()
                y = h - 50
            c.drawString(40, y, line[:120])
            y -= 14

        c.save()
        print(f"[OK] PDF report saved: {out_pdf}")
    except Exception as e:
        print("[INFO] PDF not generated (reportlab missing or error). Markdown is enough.")
        print("Reason:", str(e))


if __name__ == "__main__":
    main()
