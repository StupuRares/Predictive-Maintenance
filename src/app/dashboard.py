from __future__ import annotations
from pathlib import Path
import os

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf

MODEL_PATH = "models/trained_model_optimized.h5"
RISK_CSV = "results/risk_timeline.csv"

ASSETS_DIR = Path("assets/machines")
NAMES_CSV = ASSETS_DIR / "machine_names.csv"


@st.cache_data
def load_machine_names() -> dict:
    if NAMES_CSV.exists():
        df = pd.read_csv(NAMES_CSV)
        return dict(zip(df["machine_id"], df["display_name"]))
    return {}


def find_machine_image(machine_id: str) -> str | None:
    for ext in [".jpg", ".png", ".jpeg", ".webp"]:
        p = ASSETS_DIR / f"{machine_id}{ext}"
        if p.exists():
            return str(p)
    return None


@st.cache_resource
def load_model_cached(path: str):
    return tf.keras.models.load_model(path)


def risk_badge(risk: float) -> tuple[str, str]:
    if risk >= 0.60:
        return ("RISK HIGH", "🟥")
    if risk >= 0.30:
        return ("RISK MEDIUM", "🟨")
    return ("RISK LOW", "🟩")


def plot_machine_risk(sub: pd.DataFrame) -> plt.Figure:
    sub = sub.sort_values("timestamp").set_index("timestamp")

    hourly = sub["risk_score"].resample("1H").mean()
    smooth = hourly.rolling(window=6, min_periods=1).mean()

    fig = plt.figure(figsize=(10, 4.2))
    plt.plot(hourly.index, hourly.values, label="Hourly mean risk")
    plt.plot(smooth.index, smooth.values, label="Smoothed (6h rolling mean)")
    plt.axhline(0.30, linestyle="--", linewidth=1, label="Inspection threshold (0.30)")
    plt.axhline(0.60, linestyle="--", linewidth=1, label="Plan stop threshold (0.60)")
    plt.xlabel("Time")
    plt.ylabel("Risk score")
    plt.title("Risk score over time")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend(ncol=2)
    return fig


def plot_risk_distribution(df: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(10, 3.8))
    plt.hist(df["risk_score"], bins=60)
    plt.yscale("log")
    plt.xlabel("Risk score")
    plt.ylabel("Count (log scale)")
    plt.title("Distribution of risk score (all machines) - log scale")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    return fig


def main() -> None:
    st.set_page_config(page_title="Predictive Maintenance - Risk Dashboard", layout="wide")

    # CSS: padding top (rezolva titlul taiat) + carduri + layout
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.4rem; padding-bottom: 2rem; max-width: 1350px;}
        h1 {line-height: 1.15; margin-top: 0.2rem; padding-top: 0.2rem;}

        .kpi-card {
            padding: 14px 16px;
            border-radius: 14px;
            border: 1px solid rgba(255,255,255,0.12);
            background: rgba(255,255,255,0.03);
        }
        .kpi-label {font-size: 0.9rem; opacity: 0.85; margin-bottom: 6px;}
        .kpi-value {font-size: 1.6rem; font-weight: 700; line-height: 1.1;}
        .kpi-sub {font-size: 0.85rem; opacity: 0.8; margin-top: 6px;}

        .kpi-value-tight{font-size: 1.35rem; font-weight: 750; line-height: 1.15;}
        .kpi-wrap{word-break: break-word; overflow-wrap: anywhere;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Predictive Maintenance — Risk Score Dashboard")
    st.caption(f"Model încărcat (Etapa 6): `{MODEL_PATH}`")

    if not os.path.exists(RISK_CSV):
        st.error(
            f"Nu găsesc `{RISK_CSV}`. Rulează întâi:\n\n"
            "python -m src.neural_network.infer_risk_on_features"
        )
        st.stop()

    df = pd.read_csv(RISK_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()

    # Sidebar
    st.sidebar.header("Filtre")
    machines = sorted(df["machine_id"].astype(str).unique().tolist())
    machine_id = st.sidebar.selectbox("Alege machine_id", machines, index=0)

    min_t, max_t = df["timestamp"].min(), df["timestamp"].max()
    start, end = st.sidebar.date_input("Interval (date)", value=(min_t.date(), max_t.date()))
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    # ==== Sidebar: poza + nume sub filtre ====
    machine_names = load_machine_names()
    display_name = machine_names.get(machine_id, "Industrial Machine")
    img_path = find_machine_image(machine_id)

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"### {machine_id}")
    st.sidebar.caption(display_name)
    if img_path:
        st.sidebar.image(img_path, use_container_width=True)
    else:
        st.sidebar.info("Nu există imagine pentru această mașină.")

    # Data filter
    sub = df[
        (df["machine_id"].astype(str) == str(machine_id))
        & (df["timestamp"] >= start_ts)
        & (df["timestamp"] <= end_ts)
    ].copy()

    if sub.empty:
        st.warning("Nu există date în intervalul selectat.")
        st.stop()

    sub_sorted = sub.sort_values("timestamp")
    latest = sub_sorted.iloc[-1]

    risk = float(latest["risk_score"])
    action = str(latest.get("recommended_action", "N/A"))
    alert = str(latest.get("trend_alert", "N/A"))
    slope_val = latest.get("risk_slope", np.nan)
    slope_txt = "N/A" if pd.isna(slope_val) else f"{float(slope_val):.4f}"

    badge, emoji = risk_badge(risk)

    # Load model cached (nu-l reincarca la fiecare rerun)
    _ = load_model_cached(MODEL_PATH)

    # ==== KPI Cards: 2 randuri (3 + 2) ====
    r1c1, r1c2, r1c3 = st.columns(3, gap="medium")
    with r1c1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Status</div>
              <div class="kpi-value">{emoji} {badge}</div>
              <div class="kpi-sub">Machine: <b>{machine_id}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Risk score (ultimul)</div>
              <div class="kpi-value">{risk:.3f}</div>
              <div class="kpi-sub">Praguri: 0.30 / 0.60</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1c3:
        st.markdown(
            f"""
            <div class="kpi-card kpi-wrap">
              <div class="kpi-label">Acțiune recomandată</div>
              <div class="kpi-value-tight">{action}</div>
              <div class="kpi-sub">Decision layer peste DL</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    r2c1, r2c2 = st.columns([1.3, 1.0], gap="medium")
    with r2c1:
        st.markdown(
            f"""
            <div class="kpi-card kpi-wrap">
              <div class="kpi-label">Trend alert</div>
              <div class="kpi-value-tight">{alert}</div>
              <div class="kpi-sub">Detectare accelerare</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Risk slope (ultimul)</div>
              <div class="kpi-value">{slope_txt}</div>
              <div class="kpi-sub">Fereastră glisantă</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Plots
    st.subheader(f"Evoluție risc — machine {machine_id}")
    fig = plot_machine_risk(sub_sorted[["timestamp", "risk_score"]])
    st.pyplot(fig, use_container_width=True)

    st.subheader("Distribuție risc (toate mașinile)")
    fig2 = plot_risk_distribution(df)
    st.pyplot(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Ultimele predicții (tabel)")
    cols = [
        "timestamp",
        "machine_id",
        "risk_score",
        "p_normal",
        "p_warning",
        "p_failure",
        "recommended_action",
        "trend_alert",
        "risk_slope",
    ]
    cols = [c for c in cols if c in sub_sorted.columns]
    st.dataframe(sub_sorted[cols].tail(30), use_container_width=True)


if __name__ == "__main__":
    main()
