"""SignalRetain — Executive Telecom Churn Intelligence & Retention Terminal.

Formal-cyberpunk Apple frosted-glass Mirror Headbar interface featuring live
churn inference, counterfactual "What-If" retention offer simulation,
decision threshold & ROI optimization, batch CSV scoring, and model diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from app.utils import batch_predict_churn, load_artifacts, predict_churn

REPO_ROOT = Path(__file__).resolve().parent
DATA_PATH = REPO_ROOT / "gold_churn_data.csv"
SAMPLE_BATCH_PATH = REPO_ROOT / "test_data" / "all_customers.csv"
METADATA_PATH = REPO_ROOT / "app" / "model_metadata.json"

APP_NAME = "SignalRetain"
APP_SUBTITLE = "Telecom Churn Intelligence & Retention Terminal"

BG_CANVAS = "#080b14"
BG_PANEL = "#0e1322"
GRID_COLOR = "#1c2540"
BORDER_COLOR = "#243054"
TEXT_PRIMARY = "#e5ebf5"
TEXT_MUTED = "#8998b8"

VIOLET = "#8b5cf6"
CYAN = "#22d3ee"
EMERALD = "#10b981"
CORAL = "#ff4d6d"
AMBER = "#f59e0b"

PRESETS = {
    "High-Risk Month-to-Month": {
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 96.5,
        "TotalCharges": 193.0,
    },
    "Loyal Two-Year": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 74.2,
        "TotalCharges": 4748.8,
    },
    "New Fiber Subscriber": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 82.0,
        "TotalCharges": 492.0,
    },
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #070910;
    --surface: rgba(13, 18, 34, 0.74);
    --border-subtle: rgba(255, 255, 255, 0.09);
    --text: #eef2f8;
    --muted: #8998b8;
    --violet: #8b5cf6;
    --cyan: #22d3ee;
    --emerald: #10b981;
    --coral: #ff4d6d;
    --amber: #f59e0b;
}

.stApp {
    background-color: var(--bg);
    background-image:
        linear-gradient(rgba(139, 92, 246, 0.028) 1px, transparent 1px),
        linear-gradient(90deg, rgba(139, 92, 246, 0.028) 1px, transparent 1px),
        radial-gradient(ellipse 65% 42% at 12% -5%, rgba(139, 92, 246, 0.14), transparent 62%),
        radial-gradient(ellipse 50% 35% at 88% 8%, rgba(34, 211, 238, 0.09), transparent 60%);
    background-size: 38px 38px, 38px 38px, 100% 100%, 100% 100%;
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
}

header[data-testid="stHeader"] { background: transparent !important; }

.block-container {
    padding-top: 1.05rem;
    padding-bottom: 3rem;
    max-width: 1380px;
}

/* Sticky Apple Frosted-Glass Mirror Headbar */
.sr-headbar {
    position: sticky;
    top: 0.65rem;
    z-index: 99;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.72rem 1.25rem;
    margin-bottom: 1.05rem;
    border-radius: 18px;
    background: linear-gradient(180deg, rgba(24, 20, 46, 0.62) 0%, rgba(11, 13, 26, 0.58) 100%);
    backdrop-filter: blur(26px) saturate(190%);
    -webkit-backdrop-filter: blur(26px) saturate(190%);
    border: 1px solid rgba(139, 92, 246, 0.30);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.22),
        inset 0 -1px 0 rgba(139, 92, 246, 0.14),
        0 18px 42px rgba(0, 0, 0, 0.52);
    flex-wrap: wrap;
}

.sr-brand { display: flex; align-items: center; gap: 0.75rem; }

.sr-mark {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: linear-gradient(145deg, #8b5cf6 0%, #22d3ee 100%);
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.55), 0 0 14px rgba(139, 92, 246, 0.45);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #070910;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
}

.sr-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text);
}

.sr-sep { color: rgba(139, 92, 246, 0.48); }

.sr-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
}

.sr-pills { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }

.sr-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: #e2e8f0;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 999px;
    padding: 0.27rem 0.72rem;
}

.sr-pill-live {
    color: #10b981;
    border-color: rgba(16, 185, 129, 0.36);
    background: rgba(16, 185, 129, 0.09);
}

/* Segmented Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: rgba(13, 18, 34, 0.72);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.25rem;
    margin-bottom: 1.15rem;
    width: fit-content;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
    border-radius: 9px;
    padding: 0.44rem 1.02rem;
    border: 1px solid transparent !important;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: var(--cyan) !important;
    background: rgba(139, 92, 246, 0.16) !important;
    border: 1px solid rgba(139, 92, 246, 0.42) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
}

.stTabs [data-baseweb="tab-highlight"] { display: none; }

/* Glass Cards */
.sr-kpi {
    background: linear-gradient(180deg, rgba(16, 21, 40, 0.84) 0%, rgba(10, 13, 24, 0.94) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent, var(--violet));
    border-radius: 12px;
    padding: 0.92rem 1.05rem;
    margin-bottom: 0.75rem;
}

.sr-kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--muted);
}

.sr-kpi-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    margin: 0.16rem 0;
}

.sr-kpi-delta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--accent, var(--cyan));
}

.sr-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--cyan);
    margin: 0.85rem 0 0.55rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid var(--border-subtle);
}

.sr-box {
    background: linear-gradient(180deg, rgba(16, 21, 40, 0.82) 0%, rgba(10, 13, 24, 0.92) 100%);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-top: 0.55rem;
}

.sr-box-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 0.45rem;
}

.sr-result {
    background: linear-gradient(135deg, rgba(14, 19, 36, 0.92) 0%, rgba(20, 26, 48, 0.88) 100%);
    backdrop-filter: blur(18px);
    border: 1px solid var(--accent, var(--violet));
    border-left: 4px solid var(--accent, var(--violet));
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-top: 0.65rem;
}

.sr-res-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.sr-res-big {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--accent, var(--violet));
    margin: 0.24rem 0 0.6rem 0;
}

.sr-bar-meta {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--muted);
    margin-bottom: 0.25rem;
}

.sr-bar-track { width: 100%; height: 7px; border-radius: 999px; background: #19223d; overflow: hidden; }
.sr-bar-fill { height: 100%; border-radius: 999px; background: var(--accent, var(--violet)); }

.stButton > button, .stDownloadButton > button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.04em;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.05);
    color: var(--text);
    padding: 0.45rem 0.9rem;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: rgba(139, 92, 246, 0.16);
    border-color: rgba(139, 92, 246, 0.50);
    color: #ffffff;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%);
    border-color: #8b5cf6;
    color: #ffffff;
    font-weight: 600;
}

.stTextInput input {
    background-color: rgba(11, 16, 30, 0.9) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 11px !important;
    color: var(--text) !important;
}

.sr-footer {
    margin-top: 2rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.07em;
    flex-wrap: wrap;
    gap: 0.5rem;
}
</style>
"""


@st.cache_resource
def get_pipeline():
    return load_artifacts()


@st.cache_data
def load_gold_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def compute_test_probabilities(_df: pd.DataFrame, _transformer, _model) -> tuple[np.ndarray, np.ndarray]:
    X = _df.drop("Churn", axis=1).drop(columns=["customerID"], errors="ignore").copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    y = _df["Churn"].map({"Yes": 1, "No": 0})
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    probs = _model.predict_proba(_transformer.transform(X_test))[:, 1]
    return y_test.to_numpy(), probs


def render_kpi(label: str, value: str, delta: str, accent: str = VIOLET) -> None:
    st.markdown(
        f"""
        <div class="sr-kpi" style="--accent: {accent};">
            <div class="sr-kpi-label">{label}</div>
            <div class="sr-kpi-val">{value}</div>
            <div class="sr-kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_cyberpunk_style(fig: plt.Figure, ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_PANEL)
    ax.set_title(title.upper(), color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", pad=12, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9, labelpad=7)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9, labelpad=7)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BORDER_COLOR)


def chart_churn_rate(df: pd.DataFrame, col: str, title: str, colors: list[str]) -> plt.Figure:
    plt.style.use("dark_background")
    summary = (
        df.groupby(col, dropna=False)["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100.0)
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    palette = [colors[i % len(colors)] for i in range(len(summary))]
    bars = ax.bar(summary.index.astype(str), summary.values, color=palette, width=0.52, edgecolor=BG_CANVAS)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(55.0, summary.max() * 1.22 if len(summary) else 55.0))
    _apply_cyberpunk_style(fig, ax, title, "", "Churn Rate (%)")
    fig.tight_layout()
    return fig


def chart_tenure_dist(df: pd.DataFrame) -> plt.Figure:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    retained = df[df["Churn"] == "No"]["tenure"].dropna()
    churned = df[df["Churn"] == "Yes"]["tenure"].dropna()
    ax.hist(retained, bins=18, alpha=0.72, color=EMERALD, label="Retained (No)", edgecolor=BG_CANVAS)
    ax.hist(churned, bins=18, alpha=0.78, color=CORAL, label="Churned (Yes)", edgecolor=BG_CANVAS)
    ax.legend(frameon=False, labelcolor=TEXT_PRIMARY, fontsize=8.5)
    _apply_cyberpunk_style(fig, ax, "Tenure Distribution by Churn", "Tenure (Months)", "Subscribers")
    fig.tight_layout()
    return fig


def chart_feature_importance(transformer, model, top_n: int = 12) -> plt.Figure:
    plt.style.use("dark_background")
    names = list(transformer.get_feature_names_out())
    cleaned_names = [n.replace("num__", "").replace("cat__", "") for n in names]
    imp = pd.Series(model.feature_importances_, index=cleaned_names).sort_values(ascending=False).head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    grad = np.linspace(0.35, 1.0, len(imp))
    colors = [plt.cm.winter(v) for v in grad]
    bars = ax.barh(imp.index, imp.values, color=colors, edgecolor=BG_CANVAS, height=0.68)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", color=TEXT_PRIMARY, fontsize=8)
    ax.set_xlim(0, imp.max() * 1.18)
    _apply_cyberpunk_style(fig, ax, f"Top {top_n} Feature Importances", "Importance Score", "")
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.85)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def chart_confusion_matrix_dynamic(y_test: np.ndarray, probs: np.ndarray, threshold: float) -> plt.Figure:
    plt.style.use("dark_background")
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_PANEL)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="mako",
        cbar=False,
        xticklabels=["Pred: Stay", "Pred: Churn"],
        yticklabels=["Actual: Stay", "Actual: Churn"],
        linewidths=1.2,
        linecolor=BG_CANVAS,
        annot_kws={"size": 13, "weight": "bold", "color": "#ffffff"},
        ax=ax,
    )
    ax.set_title(f"CONFUSION MATRIX (CUTOFF {threshold:.2f})", color=TEXT_PRIMARY, fontsize=11.5, fontweight="bold", loc="left", pad=12)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    fig.tight_layout()
    return fig


def build_risk_insights(customer: dict, probability: float) -> tuple[list[str], list[str]]:
    drivers: list[str] = []
    actions: list[str] = []
    if customer["Contract"] == "Month-to-month":
        drivers.append("Month-to-month contract lacks switching commitment.")
        actions.append("Offer a 15% discount to migrate to a 12-month or 24-month plan.")
    if customer["tenure"] <= 6:
        drivers.append(f"Short tenure ({customer['tenure']} mo) places subscriber in early-churn window.")
        actions.append("Trigger proactive onboarding check-in and first-year loyalty perk.")
    if customer["InternetService"] == "Fiber optic":
        drivers.append("Fiber optic plans carry elevated price sensitivity and churn rates.")
        actions.append("Audit line stability and bundle a value add-on at zero extra cost.")
    if customer["PaymentMethod"] == "Electronic check":
        drivers.append("Electronic check billing correlates strongly with higher churn.")
        actions.append("Incentivize switch to automatic bank transfer or card autopay.")
    if customer["TechSupport"] == "No" and customer["InternetService"] != "No":
        drivers.append("No Tech Support add-on increases unresolved frustration risk.")
        actions.append("Grant 3 months of complimentary priority tech support.")
    if customer["OnlineSecurity"] == "No" and customer["InternetService"] != "No":
        drivers.append("Missing Online Security reduces service stickiness.")
        actions.append("Offer a bundled security protection trial.")
    if customer["MonthlyCharges"] >= 80:
        drivers.append(f"High monthly charge (${customer['MonthlyCharges']:.2f}) elevates bill shock risk.")
        actions.append("Present a tailored right-sized plan review before next billing cycle.")
    if not drivers:
        drivers.append("Account exhibits stable contract, tenure, and service-bundle signals.")
    if not actions:
        actions.append("Maintain standard engagement and invite subscriber to referral rewards.")
    return drivers, actions


def _apply_preset(name: str) -> None:
    for key, val in PRESETS[name].items():
        st.session_state[f"f_{key}"] = val


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} · Telecom Churn Intelligence",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    transformer, model = get_pipeline()
    df = load_gold_data()
    metadata = load_metadata()
    y_test, test_probs = compute_test_probabilities(df, transformer, model)

    if "f_gender" not in st.session_state:
        _apply_preset("High-Risk Month-to-Month")

    metrics = metadata.get("test_metrics", {})
    roc_auc = metrics.get("roc_auc", 0.0)

    # Sticky Apple Frosted-Glass Mirror Headbar
    st.markdown(
        f"""
        <div class="sr-headbar">
            <div class="sr-brand">
                <span class="sr-mark">S</span>
                <span class="sr-name">{APP_NAME}</span>
                <span class="sr-sep">/</span>
                <span class="sr-sub">{APP_SUBTITLE}</span>
            </div>
            <div class="sr-pills">
                <span class="sr-pill">{len(df):,} Subscribers</span>
                <span class="sr-pill">300-Tree Balanced RF</span>
                <span class="sr-pill">ROC-AUC {roc_auc:.4f}</span>
                <span class="sr-pill sr-pill-live">Engine Armed</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    contracts = sorted(df["Contract"].dropna().unique().tolist())
    internets = sorted(df["InternetService"].dropna().unique().tolist())
    churn_opts = ["No", "Yes"]
    with st.expander("Cohort Telemetry Filters & Threshold", expanded=False):
        c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.0, 1.4])
        with c1:
            sel_contracts = st.multiselect("Contract Type", contracts, default=contracts)
        with c2:
            sel_internet = st.multiselect("Internet Service", internets, default=internets)
        with c3:
            sel_churn = st.multiselect("Churn Status", churn_opts, default=churn_opts)
        with c4:
            cutoff = st.slider("Decision Cutoff Threshold", 0.20, 0.80, 0.50, 0.05)

    filtered = df[
        df["Contract"].isin(sel_contracts)
        & df["InternetService"].isin(sel_internet)
        & df["Churn"].isin(sel_churn)
    ]

    total = len(filtered)
    churn_count = int((filtered["Churn"] == "Yes").sum()) if total else 0
    churn_rate = (churn_count / total * 100) if total else 0.0
    retain_rate = 100.0 - churn_rate if total else 0.0
    avg_monthly = float(filtered["MonthlyCharges"].mean()) if total else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Subscribers", f"{total:,}", f"of {len(df):,} total", VIOLET)
    with k2:
        render_kpi("Churn Rate", f"{churn_rate:.1f}%", f"{churn_count:,} churned", CORAL)
    with k3:
        render_kpi("Retention Rate", f"{retain_rate:.1f}%", f"{total - churn_count:,} active", EMERALD)
    with k4:
        render_kpi("Avg Monthly", f"${avg_monthly:.2f}", "per subscriber", CYAN)
    with k5:
        render_kpi("Model ROC-AUC", f"{roc_auc:.4f}", f"cutoff {cutoff:.2f}", AMBER)

    t_overview, t_predict, t_batch, t_data, t_diag = st.tabs(
        [
            "Retention Overview",
            "Live Predictor & Simulator",
            "Batch Scoring",
            "Gold Dataset",
            "Threshold & Diagnostics",
        ]
    )

    with t_overview:
        st.markdown("<div class='sr-section'>Cohort Churn Telemetry</div>", unsafe_allow_html=True)
        if filtered.empty:
            st.info("No subscribers match the active filter selection.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(chart_churn_rate(filtered, "Contract", "Churn Rate by Contract", [CORAL, AMBER, EMERALD]), width="stretch")
                st.pyplot(chart_tenure_dist(filtered), width="stretch")
            with c2:
                st.pyplot(chart_churn_rate(filtered, "InternetService", "Churn Rate by Internet Service", [VIOLET, CYAN, EMERALD]), width="stretch")
                st.pyplot(chart_churn_rate(filtered, "PaymentMethod", "Churn Rate by Payment Method", [CORAL, AMBER, CYAN, VIOLET]), width="stretch")

    with t_predict:
        st.markdown("<div class='sr-section'>Real-Time Subscriber Churn Predictor</div>", unsafe_allow_html=True)
        p_cols = st.columns(len(PRESETS))
        for col, name in zip(p_cols, PRESETS):
            with col:
                st.button(f"Preset: {name}", width="stretch", on_click=_apply_preset, args=(name,))

        with st.form("signalretain_form"):
            f1, f2, f3 = st.columns(3)
            with f1:
                st.markdown("**Account & Demographics**")
                gender = st.selectbox("Gender", ["Female", "Male"], key="f_gender")
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", key="f_SeniorCitizen")
                partner = st.selectbox("Partner", ["Yes", "No"], key="f_Partner")
                dependents = st.selectbox("Dependents", ["No", "Yes"], key="f_Dependents")
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, key="f_tenure")
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="f_Contract")
            with f2:
                st.markdown("**Services & Protection**")
                phone = st.selectbox("Phone Service", ["No", "Yes"], key="f_PhoneService")
                multi = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"], key="f_MultipleLines")
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="f_InternetService")
                sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"], key="f_OnlineSecurity")
                backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"], key="f_OnlineBackup")
                dev = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], key="f_DeviceProtection")
            with f3:
                st.markdown("**Support, Media & Billing**")
                tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], key="f_TechSupport")
                tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key="f_StreamingTV")
                movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], key="f_StreamingMovies")
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="f_PaperlessBilling")
                payment = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    key="f_PaymentMethod",
                )
                monthly = st.number_input("Monthly Charges ($)", min_value=0.0, step=0.5, key="f_MonthlyCharges")
                total_chg = st.number_input("Total Charges ($)", min_value=0.0, step=1.0, key="f_TotalCharges")

            submitted = st.form_submit_button("Run Churn Prediction", type="primary", width="stretch")

        # Always compute current subscriber prediction so counterfactuals work cleanly
        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multi,
            "InternetService": internet,
            "OnlineSecurity": sec,
            "OnlineBackup": backup,
            "DeviceProtection": dev,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_chg,
            "tenure_years": tenure / 12.0 if tenure > 0 else 0.0,
            "spend_per_month": total_chg / tenure if tenure > 0 else monthly,
        }

        if submitted or "last_sr_result" not in st.session_state:
            prob, _ = predict_churn(customer, transformer, model)
            st.session_state["last_sr_customer"] = customer
            st.session_state["last_sr_result"] = prob

        active_cust = st.session_state.get("last_sr_customer", customer)
        prob = float(st.session_state.get("last_sr_result", 0.5))
        pred = "Yes" if prob >= cutoff else "No"
        tier = "CRITICAL" if prob >= 0.70 else ("ELEVATED" if prob >= 0.40 else "LOW")
        accent = CORAL if tier == "CRITICAL" else (AMBER if tier == "ELEVATED" else EMERALD)
        drivers, actions = build_risk_insights(active_cust, prob)

        st.markdown(
            f"""
            <div class="sr-result" style="--accent: {accent};">
                <div class="sr-res-eyebrow">PREDICTION RESULT · RISK TIER: {tier} · CUTOFF {cutoff:.2f}</div>
                <div class="sr-res-big">{"CHURN LIKELY" if pred == "Yes" else "RETAINED"} &nbsp;({prob:.1%})</div>
                <div class="sr-bar-meta"><span>CHURN PROBABILITY</span><span>{prob:.4f}</span></div>
                <div class="sr-bar-track"><div class="sr-bar-fill" style="width:{min(100, int(prob * 100))}%;--accent:{accent};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        d_col, a_col = st.columns(2)
        with d_col:
            driver_items = "".join(f"<li style='margin-bottom:0.35rem;color:#eef2f8;'>{d}</li>" for d in drivers)
            st.markdown(f"<div class='sr-box'><div class='sr-box-title'>Key Risk Signals</div><ul style='margin:0;padding-left:1.1rem;'>{driver_items}</ul></div>", unsafe_allow_html=True)
        with a_col:
            action_items = "".join(f"<li style='margin-bottom:0.35rem;color:#eef2f8;'>{a}</li>" for a in actions)
            st.markdown(f"<div class='sr-box'><div class='sr-box-title'>Recommended Retention Playbook</div><ul style='margin:0;padding-left:1.1rem;'>{action_items}</ul></div>", unsafe_allow_html=True)

        # Counterfactual Retention Offer Simulator
        st.markdown("<div class='sr-section'>Counterfactual 'What-If' Offer Simulation</div>", unsafe_allow_html=True)
        scenarios = [
            ("1-Year Contract + TechSupport", {**active_cust, "Contract": "One year", "TechSupport": "Yes", "OnlineSecurity": "Yes"}),
            ("Switch to Autopay Billing", {**active_cust, "PaymentMethod": "Credit card (automatic)"}),
            ("2-Year Loyalty Bundle (-15% Bill)", {**active_cust, "Contract": "Two year", "TechSupport": "Yes", "OnlineSecurity": "Yes", "MonthlyCharges": round(active_cust["MonthlyCharges"] * 0.85, 2)}),
        ]
        sim_cols = st.columns(3)
        for col, (label, sim_cust) in zip(sim_cols, scenarios):
            sim_prob, _ = predict_churn(sim_cust, transformer, model)
            delta = (sim_prob - prob) * 100.0
            s_color = EMERALD if delta < 0 else AMBER
            with col:
                render_kpi(label, f"{sim_prob:.1%}", f"{delta:+.1f} percentage pts", s_color)

    with t_batch:
        st.markdown("<div class='sr-section'>Batch Subscriber Scoring</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        use_sample = st.button("Score Bundled Sample (test_data/all_customers.csv)")
        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample and SAMPLE_BATCH_PATH.exists():
            batch_df = pd.read_csv(SAMPLE_BATCH_PATH)

        if batch_df is not None:
            scored = batch_predict_churn(batch_df, transformer, model)
            scored["churn_prediction"] = ["Yes" if p >= cutoff else "No" for p in scored["churn_probability"]]
            n_rows = len(scored)
            n_flag = int((scored["churn_prediction"] == "Yes").sum())
            avg_p = float(scored["churn_probability"].mean())

            b1, b2, b3 = st.columns(3)
            with b1:
                render_kpi("Rows Scored", f"{n_rows:,}", "batch completed", CYAN)
            with b2:
                render_kpi("Flagged Churn", f"{n_flag:,}", f"at {cutoff:.2f} cutoff", CORAL)
            with b3:
                render_kpi("Avg Risk Score", f"{avg_p:.1%}", "mean probability", VIOLET)

            st.dataframe(scored.head(200), width="stretch", hide_index=True)
            st.download_button(
                "Download Scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="signalretain_scored_customers.csv",
                mime="text/csv",
            )

    with t_data:
        st.markdown("<div class='sr-section'>Gold Layer Feature Explorer</div>", unsafe_allow_html=True)
        search = st.text_input("Search by customerID or Contract", placeholder="e.g. 7590, Month-to-month, Two year...")
        view_df = filtered.copy()
        if search.strip():
            q = search.strip()
            mask = view_df.astype(str).apply(lambda col: col.str.contains(q, case=False, na=False)).any(axis=1)
            view_df = view_df[mask]
        st.dataframe(view_df.head(300), width="stretch", hide_index=True)
        st.download_button(
            "Export Filtered Gold CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="signalretain_gold_filtered.csv",
            mime="text/csv",
        )

    with t_diag:
        st.markdown("<div class='sr-section'>Live Threshold Tradeoff, ROI & Interpretability</div>", unsafe_allow_html=True)
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            ltv_saved = st.number_input("Saved Subscriber Value ($)", min_value=50, max_value=5000, value=600, step=50)
        with r_col2:
            offer_cost = st.number_input("Retention Offer Cost per Contact ($)", min_value=5, max_value=500, value=50, step=5)

        preds_at_cutoff = (test_probs >= cutoff).astype(int)
        cm = confusion_matrix(y_test, preds_at_cutoff)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        acc_c = accuracy_score(y_test, preds_at_cutoff)
        prec_c = precision_score(y_test, preds_at_cutoff, zero_division=0)
        rec_c = recall_score(y_test, preds_at_cutoff, zero_division=0)
        f1_c = f1_score(y_test, preds_at_cutoff, zero_division=0)
        net_roi = (tp * (ltv_saved - offer_cost)) - (fp * offer_cost)

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi("Accuracy", f"{acc_c:.2%}", f"cutoff {cutoff:.2f}", VIOLET)
        with m2:
            render_kpi("Precision", f"{prec_c:.2%}", f"{tp} TP / {tp + fp} flagged", CYAN)
        with m3:
            render_kpi("Recall", f"{rec_c:.2%}", f"{tp} / {tp + fn} churners", EMERALD)
        with m4:
            render_kpi("F1 Score", f"{f1_c:.2%}", f"ROC-AUC {roc_auc:.4f}", AMBER)
        with m5:
            render_kpi("Est. Cohort Value", f"${net_roi:,}", f"on 1,409 test rows", EMERALD if net_roi > 0 else CORAL)

        d_left, d_right = st.columns([1.15, 1])
        with d_left:
            st.pyplot(chart_feature_importance(transformer, model, top_n=12), width="stretch")
        with d_right:
            st.pyplot(chart_confusion_matrix_dynamic(y_test, test_probs, cutoff), width="stretch")

        with st.expander("Inspect Stored Model Metadata (app/model_metadata.json)"):
            st.json(metadata)

    st.markdown(
        f"""
        <div class="sr-footer">
            <span>{APP_NAME.upper()} // TELECOM CHURN INTELLIGENCE</span>
            <span>MODEL: BALANCED RANDOM FOREST · APPLE FROSTED GLASS UI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
