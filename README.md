# SignalRetain : [deployed here](https://signalretain.streamlit.app)

End-to-end telecom customer churn prediction platform combining a 5-tab Streamlit Retention Terminal, a Flask REST API, and a CLI batch-scoring pipeline over the 7,043-row Gold Layer IBM Telco dataset.

[![Python](https://img.shields.io/badge/Python-3.12+-38BDF8?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-8B5CF6?style=for-the-badge&logo=streamlit&logoColor=white)](https://signalretain.streamlit.app)
[![Flask](https://img.shields.io/badge/Flask-REST_API-22D3EE?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-10B981?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Data-Pandas_%2B_NumPy-F59E0B?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

---

## Contents

- [Preview](#preview)
- [Problem & Approach](#problem--approach)
- [Architecture](#architecture)
- [Dashboard Tabs](#dashboard-tabs)
- [Analytics & Diagnostics](#analytics--diagnostics)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [REST API Reference](#rest-api-reference)
- [Batch Scoring CLI](#batch-scoring-cli)
- [Model Evaluation](#model-evaluation)
- [Maintenance Plan](#maintenance-plan)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)

---

## Preview

![SignalRetain Dashboard](docs/screenshots/dashboard_overview.png)

---

## Problem & Approach

Tracking churn after subscribers cancel is too late to recover revenue. **SignalRetain** scores active accounts before renewal, classifies them into actionable risk tiers (`CRITICAL`, `ELEVATED`, `LOW`), highlights the specific drivers behind the score, and pairs every prediction with a retention playbook.

Both the Streamlit terminal and the Flask REST API share the exact same fitted `ColumnTransformer` + `RandomForestClassifier` artifacts so predictions are identical across interactive, API, and batch workflows.

---

## Architecture

```mermaid
flowchart LR
    A["gold_churn_data.csv<br/>7,043 Subscribers"] --> B["train_model.py<br/>Feature Prep"]
    B --> C["ColumnTransformer<br/>Imputer + OneHotEncoder"]
    C --> D["RandomForestClassifier<br/>300 Trees · Balanced"]
    D --> E["app/<br/>model.pkl · transformer.pkl · metadata.json"]
    E --> F["streamlit_app.py<br/>5-Tab Retention Terminal"]
    E --> G["app/main.py<br/>Flask REST API"]
    G --> H["batch.py<br/>CLI Batch Scorer"]
    F --> I["Risk Signals &<br/>Retention Playbook"]
```

---

## Dashboard Tabs

| Tab | What You Can Do |
| --- | --- |
| **01 // Retention Overview** | Monitor cohort KPIs (`Subscribers`, `Churn Rate`, `Retention Rate`, `Avg Monthly`, `Model ROC-AUC`) behind the sticky Apple frosted-glass Mirror Headbar and 4 dark-theme charts. |
| **02 // Live Predictor** | Score any subscriber with 1-click presets, inspect probability & risk tier, test **Counterfactual What-If Offer Simulations** (`1-Yr Contract + TechSupport`, `Autopay Switch`, `2-Yr -15% Bundle`), and read the retention playbook. |
| **03 // Batch Scoring** | Upload any subscriber CSV or score `test_data/all_customers.csv` in one click, inspect summary KPIs, and download the scored CSV. |
| **04 // Gold Dataset** | Search `gold_churn_data.csv` by customer ID or contract type, apply inline cohort filters, and export the filtered view. |
| **05 // Model Diagnostics** | Tune a dynamic **Decision Threshold & Retention ROI Simulator** with live Confusion Matrix recalculation alongside stored Accuracy, Precision, Recall, F1 Score, and ROC-AUC. |

---

## Analytics & Diagnostics

| Churn Rate by Contract | Churn Rate by Internet Service |
| --- | --- |
| ![Churn Rate by Contract](docs/screenshots/churn_by_contract.png) | ![Churn Rate by Internet Service](docs/screenshots/churn_by_internet.png) |

| Top 12 Feature Importances | Test Set Confusion Matrix |
| --- | --- |
| ![Top 12 Feature Importances](docs/screenshots/feature_importance.png) | ![Test Set Confusion Matrix](docs/screenshots/confusion_matrix.png) |

---

## Tech Stack

| Layer | Technology | Role |
| --- | --- | --- |
| Terminal UI | Streamlit + custom CSS | 5-tab dark indigo/cyan dashboard with local inference |
| REST API | Flask + Gunicorn | `/`, `/health`, `/metadata`, `/predict` |
| ML Pipeline | scikit-learn | `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestClassifier` |
| Data | Pandas, NumPy | Gold feature handling, single & batch scoring |
| Charts | Matplotlib, Seaborn | Dark-theme cohort charts, feature importance & confusion matrix |
| Artifacts | Pickle, JSON, CSV | Matched `model.pkl`, `transformer.pkl`, `model_metadata.json` |

---

## Project Structure

```bash
SignalRetain/
├── .streamlit/
│   └── config.toml               # Dark indigo/cyan theme
├── app/
│   ├── __init__.py
│   ├── main.py                   # Flask API server
│   ├── utils.py                  # Artifact loading, single & batch prediction
│   ├── model.pkl                 # Trained RandomForestClassifier
│   ├── transformer.pkl           # Fitted ColumnTransformer pipeline
│   └── model_metadata.json       # Hyperparameters, features & test metrics
├── docs/
│   └── screenshots/
│       ├── dashboard_overview.png
│       ├── churn_by_contract.png
│       ├── churn_by_internet.png
│       ├── feature_importance.png
│       └── confusion_matrix.png
├── test_data/
│   ├── sample_input.json         # Sample JSON payload for POST /predict
│   └── all_customers.csv         # Sample CSV for batch scoring
├── logs/                         # Batch run logs
├── gold_churn_data.csv           # Gold-layer dataset (7,043 rows)
├── streamlit_app.py              # 5-tab Retention Terminal UI
├── train_model.py                # Reproducible training & evaluation script
├── batch.py                      # API batch-scoring CLI
├── requirements.txt
├── render.yaml                   # Optional Render API deployment config
├── Procfile                      # Gunicorn start command
├── runtime.txt
├── .gitignore
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/being-hv/SignalRetain.git
cd SignalRetain

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

# Launch dashboard (loads local artifacts directly)
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

To retrain artifacts from `gold_churn_data.csv`:

```bash
python train_model.py
```

---

## REST API Reference

Start the Flask server:

```bash
python -m app.main
```

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service summary and available endpoints |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/metadata` | Training metadata, feature lists, and test metrics |
| `POST` | `/predict` | Validates subscriber payload (returns HTTP `400`/`422` on empty or malformed numeric bounds), applies optional custom `threshold`, and returns churn probability, prediction, and risk tier |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data/sample_input.json
```

Example response:

```json
{
  "churn_probability": 0.5912,
  "churn_prediction": "Yes",
  "risk_tier": "ELEVATED"
}
```

---

## Batch Scoring CLI

With the Flask API running on `localhost:8000`:

```bash
python batch.py --input test_data/all_customers.csv
```

Outputs:
- `scored_customers.csv` — original columns + `churn_probability` + `churn_prediction`
- `logs/batch_log.txt` — request count, failures, and mean churn probability

---

## Model Evaluation

Trained on an 80/20 stratified split (`5,634` train / `1,409` test rows) using `RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=42)`:

| Metric | Test Split Score | Meaning for Churn |
| --- | --- | --- |
| **Accuracy** | `0.7566` | Overall correct stay/churn predictions |
| **Precision** | `0.5291` | Share of flagged churners who actually churned |
| **Recall** | `0.7540` | Share of actual churners caught before leaving |
| **F1 Score** | `0.6218` | Harmonic mean balancing precision and recall |
| **ROC-AUC** | `0.8397` | Overall ranking quality across thresholds |

Using `class_weight="balanced"` deliberately favors **recall** (`0.7540`) so fewer true churners slip past retention outreach.

### Engineered Gold Features
- `tenure_years` = `tenure / 12` (interpretable tenure scale)
- `spend_per_month` = `TotalCharges / tenure` (normalized lifetime spend, falling back to `MonthlyCharges` when tenure is `0`)

---

## Maintenance Plan

- **Retraining**: Re-run `python train_model.py` quarterly or when rolling accuracy/ROC-AUC drops below the baseline in `app/model_metadata.json`.
- **Drift Detection**: Monitor incoming feature distributions and mean `churn_probability` in `logs/batch_log.txt` across batches.
- **Versioning**: Always ship `app/model.pkl`, `app/transformer.pkl`, and `app/model_metadata.json` together as a matched trio.

---

## Deployment

- **Dashboard (Live)**: [https://signalretain.streamlit.app](https://signalretain.streamlit.app) — Streamlit Community Cloud (`being-hv/SignalRetain`, `main`, `streamlit_app.py`, Python `3.12`).
- **Standalone API (Optional)**: `render.yaml` is pre-configured for `signalretain-api` using `gunicorn -w 2 -b 0.0.0.0:$PORT "app.main:app"`.

---

## Troubleshooting

| Issue | Fix |
| --- | --- |
| Pickle version mismatch `TypeError` | Re-run `python train_model.py` in your active virtual environment. |
| Port already in use | Run `streamlit run streamlit_app.py --server.port 8502`. |

---

## Final Note

Identify churn risk early enough to do something about it.
