# CardioScope — Cardiovascular Disease Risk Explorer

An interactive Streamlit web application and machine-learning study built on the public **70,000-record Cardiovascular Disease dataset** (`cardio_train.csv`).

> **Educational Disclaimer:** This project is for academic learning and machine-learning demonstration only. It is **not** a medical device, does **not** diagnose cardiovascular disease, and must **not** be used for clinical, treatment, or emergency-care decisions.

---

## Key Features

- **Interactive Risk Assessment (`app.py`)**:
  - One-click preset profiles (*Healthy Baseline*, *Moderate Risk*, *Elevated Risk*) plus full customization of all 11 clinical and lifestyle inputs.
  - Real-time derived vitals: **BMI** with category badge, **Blood Pressure stage** (informational), **Pulse Pressure**, and **Mean Arterial Pressure (MAP)**.
  - **Plotly Risk Gauge** and **Systolic Blood Pressure Sensitivity Explorer** (live what-if curve holding other inputs fixed).
  - Direct comparison of user measurements against the training cohort medians extracted from the saved scikit-learn pipeline.
- **Model Benchmarks & Cross-Validation**:
  - Interactive comparison across 9 evaluated models (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC_AUC`) loaded from `artifacts/model_results.csv`.
  - 3-fold Stratified Cross-Validation leaderboard (`artifacts/cross_validation_results.csv`) showing why **Random Forest** (`0.7973 ± 0.0016` CV ROC-AUC) was selected among the CV candidates.
- **Feature Insights & Pipeline Inspection**:
  - Live-inspected Gini feature importances (both grouped across the 11 input features and expanded across all 19 one-hot encoded pipeline features).
  - Full documentation of preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and notebook experiments (regression baselines, kernel SVMs, PCA, K-Means, DBSCAN).

---

## Model Benchmarks

### 3-Fold Stratified Cross-Validation (20,000-row sample)

| Model | Mean CV ROC-AUC | Std Dev |
| --- | ---: | ---: |
| **Random Forest** *(Selected)* | **0.7973** | 0.0016 |
| Bagging | 0.7957 | 0.0013 |
| AdaBoost | 0.7936 | 0.0022 |
| Decision Tree | 0.7710 | 0.0010 |
| Logistic Regression L1 | 0.7707 | 0.0138 |
| Logistic Regression L2 | 0.7694 | 0.0142 |

### Full Test Set Comparison (80:20 Stratified Split)

| Model | Group | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting | Full | 0.7358 | 0.7571 | 0.6940 | 0.7241 | 0.7997 |
| Bagging | Full | 0.7332 | 0.7535 | 0.6928 | 0.7219 | 0.7954 |
| **Random Forest** *(Deployed)* | Full | **0.7307** | **0.7493** | **0.6930** | **0.7200** | **0.7974** |
| AdaBoost | Full | 0.7214 | 0.7618 | 0.6438 | 0.6979 | 0.7904 |
| Decision Tree | Full | 0.7178 | 0.7363 | 0.6781 | 0.7060 | 0.7766 |
| Logistic Regression L1 | Full | 0.7138 | 0.7320 | 0.6740 | 0.7018 | 0.7787 |
| Logistic Regression L2 | Full | 0.7136 | 0.7318 | 0.6740 | 0.7017 | 0.7786 |
| Linear SVM | Sampled | 0.6494 | 0.6644 | 0.5952 | 0.6279 | 0.7080 |
| KNN | Sampled | 0.6476 | 0.6547 | 0.6157 | 0.6346 | 0.6980 |

---

## Input Features & Dataset Encodings

| Feature | Type | Encoding / Unit |
| --- | --- | --- |
| `age` | Numeric | Years (converted from days in notebook via `age / 365.25`) |
| `gender` | Categorical | `1` = Female, `2` = Male |
| `height` | Numeric | Centimeters (`cm`) |
| `weight` | Numeric | Kilograms (`kg`) |
| `ap_hi` | Numeric | Systolic blood pressure (`mmHg`) |
| `ap_lo` | Numeric | Diastolic blood pressure (`mmHg`) |
| `cholesterol` | Categorical | `1` = Normal, `2` = Above normal, `3` = Well above normal |
| `gluc` | Categorical | `1` = Normal, `2` = Above normal, `3` = Well above normal |
| `smoke` | Binary | `0` = No, `1` = Yes |
| `alco` | Binary | `0` = No, `1` = Yes |
| `active` | Binary | `0` = No, `1` = Yes |

---

## Project Structure

```text
├── .streamlit/
│   └── config.toml                    # Custom Streamlit theme & server config
├── artifacts/
│   ├── best_cardio_model.joblib       # Trained Random Forest scikit-learn Pipeline (v1.6.1)
│   ├── cross_validation_results.csv   # 3-fold CV ROC-AUC leaderboard
│   ├── model_info.json                # Model metadata & target mapping
│   └── model_results.csv              # Test-set evaluation metrics across all models
├── app.py                             # Streamlit web application
├── Cardiovascular_Disease_70K_Final.ipynb  # Training, evaluation & unsupervised analysis notebook
├── requirements.txt                   # Pinned dependencies (includes scikit-learn==1.6.1)
├── .gitignore
└── README.md
```

---

## Running Locally

> Note: `artifacts/best_cardio_model.joblib` was serialized with **scikit-learn 1.6.1**, which is pinned in `requirements.txt`.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## Hosting on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **New app** and select repository `Ved1512/Cardiovascular-Health`.
3. Set:
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Click **Deploy!** — Streamlit Community Cloud will automatically install dependencies from `requirements.txt` (including `scikit-learn==1.6.1`) and apply `.streamlit/config.toml`.
