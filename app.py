import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CardioScope · Cardiovascular Risk Explorer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_ZIP = ROOT / "cardio_70k_artifacts.zip"
ALT_ARTIFACT_ZIP = ROOT / "artifacts.zip"
MODEL_PATH = ARTIFACT_DIR / "best_cardio_model.joblib"
INFO_PATH = ARTIFACT_DIR / "model_info.json"
MODEL_RESULTS_PATH = ARTIFACT_DIR / "model_results.csv"
CV_RESULTS_PATH = ARTIFACT_DIR / "cross_validation_results.csv"

FEATURE_LABELS = {
    "age": "Age (years)",
    "height": "Height (cm)",
    "weight": "Weight (kg)",
    "ap_hi": "Systolic BP (mmHg)",
    "ap_lo": "Diastolic BP (mmHg)",
    "gender": "Biological Sex",
    "cholesterol": "Cholesterol",
    "gluc": "Glucose",
    "smoke": "Smoking",
    "alco": "Alcohol Intake",
    "active": "Physical Activity",
}

PRESET_PROFILES = {
    "Healthy Baseline": {
        "age": 38,
        "gender": "Female",
        "height": 165,
        "weight": 61,
        "ap_hi": 114,
        "ap_lo": 74,
        "cholesterol": "Normal",
        "gluc": "Normal",
        "smoke": "No",
        "alco": "No",
        "active": "Yes",
    },
    "Moderate Risk": {
        "age": 54,
        "gender": "Male",
        "height": 173,
        "weight": 84,
        "ap_hi": 134,
        "ap_lo": 86,
        "cholesterol": "Above normal",
        "gluc": "Normal",
        "smoke": "No",
        "alco": "Yes",
        "active": "No",
    },
    "Elevated Risk": {
        "age": 62,
        "gender": "Male",
        "height": 170,
        "weight": 94,
        "ap_hi": 158,
        "ap_lo": 98,
        "cholesterol": "Well above normal",
        "gluc": "Above normal",
        "smoke": "Yes",
        "alco": "No",
        "active": "No",
    },
}

DEFAULT_PROFILE = {
    "age": 50,
    "gender": "Female",
    "height": 165,
    "weight": 70,
    "ap_hi": 120,
    "ap_lo": 80,
    "cholesterol": "Normal",
    "gluc": "Normal",
    "smoke": "No",
    "alco": "No",
    "active": "Yes",
}


# ---------------------------------------------------------------------------
# Custom styling
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 58%, #4C1D2E 100%);
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            color: #F8FAFC;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
            margin-bottom: 1.1rem;
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FDA4AF;
            background: rgba(217, 45, 75, 0.18);
            border: 1px solid rgba(253, 164, 175, 0.35);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            color: #CBD5E1;
            margin: 0;
            max-width: 780px;
            line-height: 1.5;
        }
        .disclaimer-bar {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            color: #78350F;
            padding: 0.72rem 1rem;
            border-radius: 10px;
            font-size: 0.87rem;
            margin-bottom: 1.1rem;
        }
        .section-heading {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.45rem;
        }
        .result-banner {
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.9rem;
            border: 1px solid #E2E8F0;
        }
        .result-low {
            background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
            border-color: #A7F3D0;
            border-left: 5px solid #059669;
        }
        .result-moderate {
            background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 45%, #FFFBEB 100%);
            border-color: #FDE68A;
            border-left: 5px solid #D97706;
        }
        .result-high {
            background: linear-gradient(135deg, #FFF1F2 0%, #FFE4E6 100%);
            border-color: #FECDD3;
            border-left: 5px solid #E11D48;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .pill-green { background: #D1FAE5; color: #065F46; }
        .pill-amber { background: #FEF3C7; color: #92400E; }
        .pill-rose  { background: #FFE4E6; color: #9F1239; }
        .kpi-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.32rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.22rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.93rem;
            padding: 0.6rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact loaders
# ---------------------------------------------------------------------------
def _ensure_artifacts_extracted() -> None:
    if MODEL_PATH.exists():
        return
    zip_source = (
        ARTIFACT_ZIP
        if ARTIFACT_ZIP.exists()
        else (ALT_ARTIFACT_ZIP if ALT_ARTIFACT_ZIP.exists() else None)
    )
    if zip_source is None:
        raise FileNotFoundError(
            "Model artifact missing. Ensure artifacts/best_cardio_model.joblib "
            "or cardio_70k_artifacts.zip exists in the repository."
        )
    ARTIFACT_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_source, "r") as zf:
        zf.extractall(ARTIFACT_DIR)


@st.cache_resource
def load_model_and_info():
    _ensure_artifacts_extracted()
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to unpickle model ({exc}). Ensure scikit-learn==1.6.1 is installed per requirements.txt."
        ) from exc
    info = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}
    return model, info


@st.cache_data
def load_benchmark_tables():
    model_df = pd.read_csv(MODEL_RESULTS_PATH) if MODEL_RESULTS_PATH.exists() else pd.DataFrame()
    cv_df = pd.read_csv(CV_RESULTS_PATH) if CV_RESULTS_PATH.exists() else pd.DataFrame()
    return model_df, cv_df


# ---------------------------------------------------------------------------
# Domain & model helpers
# ---------------------------------------------------------------------------
def encode_input_row(profile: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "age": float(profile["age"]),
                "gender": 1 if profile["gender"] == "Female" else 2,
                "height": float(profile["height"]),
                "weight": float(profile["weight"]),
                "ap_hi": float(profile["ap_hi"]),
                "ap_lo": float(profile["ap_lo"]),
                "cholesterol": {"Normal": 1, "Above normal": 2, "Well above normal": 3}[profile["cholesterol"]],
                "gluc": {"Normal": 1, "Above normal": 2, "Well above normal": 3}[profile["gluc"]],
                "smoke": 1 if profile["smoke"] == "Yes" else 0,
                "alco": 1 if profile["alco"] == "Yes" else 0,
                "active": 1 if profile["active"] == "Yes" else 0,
            }
        ]
    )


def compute_bmi(height_cm: float, weight_kg: float) -> tuple[float, str, str]:
    height_m = max(height_cm / 100.0, 0.5)
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        return bmi, "Underweight", "pill-amber"
    if bmi < 25.0:
        return bmi, "Normal Weight", "pill-green"
    if bmi < 30.0:
        return bmi, "Overweight", "pill-amber"
    return bmi, "Obese", "pill-rose"


def classify_bp(ap_hi: float, ap_lo: float) -> tuple[str, str]:
    if ap_hi > 180 or ap_lo > 120:
        return "Hypertensive Crisis", "pill-rose"
    if ap_hi >= 140 or ap_lo >= 90:
        return "Hypertension Stage 2", "pill-rose"
    if ap_hi >= 130 or ap_lo >= 80:
        return "Hypertension Stage 1", "pill-amber"
    if 120 <= ap_hi < 130 and ap_lo < 80:
        return "Elevated", "pill-amber"
    return "Normal", "pill-green"


def extract_pipeline_metadata(model) -> dict:
    meta = {
        "numeric_medians": {},
        "numeric_means": {},
        "numeric_stds": {},
        "grouped_importances": pd.DataFrame(),
        "encoded_importances": pd.DataFrame(),
        "rf_params": {},
    }
    if not hasattr(model, "named_steps"):
        return meta

    prep = model.named_steps.get("prep")
    rf = model.named_steps.get("model")

    if prep is not None and hasattr(prep, "transformers_"):
        for name, trans, cols in prep.transformers_:
            if name == "num" and hasattr(trans, "named_steps"):
                imp = trans.named_steps.get("imputer")
                scaler = trans.named_steps.get("scaler")
                if imp is not None and hasattr(imp, "statistics_"):
                    meta["numeric_medians"] = dict(zip(cols, [float(x) for x in imp.statistics_]))
                if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
                    meta["numeric_means"] = dict(zip(cols, [float(x) for x in scaler.mean_]))
                    meta["numeric_stds"] = dict(zip(cols, [float(x) for x in scaler.scale_]))

    if rf is not None:
        meta["rf_params"] = rf.get_params()
        if hasattr(rf, "feature_importances_") and prep is not None:
            try:
                fnames = list(prep.get_feature_names_out())
            except Exception:
                fnames = [f"feature_{i}" for i in range(len(rf.feature_importances_))]

            enc_df = pd.DataFrame(
                {"Encoded Feature": fnames, "Importance": [float(x) for x in rf.feature_importances_]}
            ).sort_values("Importance", ascending=False)
            meta["encoded_importances"] = enc_df

            grouped: dict[str, float] = {}
            for fname, val in zip(fnames, rf.feature_importances_):
                raw = fname.split("__", 1)[-1]
                base = raw
                for col in FEATURE_LABELS:
                    if raw == col or raw.startswith(f"{col}_"):
                        base = col
                        break
                grouped[base] = grouped.get(base, 0.0) + float(val)

            grp_df = pd.DataFrame(
                [
                    {
                        "Feature": k,
                        "Label": FEATURE_LABELS.get(k, k),
                        "Importance": v,
                    }
                    for k, v in grouped.items()
                ]
            ).sort_values("Importance", ascending=False)
            meta["grouped_importances"] = grp_df

    return meta


def build_risk_gauge(probability: float) -> go.Figure:
    pct = probability * 100.0
    if pct < 35:
        bar_color = "#059669"
    elif pct < 65:
        bar_color = "#D97706"
    else:
        bar_color = "#E11D48"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#0F172A"}},
            title={"text": "Estimated Class-1 Model Score", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#DCFCE7"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FFE4E6"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "sans-serif"},
    )
    return fig


def build_bp_sensitivity_chart(model, base_row: pd.DataFrame, current_ap_hi: float, current_ap_lo: float) -> go.Figure:
    min_sys = max(85, int(current_ap_lo) + 10)
    bp_values = np.linspace(min_sys, 190, 26)
    sweep_df = pd.concat([base_row] * len(bp_values), ignore_index=True)
    sweep_df["ap_hi"] = bp_values

    classes = list(model.classes_)
    pos_idx = classes.index(1) if 1 in classes else 1
    probs = model.predict_proba(sweep_df)[:, pos_idx] * 100.0
    current_prob = float(model.predict_proba(base_row)[0, pos_idx]) * 100.0

    fig = go.Figure()
    fig.add_hrect(y0=0, y1=50, fillcolor="#ECFDF5", opacity=0.45, line_width=0)
    fig.add_hrect(y0=50, y1=100, fillcolor="#FFF1F2", opacity=0.45, line_width=0)
    fig.add_hline(y=50, line_dash="dash", line_color="#64748B", annotation_text="50% decision threshold")

    fig.add_trace(
        go.Scatter(
            x=bp_values,
            y=probs,
            mode="lines",
            name="Simulated Score",
            line=dict(color="#D92D4B", width=3),
            hovertemplate="Systolic BP: %{x:.0f} mmHg<br>Model Score: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_ap_hi],
            y=[current_prob],
            mode="markers+text",
            name="Current Input",
            text=[f"{current_prob:.1f}%"],
            textposition="top center",
            marker=dict(color="#0F172A", size=11, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="Current Systolic BP: %{x:.0f} mmHg<br>Score: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=12, r=12, t=24, b=12),
        xaxis_title="Systolic Blood Pressure (ap_hi, mmHg)",
        yaxis_title="Model Score (%)",
        yaxis=dict(range=[0, 100]),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def init_profile_state() -> None:
    for k, v in DEFAULT_PROFILE.items():
        key = f"input_{k}"
        if key not in st.session_state:
            st.session_state[key] = v
    if "active_preset" not in st.session_state:
        st.session_state.active_preset = "Custom"


def apply_preset(name: str) -> None:
    st.session_state.active_preset = name
    preset = PRESET_PROFILES.get(name)
    if preset is not None:
        for k, v in preset.items():
            st.session_state[f"input_{k}"] = v


def reset_to_default() -> None:
    st.session_state.active_preset = "Custom"
    for k, v in DEFAULT_PROFILE.items():
        st.session_state[f"input_{k}"] = v


# ---------------------------------------------------------------------------
# Render tabs
# ---------------------------------------------------------------------------
def render_risk_tab(model, info: dict, meta: dict) -> None:
    init_profile_state()

    st.markdown("#### Quick Test Scenarios")
    preset_cols = st.columns(4)
    for idx, pname in enumerate(["Healthy Baseline", "Moderate Risk", "Elevated Risk"]):
        with preset_cols[idx]:
            btn_type = "primary" if st.session_state.active_preset == pname else "secondary"
            if st.button(pname, key=f"preset_btn_{pname}", width="stretch", type=btn_type):
                apply_preset(pname)
                st.rerun()
    with preset_cols[3]:
        if st.button("Reset Defaults", key="preset_btn_reset", width="stretch"):
            reset_to_default()
            st.rerun()

    left_col, right_col = st.columns([1.02, 1.18], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-heading">👤 Demographics & Body Metrics</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age (years)", min_value=18, max_value=100, key="input_age")
                height = st.number_input("Height (cm)", min_value=100, max_value=240, step=1, key="input_height")
            with c2:
                gender = st.selectbox("Biological Sex", ["Female", "Male"], key="input_gender")
                weight = st.number_input("Weight (kg)", min_value=30, max_value=250, step=1, key="input_weight")

            bmi, bmi_label, bmi_pill = compute_bmi(height, weight)
            st.markdown(
                f'<div style="margin-top:0.2rem;">Computed BMI: <strong>{bmi:.1f} kg/m²</strong> '
                f'<span class="pill {bmi_pill}">{bmi_label}</span></div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown('<div class="section-heading">🩺 Blood Pressure & Lab Biomarkers</div>', unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                ap_hi = st.number_input("Systolic BP — ap_hi (mmHg)", min_value=60, max_value=260, step=1, key="input_ap_hi")
                cholesterol = st.selectbox(
                    "Cholesterol Level",
                    ["Normal", "Above normal", "Well above normal"],
                    key="input_cholesterol",
                )
            with b2:
                ap_lo = st.number_input("Diastolic BP — ap_lo (mmHg)", min_value=30, max_value=180, step=1, key="input_ap_lo")
                gluc = st.selectbox(
                    "Glucose Level",
                    ["Normal", "Above normal", "Well above normal"],
                    key="input_gluc",
                )

            bp_stage, bp_pill = classify_bp(ap_hi, ap_lo)
            pulse_pressure = ap_hi - ap_lo
            st.markdown(
                f'<div style="margin-top:0.2rem;">BP Stage (informational): '
                f'<span class="pill {bp_pill}">{bp_stage}</span> '
                f'&nbsp;·&nbsp; Pulse Pressure: <strong>{pulse_pressure} mmHg</strong></div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown('<div class="section-heading">🏃 Lifestyle Factors</div>', unsafe_allow_html=True)
            l1, l2, l3 = st.columns(3)
            with l1:
                smoke = st.selectbox("Smokes?", ["No", "Yes"], key="input_smoke")
            with l2:
                alco = st.selectbox("Alcohol intake?", ["No", "Yes"], key="input_alco")
            with l3:
                active = st.selectbox("Physically active?", ["Yes", "No"], key="input_active")

    current_profile = {
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol,
        "gluc": gluc,
        "smoke": smoke,
        "alco": alco,
        "active": active,
    }

    with right_col:
        if ap_hi <= ap_lo:
            st.error(
                "Invalid blood pressure reading: Systolic blood pressure (`ap_hi`) "
                "must be strictly greater than Diastolic blood pressure (`ap_lo`)."
            )
            return

        row_df = encode_input_row(current_profile)
        pred_class = int(model.predict(row_df)[0])
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else 1
        pos_prob = float(model.predict_proba(row_df)[0][pos_idx])

        if pos_prob < 0.35:
            banner_cls, tier_label, tier_pill = "result-low", "Low Model Score", "pill-green"
        elif pos_prob < 0.65:
            banner_cls, tier_label, tier_pill = "result-moderate", "Moderate Model Score", "pill-amber"
        else:
            banner_cls, tier_label, tier_pill = "result-high", "Elevated Model Score", "pill-rose"

        pred_title = (
            "Cardiovascular Disease Predicted (Class 1)"
            if pred_class == 1
            else "No Cardiovascular Disease Predicted (Class 0)"
        )
        model_name = info.get("model_name", "Random Forest")

        st.markdown(
            f"""
            <div class="result-banner {banner_cls}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <span class="pill {tier_pill}">{tier_label}</span>
                        <h3 style="margin:0.4rem 0 0.2rem 0; color:#0F172A;">{pred_title}</h3>
                        <div style="font-size:0.88rem; color:#334155;">
                            Model: <strong>{model_name}</strong> &nbsp;·&nbsp;
                            Estimated Class-1 Score: <strong>{pos_prob:.1%}</strong>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        g_col, k_col = st.columns([1.05, 1.0], gap="medium")
        with g_col:
            st.plotly_chart(build_risk_gauge(pos_prob), width="stretch", config={"displayModeBar": False})

        with k_col:
            map_val = (ap_hi + 2 * ap_lo) / 3.0
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                st.markdown(
                    f"""
                    <div class="kpi-box">
                        <div class="kpi-label">Blood Pressure</div>
                        <div class="kpi-value">{ap_hi}/{ap_lo}</div>
                        <div class="kpi-sub">mmHg · {bp_stage}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r1c2:
                st.markdown(
                    f"""
                    <div class="kpi-box">
                        <div class="kpi-label">Body Mass Index</div>
                        <div class="kpi-value">{bmi:.1f}</div>
                        <div class="kpi-sub">kg/m² · {bmi_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                st.markdown(
                    f"""
                    <div class="kpi-box">
                        <div class="kpi-label">Mean Arterial Pressure</div>
                        <div class="kpi-value">{map_val:.0f}</div>
                        <div class="kpi-sub">mmHg (approx. 70–100 norm)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r2c2:
                active_flags = []
                if ap_hi >= 130 or ap_lo >= 80:
                    active_flags.append("Elevated BP")
                if cholesterol != "Normal":
                    active_flags.append("Cholesterol")
                if gluc != "Normal":
                    active_flags.append("Glucose")
                if smoke == "Yes":
                    active_flags.append("Smoking")
                if active == "No":
                    active_flags.append("Inactive")
                if bmi >= 25.0:
                    active_flags.append("High BMI")
                flag_summary = ", ".join(active_flags[:3]) + ("…" if len(active_flags) > 3 else "")
                if not active_flags:
                    flag_summary = "No elevated lifestyle flags"
                st.markdown(
                    f"""
                    <div class="kpi-box">
                        <div class="kpi-label">Risk Factors Present</div>
                        <div class="kpi-value">{len(active_flags)} / 6</div>
                        <div class="kpi-sub">{flag_summary}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("📈 Systolic BP Sensitivity Explorer (What-If Simulation)", expanded=True):
            st.caption(
                "Holds all other current inputs fixed and varies Systolic BP (`ap_hi`) to illustrate "
                "how strongly blood pressure drives the Random Forest prediction (~35.4% global feature importance)."
            )
            st.plotly_chart(
                build_bp_sensitivity_chart(model, row_df, ap_hi, ap_lo),
                width="stretch",
                config={"displayModeBar": False},
            )

        medians = meta.get("numeric_medians", {})
        if medians:
            with st.expander("⚖️ Input vs. Training Cohort Medians", expanded=False):
                comp_rows = []
                for col_key, label in [
                    ("age", "Age (yrs)"),
                    ("ap_hi", "Systolic BP (mmHg)"),
                    ("ap_lo", "Diastolic BP (mmHg)"),
                    ("weight", "Weight (kg)"),
                    ("height", "Height (cm)"),
                ]:
                    val = float(current_profile[col_key])
                    med = float(medians.get(col_key, val))
                    diff = val - med
                    comp_rows.append(
                        {
                            "Measurement": label,
                            "Current Input": round(val, 1),
                            "Training Median": round(med, 1),
                            "Difference": f"{diff:+.1f}",
                        }
                    )
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


def render_benchmarks_tab(model_df: pd.DataFrame, cv_df: pd.DataFrame) -> None:
    st.markdown("### Model Evaluation & Cross-Validation Selection")
    st.caption(
        "Metrics loaded directly from `artifacts/model_results.csv` and "
        "`artifacts/cross_validation_results.csv` generated by `Cardiovascular_Disease_70K_Final.ipynb`."
    )

    if model_df.empty and cv_df.empty:
        st.info("Benchmark CSV files were not found in `artifacts/`.")
        return

    full_df = model_df[model_df["Group"] == "Full"].copy() if not model_df.empty else pd.DataFrame()
    sampled_df = model_df[model_df["Group"] == "Sampled"].copy() if not model_df.empty else pd.DataFrame()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Models Evaluated", len(model_df) if not model_df.empty else 0, "7 Full · 2 Sampled")
    with k2:
        if not cv_df.empty:
            top_cv = cv_df.sort_values("CV_ROC_AUC_mean", ascending=False).iloc[0]
            st.metric("CV Winner", top_cv["Model"], f"ROC-AUC {top_cv['CV_ROC_AUC_mean']:.4f}")
    with k3:
        if not full_df.empty:
            top_test = full_df.sort_values("ROC_AUC", ascending=False).iloc[0]
            st.metric("Highest Test ROC-AUC", top_test["Model"], f"{top_test['ROC_AUC']:.4f}")
    with k4:
        if not full_df.empty:
            rf_row = full_df[full_df["Model"] == "Random Forest"]
            if not rf_row.empty:
                st.metric("Deployed Model Accuracy", f"{rf_row.iloc[0]['Accuracy']:.2%}", f"F1 {rf_row.iloc[0]['F1']:.3f}")

    st.markdown("---")

    col_left, col_right = st.columns([1.2, 1.0], gap="large")

    with col_left:
        st.markdown("#### Full Test-Set Model Comparison (80:20 Stratified Split)")
        if not full_df.empty:
            metrics_to_plot = st.multiselect(
                "Metrics to compare",
                ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                default=["Accuracy", "F1", "ROC_AUC"],
            )
            if metrics_to_plot:
                plot_df = full_df.sort_values("ROC_AUC", ascending=True)
                fig = go.Figure()
                palette = {
                    "Accuracy": "#0F172A",
                    "Precision": "#3B82F6",
                    "Recall": "#10B981",
                    "F1": "#F59E0B",
                    "ROC_AUC": "#D92D4B",
                }
                for m in metrics_to_plot:
                    fig.add_trace(
                        go.Bar(
                            y=plot_df["Model"],
                            x=plot_df[m],
                            name=m,
                            orientation="h",
                            marker_color=palette.get(m, "#64748B"),
                            hovertemplate=f"%{{y}}<br>{m}: %{{x:.4f}}<extra></extra>",
                        )
                    )
                fig.update_layout(
                    barmode="group",
                    height=380,
                    xaxis=dict(range=[0.55, 0.85], title="Score"),
                    margin=dict(l=10, r=10, t=20, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with col_right:
        st.markdown("#### 3-Fold Stratified CV Selection (20,000-Row Sample)")
        if not cv_df.empty:
            cv_sorted = cv_df.sort_values("CV_ROC_AUC_mean", ascending=True)
            fig_cv = go.Figure(
                go.Bar(
                    y=cv_sorted["Model"],
                    x=cv_sorted["CV_ROC_AUC_mean"],
                    error_x=dict(type="data", array=cv_sorted["CV_ROC_AUC_std"], visible=True, color="#0F172A"),
                    orientation="h",
                    marker_color=[
                        "#D92D4B" if m == "Random Forest" else "#94A3B8" for m in cv_sorted["Model"]
                    ],
                    hovertemplate="%{y}<br>CV ROC-AUC: %{x:.4f}<extra></extra>",
                )
            )
            fig_cv.update_layout(
                height=380,
                xaxis=dict(range=[0.74, 0.81], title="Mean CV ROC-AUC (± 1 SD)"),
                margin=dict(l=10, r=10, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_cv, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Detailed Benchmark Tables")
    t1, t2 = st.tabs(["Full Test Set (14,000 rows)", "Sampled & CV Results"])
    with t1:
        if not full_df.empty:
            disp = full_df.sort_values("ROC_AUC", ascending=False).copy()
            for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
                disp[col] = disp[col].map(lambda x: f"{x:.4f}")
            st.dataframe(disp.drop(columns=["Group"]), width="stretch", hide_index=True)
    with t2:
        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("**Sampled Models (20k train / 5k test)**")
            if not sampled_df.empty:
                s_disp = sampled_df.copy()
                for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
                    s_disp[col] = s_disp[col].map(lambda x: f"{x:.4f}")
                st.dataframe(s_disp.drop(columns=["Group"]), width="stretch", hide_index=True)
        with c_b:
            st.markdown("**3-Fold CV ROC-AUC**")
            if not cv_df.empty:
                c_disp = cv_df.sort_values("CV_ROC_AUC_mean", ascending=False).copy()
                c_disp["CV_ROC_AUC_mean"] = c_disp["CV_ROC_AUC_mean"].map(lambda x: f"{x:.4f}")
                c_disp["CV_ROC_AUC_std"] = c_disp["CV_ROC_AUC_std"].map(lambda x: f"{x:.4f}")
                st.dataframe(c_disp, width="stretch", hide_index=True)


def render_insights_tab(meta: dict) -> None:
    st.markdown("### Feature Importances & Pipeline Architecture")
    st.caption(
        "Inspected live from `artifacts/best_cardio_model.joblib` (Random Forest scikit-learn Pipeline)."
    )

    view_mode = st.radio(
        "Feature Importance Granularity",
        ["Grouped by Original 11 Input Features", "Detailed 19 Encoded Pipeline Features"],
        horizontal=True,
    )

    if view_mode.startswith("Grouped"):
        imp_df = meta.get("grouped_importances", pd.DataFrame())
        y_col = "Label"
    else:
        imp_df = meta.get("encoded_importances", pd.DataFrame())
        y_col = "Encoded Feature"

    if not imp_df.empty:
        plot_imp = imp_df.sort_values("Importance", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=plot_imp["Importance"] * 100.0,
                y=plot_imp[y_col],
                orientation="h",
                marker_color="#D92D4B",
                text=[f"{v:.1f}%" for v in plot_imp["Importance"] * 100.0],
                textposition="outside",
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            height=420 if view_mode.startswith("Grouped") else 540,
            xaxis_title="Gini Feature Importance (%)",
            xaxis=dict(range=[0, max(plot_imp["Importance"] * 100.0) * 1.18]),
            margin=dict(l=10, r=30, t=15, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Preprocessing Pipeline (`prep`)")
        st.markdown(
            """
            1. **Age Normalization**: Raw dataset `age` (days) converted to `years` (`age / 365.25`) before fitting.
            2. **Numeric Pipeline** (`age`, `height`, `weight`, `ap_hi`, `ap_lo`):
               - `SimpleImputer(strategy="median")`
               - `StandardScaler()`
            3. **Categorical Pipeline** (`gender`, `cholesterol`, `gluc`, `smoke`, `alco`, `active`):
               - `SimpleImputer(strategy="most_frequent")`
               - `OneHotEncoder(handle_unknown="ignore")`
            4. **Data Integrity**: Duplicate rows dropped, `id` column removed, and all transformers fit strictly inside the 80:20 stratified training split (`random_state=42`).
            """
        )

    with c2:
        st.markdown("#### Classifier Hyperparameters (`model`)")
        rf_params = meta.get("rf_params", {})
        if rf_params:
            display_keys = [
                "n_estimators",
                "criterion",
                "max_depth",
                "min_samples_leaf",
                "min_samples_split",
                "max_features",
                "bootstrap",
                "random_state",
            ]
            param_rows = [{"Parameter": k, "Value": str(rf_params.get(k))} for k in display_keys]
            st.dataframe(pd.DataFrame(param_rows), width="stretch", hide_index=True)

    st.markdown("#### Full Notebook Scope (`Cardiovascular_Disease_70K_Final.ipynb`)")
    st.markdown(
        """
        Beyond the deployed Random Forest classifier, the training notebook explores:
        - **Supervised Classification & Ensembles**: Logistic Regression (L1/L2), Decision Tree, Random Forest, Bagging, AdaBoost, HistGradientBoosting, plus sampled KNN & Linear SVM.
        - **Educational Regression Baselines**: Multiple Linear Regression, Lasso (`alpha=0.01`), and Ridge (`alpha=1.0`) thresholded at `0.5`.
        - **Kernel SVM Comparison (Sampled)**: Linear, RBF, Polynomial (`degree=3`), Sigmoid, and a custom Exponential kernel.
        - **Unsupervised Learning**: PCA (components for 95% explained variance), K-Means (`k=2..6` with Elbow & Silhouette analysis), and DBSCAN clustering (`eps=2.0`, `min_samples=10`).
        """
    )


def render_about_tab() -> None:
    st.markdown("### About the Cardiovascular Health Project")
    st.markdown(
        """
        **CardioScope** is an interactive Streamlit interface built around the public Kaggle **70,000-record Cardiovascular Disease dataset** (`cardio_train.csv`).
        The goal is to demonstrate an end-to-end machine-learning pipeline — from exploratory analysis and preprocessing to cross-validated model selection and interactive deployment.
        """
    )

    st.markdown("#### Input Feature Reference & Dataset Encodings")
    schema_df = pd.DataFrame(
        [
            ("age", "Numeric (years)", "Converted from days (`age / 365.25`) in the notebook"),
            ("gender", "Categorical (1 / 2)", "1 = Female, 2 = Male"),
            ("height", "Numeric (cm)", "Standing height in centimeters"),
            ("weight", "Numeric (kg)", "Body weight in kilograms"),
            ("ap_hi", "Numeric (mmHg)", "Systolic blood pressure"),
            ("ap_lo", "Numeric (mmHg)", "Diastolic blood pressure"),
            ("cholesterol", "Ordinal/Cat (1 / 2 / 3)", "1 = Normal, 2 = Above normal, 3 = Well above normal"),
            ("gluc", "Ordinal/Cat (1 / 2 / 3)", "1 = Normal, 2 = Above normal, 3 = Well above normal"),
            ("smoke", "Binary (0 / 1)", "0 = No, 1 = Yes"),
            ("alco", "Binary (0 / 1)", "0 = No, 1 = Yes"),
            ("active", "Binary (0 / 1)", "0 = No, 1 = Yes"),
        ],
        columns=["Feature", "Type / Codes", "Description"],
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)

    st.markdown("#### Important Limitations & Educational Disclaimer")
    st.warning(
        "This application is strictly for academic learning and ML demonstration. "
        "It is **not** a medical device, does **not** diagnose cardiovascular disease, "
        "and must **not** be used for clinical, treatment, or emergency-care decisions. "
        "The displayed probability is an uncalibrated Random Forest class score derived from observational dataset patterns "
        "(which also contain unclipped blood-pressure outliers in raw training records)."
    )


# ---------------------------------------------------------------------------
# Sidebar & Main App
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    try:
        model, info = load_model_and_info()
    except Exception as exc:
        st.error(f"Could not initialize the model: {exc}")
        st.stop()

    model_df, cv_df = load_benchmark_tables()
    meta = extract_pipeline_metadata(model)

    with st.sidebar:
        st.markdown("## 🫀 CardioScope")
        st.caption("70,000-Record Cardiovascular ML Demo")
        st.markdown("---")
        st.markdown("**Active Artifact**")
        st.markdown(
            f"- **Model**: {info.get('model_name', 'Random Forest')}\n"
            f"- **Target**: `{info.get('target', 'cardio')}` (0 / 1)\n"
            f"- **Selection**: 3-fold Stratified CV\n"
            f"- **CV ROC-AUC**: `0.7973 ± 0.0016`\n"
            f"- **Test Accuracy**: `73.07%`"
        )
        st.markdown("---")
        st.markdown("**Quick Guide**")
        st.caption(
            "Use the **Risk Assessment** tab to test presets or customize vitals, "
            "and inspect full model comparisons in **Model Benchmarks**."
        )
        st.markdown("---")
        st.caption("Educational demonstration only. Not for clinical use.")

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-kicker">Educational ML Demonstration · 70K Dataset</div>
            <div class="hero-title">Cardiovascular Disease Risk Explorer</div>
            <p class="hero-subtitle">
                Interactive risk-scoring interface powered by a cross-validated scikit-learn Random Forest pipeline,
                live blood-pressure sensitivity simulation, and full model benchmark analytics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-bar">
            <strong>Educational Use Only:</strong> This tool demonstrates machine-learning classification on observational data.
            It is not a diagnostic medical device and must not guide medical treatment or emergency decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_bench, tab_insights, tab_about = st.tabs(
        [
            "🫀 Risk Assessment",
            "📊 Model Benchmarks",
            "🧠 Feature Insights & Pipeline",
            "ℹ️ About & Disclaimer",
        ]
    )

    with tab_predict:
        render_risk_tab(model, info, meta)

    with tab_bench:
        render_benchmarks_tab(model_df, cv_df)

    with tab_insights:
        render_insights_tab(meta)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
