"""
Lung Cancer Risk Prediction — Live Clinical Screening Triage Demo
Fundamentals of Machine Learning | Institute of Digital Technology (CADT)

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "lung_cancer_dataset.csv"

AGE_BINS = [17, 39, 59, 79, 100]
AGE_LABELS = ["18-39", "40-59", "60-79", "80-100"]

MODEL_SPECS = {
    "Random Forest": {
        "file": "best_model.joblib",
        "is_pipeline": True,
        "owner": "Roth Thavrak",
        "badge": "Recommended • Best ROC-AUC (0.7604)",
        "summary": (
            "Ensemble of 300 regularized decision trees (max_depth=15, min_samples_split=10, min_samples_leaf=10). "
            "Delivers the strongest probability ranking (0.7604 ROC-AUC), highest F1-Score (0.8255), and high Recall (90.25%) "
            "for early clinical triage."
        ),
    },
    "Decision Tree": {
        "file": "best_decision_tree_model.joblib",
        "is_pipeline": False,
        "owner": "Prak Viriyakbott",
        "badge": "Most Explainable • Depth-5 Rules",
        "summary": (
            "Single pruned decision tree (max_depth=5, entropy criterion). Matches Random Forest "
            "in F1-Score (0.8249) and Accuracy (0.7381) with zero overfitting and transparent Yes/No rules."
        ),
    },
    "SVM (Linear)": {
        "file": "best_svm_model.joblib",
        "is_pipeline": False,
        "owner": "Saroeun Vannreach",
        "badge": "High Recall (0.9041)",
        "summary": (
            "Calibrated LinearSVC (Platt scaling via 5-fold CV). Achieves high sensitivity "
            "(90.41% Recall) and 0.8198 F1-Score for catching high-risk patients."
        ),
    },
    "Logistic Regression": {
        "file": "best_logistic_regression_model.joblib",
        "is_pipeline": False,
        "owner": "Ty Sokheng",
        "badge": "Highest Recall (0.9376)",
        "summary": (
            "L2-regularized linear classifier (C=0.001, lbfgs). Ultra-fast with zero overfitting, "
            "direct coefficient interpretability, and the highest Recall (93.76%) with 0.8251 F1-Score."
        ),
    },
    "Gaussian Naive Bayes": {
        "file": "best_gaussian_nb_model.joblib",
        "is_pipeline": False,
        "owner": "Tong Sokhan",
        "badge": "Probabilistic Baseline",
        "summary": (
            "Probabilistic classifier assuming conditional feature independence with tuned variance "
            "smoothing. Fast inference with balanced Precision (0.7727) and Recall (0.8145)."
        ),
    },
}

PRESETS = {
    "Low-Risk Profile (Slide Ex. 1)": {
        "age": 28,
        "gender": "Female",
        "pack_years": 2.0,
        "radon_exposure": "Low",
        "asbestos_exposure": "No",
        "secondhand_smoke_exposure": "No",
        "copd_diagnosis": "No",
        "alcohol_consumption": "Moderate",
        "family_history": "No",
    },
    "High-Risk Profile (Slide Ex. 2)": {
        "age": 68,
        "gender": "Male",
        "pack_years": 65.0,
        "radon_exposure": "High",
        "asbestos_exposure": "Yes",
        "secondhand_smoke_exposure": "Yes",
        "copd_diagnosis": "Yes",
        "alcohol_consumption": "Heavy",
        "family_history": "Yes",
    },
    "Borderline / Moderate Profile": {
        "age": 56,
        "gender": "Male",
        "pack_years": 28.0,
        "radon_exposure": "Medium",
        "asbestos_exposure": "No",
        "secondhand_smoke_exposure": "Yes",
        "copd_diagnosis": "No",
        "alcohol_consumption": "Moderate",
        "family_history": "Yes",
    },
}

DUMMY_BASELINE = {
    "Model": "Dummy Baseline (Most Frequent)",
    "Owner": "Tong Sokhan (Shared)",
    "Accuracy": 0.6873,
    "Precision": 0.6873,
    "Recall": 1.0000,
    "F1-Score": 0.8147,
    "ROC-AUC": 0.5000,
}


# ---------------------------------------------------------------------------
# Cached Loaders (No Training at Runtime)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading saved models...")
def load_artifacts():
    """Load saved preprocessor and all 5 pre-trained joblib models."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
        loaded_models = {}
        for name, spec in MODEL_SPECS.items():
            model_path = MODELS_DIR / spec["file"]
            loaded_models[name] = joblib.load(model_path)
    return preprocessor, loaded_models


@st.cache_data
def load_benchmark_results() -> pd.DataFrame:
    """Load each member's saved test evaluation CSV and prepend the baseline."""
    rows = [DUMMY_BASELINE]
    owner_map = {name: spec["owner"] for name, spec in MODEL_SPECS.items()}
    member_csvs = [
        "Prak_Viriyakbott_Decision_Tree_Result.csv",
        "Roth_Thavrak_Random_Forest.csv",
        "Saroeun_Vannreach_svm_results.csv",
        "Tong_Sokhan_Gaussian_NB_Result.csv",
        "Ty_Sokheng_logistic_regression_results.csv",
    ]
    for csv_name in member_csvs:
        csv_path = RESULTS_DIR / csv_name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            model_name = str(row["Model"])
            rows.append(
                {
                    "Model": model_name,
                    "Owner": owner_map.get(model_name, "Team"),
                    "Accuracy": float(row["Accuracy"]),
                    "Precision": float(row["Precision"]),
                    "Recall": float(row["Recall"]),
                    "F1-Score": float(row["F1-Score"]),
                    "ROC-AUC": float(row["ROC-AUC"]),
                }
            )
    bench_df = pd.DataFrame(rows)
    return bench_df.sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature Preparation & Inference Helpers
# ---------------------------------------------------------------------------
def compute_age_group(age_series: pd.Series) -> pd.Series:
    """Engineer age_group using the exact bins defined in 01_eda_preprocessing."""
    return pd.cut(
        age_series,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )


def prepare_raw_dataframe(df_in: pd.DataFrame) -> pd.DataFrame:
    """Normalize incoming DataFrame and add the engineered age_group feature."""
    df = df_in.copy()
    if "alcohol_consumption" in df.columns:
        df["alcohol_consumption"] = df["alcohol_consumption"].replace(
            {"None / Not Reported": np.nan, "None": np.nan, "": np.nan}
        )
    df["age"] = pd.to_numeric(df["age"], errors="coerce").clip(18, 100)
    df["pack_years"] = pd.to_numeric(df["pack_years"], errors="coerce").clip(0.0, 100.0)
    df["age_group"] = compute_age_group(df["age"])
    return df


def predict_with_model(
    model_name: str,
    df_features: pd.DataFrame,
    preprocessor,
    loaded_models: dict,
    threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run inference using saved joblib model(s) without retraining."""
    spec = MODEL_SPECS[model_name]
    model_obj = loaded_models[model_name]

    feature_names = preprocessor.get_feature_names_out()
    X_proc = pd.DataFrame(
        preprocessor.transform(df_features),
        columns=feature_names,
        index=df_features.index,
    )

    estimator = model_obj.named_steps["classifier"] if spec["is_pipeline"] else model_obj
    probs_all = estimator.predict_proba(X_proc)

    yes_idx = list(estimator.classes_).index("Yes")
    yes_probs = probs_all[:, yes_idx]
    preds = np.where(yes_probs >= threshold, "Yes", "No")
    return preds, yes_probs, X_proc


def get_model_feature_signals(
    model_name: str, loaded_models: dict, feature_names: list[str]
) -> tuple[pd.DataFrame, str]:
    """Extract global feature importance or signed linear weights for explanation."""
    spec = MODEL_SPECS[model_name]
    model_obj = loaded_models[model_name]
    estimator = model_obj.named_steps["classifier"] if spec["is_pipeline"] else model_obj

    clean_names = [
        f.replace("num__", "").replace("cat__", "").replace("_", " ")
        for f in feature_names
    ]

    if hasattr(estimator, "feature_importances_"):
        df_sig = pd.DataFrame(
            {
                "Feature": clean_names,
                "Value": estimator.feature_importances_,
                "Direction": "Importance",
            }
        ).sort_values("Value", ascending=False)
        return df_sig.head(8), "Gini / Entropy Feature Importance"

    if hasattr(estimator, "coef_"):
        coefs = estimator.coef_[0]
        df_sig = pd.DataFrame(
            {
                "Feature": clean_names,
                "Value": coefs,
                "AbsValue": np.abs(coefs),
                "Direction": np.where(coefs >= 0, "Increases Risk", "Lowers Risk"),
            }
        ).sort_values("AbsValue", ascending=False)
        return df_sig.head(8), "Linear Coefficient (Log-Odds / Margin)"

    if hasattr(estimator, "calibrated_classifiers_"):
        coefs = np.mean(
            [c.estimator.coef_[0] for c in estimator.calibrated_classifiers_], axis=0
        )
        df_sig = pd.DataFrame(
            {
                "Feature": clean_names,
                "Value": coefs,
                "AbsValue": np.abs(coefs),
                "Direction": np.where(coefs >= 0, "Increases Risk", "Lowers Risk"),
            }
        ).sort_values("AbsValue", ascending=False)
        return df_sig.head(8), "Mean Linear SVM Weight (5-Fold Calibrated)"

    if hasattr(estimator, "theta_"):
        yes_idx = list(estimator.classes_).index("Yes")
        no_idx = list(estimator.classes_).index("No")
        diff = estimator.theta_[yes_idx] - estimator.theta_[no_idx]
        df_sig = pd.DataFrame(
            {
                "Feature": clean_names,
                "Value": diff,
                "AbsValue": np.abs(diff),
                "Direction": np.where(diff >= 0, "Higher in Yes", "Higher in No"),
            }
        ).sort_values("AbsValue", ascending=False)
        return df_sig.head(8), "Class Mean Shift (Yes minus No)"

    return pd.DataFrame(), "Feature Signals"


def identify_patient_risk_factors(row: dict) -> list[tuple[str, str]]:
    """Summarize observable clinical/exposure factors for the active patient."""
    factors = []
    if row["pack_years"] >= 30:
        factors.append(("High Smoking History", f"{row['pack_years']:.1f} pack-years (strongest predictor)"))
    elif row["pack_years"] >= 10:
        factors.append(("Moderate Smoking History", f"{row['pack_years']:.1f} pack-years"))

    if row["age"] >= 60:
        factors.append(("Elevated Age Band", f"{row['age']} yrs (group {compute_age_group(pd.Series([row['age']])).iloc[0]})"))
    if row["radon_exposure"] == "High":
        factors.append(("High Radon Exposure", "Elevated environmental risk"))
    elif row["radon_exposure"] == "Medium":
        factors.append(("Medium Radon Exposure", "Moderate environmental exposure"))
    if row["asbestos_exposure"] == "Yes":
        factors.append(("Asbestos Exposure", "Occupational / environmental hazard"))
    if row["copd_diagnosis"] == "Yes":
        factors.append(("Prior COPD Diagnosis", "Chronic lung condition comorbidity"))
    if row["secondhand_smoke_exposure"] == "Yes":
        factors.append(("Secondhand Smoke", "Passive smoke exposure reported"))
    if row["family_history"] == "Yes":
        factors.append(("Family History", "Genetic / familial predisposition"))
    if row["alcohol_consumption"] == "Heavy":
        factors.append(("Heavy Alcohol Use", "Lifestyle risk cofactor"))
    return factors


def init_session_state():
    """Initialize widget defaults to Low-Risk or High-Risk preset."""
    defaults = PRESETS["High-Risk Profile (Slide Ex. 2)"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name: str):
    """Apply a preset profile into Streamlit session state."""
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val


# ---------------------------------------------------------------------------
# Page Config & Custom Clinical Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Lung Cancer Risk Triage | ML Demo",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0B2E28 0%, #114B40 60%, #156154 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        border-left: 6px solid #34D399;
    }
    .hero-kicker {
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #A7F3D0;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #D1FAE5;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .result-card-high {
        background: #FEF2F2;
        border: 1.5px solid #FCA5A5;
        border-left: 8px solid #DC2626;
        border-radius: 10px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .result-card-low {
        background: #ECFDF5;
        border: 1.5px solid #6EE7B7;
        border-left: 8px solid #059669;
        border-radius: 10px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .result-label {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .result-headline-high {
        font-size: 1.35rem;
        font-weight: 800;
        color: #991B1B;
        margin: 0 0 0.35rem 0;
    }
    .result-headline-low {
        font-size: 1.35rem;
        font-weight: 800;
        color: #065F46;
        margin: 0 0 0.35rem 0;
    }
    .gauge-track {
        width: 100%;
        height: 14px;
        background: #E5E7EB;
        border-radius: 999px;
        overflow: hidden;
        position: relative;
        margin: 0.45rem 0 0.25rem 0;
    }
    .age-pill {
        display: inline-block;
        background: #E6F4F1;
        color: #0F3D36;
        border: 1px solid #99D5C9;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    init_session_state()
    preprocessor, loaded_models = load_artifacts()
    bench_df = load_benchmark_results()

    # Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-kicker">Fundamentals of Machine Learning • CADT Institute of Digital Technology</div>
            <h1 class="hero-title">Lung Cancer Risk Prediction — Early Screening Triage</h1>
            <p class="hero-sub">
                Live inference powered by pre-trained <code>joblib</code> pipelines (50,000-patient cohort, 80/20 stratified split)
                to prioritize patients for urgent low-dose CT screening.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("Demo Controls")
        selected_model = st.selectbox(
            "Active Prediction Model",
            options=list(MODEL_SPECS.keys()),
            index=0,
            help="Defaults to the team's recommended Random Forest pipeline.",
        )
        spec = MODEL_SPECS[selected_model]
        st.caption(f"**Owner:** {spec['owner']}  \n**Status:** {spec['badge']}")
        st.info(spec["summary"])

        st.divider()
        st.subheader("Presentation Quick Presets")
        st.caption("Click a preset from Slide 13 to populate the patient form:")
        for preset_label in PRESETS:
            if st.button(preset_label, width="stretch"):
                apply_preset(preset_label)
                st.rerun()

        st.divider()
        threshold = st.slider(
            "Triage Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower thresholds catch more positive cases (higher Recall) at the cost of more precautionary flags.",
        )
        st.caption(
            "Loaded from `models/` without retraining. "
            "In clinical screening, missing a positive case (False Negative) is costlier than a follow-up scan."
        )

    tab_live, tab_compare, tab_batch = st.tabs(
        [
            "🩺 Live Patient Screening",
            "📊 Model Comparison & Trade-Offs",
            "📁 Batch CSV Triage",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Live Patient Screening
    # -----------------------------------------------------------------------
    with tab_live:
        col_form, col_output = st.columns([1.05, 1.25], gap="large")

        with col_form:
            st.subheader("Patient Clinical & Exposure Profile")
            st.caption("Enter demographics, smoking history, and environmental/medical risk factors.")

            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age (years)", min_value=18, max_value=100, key="age")
                age_grp = str(compute_age_group(pd.Series([age])).iloc[0])
                st.markdown(
                    f'<span class="age-pill">Engineered age_group: {age_grp}</span>',
                    unsafe_allow_html=True,
                )
            with c2:
                gender = st.selectbox("Gender", options=["Female", "Male"], key="gender")

            pack_years = st.slider(
                "Smoking History (Pack-Years)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="pack_years",
                help="Packs smoked per day × years smoked. Top predictor in EDA and tree models.",
            )

            st.markdown("##### Environmental & Medical History")
            c3, c4 = st.columns(2)
            with c3:
                radon_exposure = st.selectbox(
                    "Radon Exposure",
                    options=["Low", "Medium", "High"],
                    key="radon_exposure",
                )
                asbestos_exposure = st.selectbox(
                    "Asbestos Exposure",
                    options=["No", "Yes"],
                    key="asbestos_exposure",
                )
                secondhand_smoke = st.selectbox(
                    "Secondhand Smoke Exposure",
                    options=["No", "Yes"],
                    key="secondhand_smoke_exposure",
                )
            with c4:
                copd_diagnosis = st.selectbox(
                    "COPD Diagnosis",
                    options=["No", "Yes"],
                    key="copd_diagnosis",
                )
                family_history = st.selectbox(
                    "Family History of Lung Cancer",
                    options=["No", "Yes"],
                    key="family_history",
                )
                alcohol_consumption = st.selectbox(
                    "Alcohol Consumption",
                    options=["Moderate", "Heavy", "None / Not Reported"],
                    key="alcohol_consumption",
                )

            if alcohol_consumption == "None / Not Reported":
                st.caption(
                    "Note: In the shared training pipeline, missing/`None` alcohol entries are "
                    "mode-imputed to `Heavy` (documented as a pipeline limitation on Slide 12)."
                )

        # Build input DataFrame and run prediction
        patient_raw = {
            "age": age,
            "gender": gender,
            "pack_years": pack_years,
            "radon_exposure": radon_exposure,
            "asbestos_exposure": asbestos_exposure,
            "secondhand_smoke_exposure": secondhand_smoke,
            "copd_diagnosis": copd_diagnosis,
            "alcohol_consumption": alcohol_consumption,
            "family_history": family_history,
        }
        patient_df = prepare_raw_dataframe(pd.DataFrame([patient_raw]))
        preds, probs, _ = predict_with_model(
            selected_model, patient_df, preprocessor, loaded_models, threshold=threshold
        )
        pred_label = preds[0]
        prob_yes = float(probs[0])
        prob_no = 1.0 - prob_yes
        is_high_risk = pred_label == "Yes"

        with col_output:
            st.subheader("Screening Assessment & Triage Guidance")

            if is_high_risk:
                st.markdown(
                    f"""
                    <div class="result-card-high">
                        <div class="result-label" style="color:#B91C1C;">Predicted Class: YES (High Risk)</div>
                        <p class="result-headline-high">Priority Low-Dose CT Screening Referral</p>
                        <p style="margin:0;color:#7F1D1D;font-size:0.93rem;">
                            Estimated lung cancer risk probability is <strong>{prob_yes * 100:.1f}%</strong>
                            (above the {threshold * 100:.0f}% triage threshold). Clinician should prioritize
                            diagnostic follow-up and low-dose CT imaging.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                bar_color = "#DC2626"
            else:
                st.markdown(
                    f"""
                    <div class="result-card-low">
                        <div class="result-label" style="color:#047857;">Predicted Class: NO (Low Risk)</div>
                        <p class="result-headline-low">Standard Preventive Guidance</p>
                        <p style="margin:0;color:#064E3B;font-size:0.93rem;">
                            Estimated lung cancer risk probability is <strong>{prob_yes * 100:.1f}%</strong>
                            (below the {threshold * 100:.0f}% triage threshold). Routine preventive counseling
                            and standard periodic checkups are recommended.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                bar_color = "#059669"

            # Risk Gauge Bar
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#374151;font-weight:600;">
                    <span>0% (No Risk)</span>
                    <span>Threshold: {threshold * 100:.0f}%</span>
                    <span>100% (High Risk)</span>
                </div>
                <div class="gauge-track">
                    <div style="width:{prob_yes * 100:.1f}%;height:100%;background:{bar_color};border-radius:999px;"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Probability (Yes)", f"{prob_yes * 100:.1f}%")
            m2.metric("Low-Risk Probability (No)", f"{prob_no * 100:.1f}%")
            m3.metric("Active Model", selected_model)

            # Patient Risk Factors Summary
            st.markdown("##### Key Patient Risk Drivers")
            risk_factors = identify_patient_risk_factors(patient_raw)
            if risk_factors:
                factor_cols = st.columns(2)
                for idx, (title, detail) in enumerate(risk_factors):
                    with factor_cols[idx % 2]:
                        st.markdown(f"- **{title}:** {detail}")
            else:
                st.success("No major elevated smoking, clinical, or environmental risk factors reported.")

            # All 5 Models Consensus
            with st.expander("Compare All 5 Team Models on This Patient", expanded=True):
                consensus_rows = []
                for mname, mspec in MODEL_SPECS.items():
                    mpred, mprob, _ = predict_with_model(
                        mname, patient_df, preprocessor, loaded_models, threshold=threshold
                    )
                    consensus_rows.append(
                        {
                            "Model": mname,
                            "Owner": mspec["owner"],
                            "Prediction": "High Risk (Yes)" if mpred[0] == "Yes" else "Low Risk (No)",
                            "Risk Probability": f"{mprob[0] * 100:.1f}%",
                        }
                    )
                st.dataframe(
                    pd.DataFrame(consensus_rows),
                    width="stretch",
                    hide_index=True,
                )

        # Bottom Explanation Section
        st.divider()
        st.subheader(f"What Drives {selected_model}? (Global Model Explainability)")
        sig_df, sig_subtitle = get_model_feature_signals(
            selected_model, loaded_models, list(preprocessor.get_feature_names_out())
        )
        if not sig_df.empty:
            chart = (
                alt.Chart(sig_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Value:Q", title=sig_subtitle),
                    y=alt.Y("Feature:N", sort="-x", title="Preprocessed Feature"),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Importance", "Increases Risk", "Lowers Risk", "Higher in Yes", "Higher in No"],
                            range=["#0E7C66", "#DC2626", "#2563EB", "#DC2626", "#2563EB"],
                        ),
                        legend=alt.Legend(title="Signal"),
                    ),
                    tooltip=["Feature", alt.Tooltip("Value:Q", format=".4f"), "Direction"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")

    # -----------------------------------------------------------------------
    # TAB 2: Model Comparison & Trade-Offs
    # -----------------------------------------------------------------------
    with tab_compare:
        st.subheader("Side-by-Side Test Set Benchmark (10,000 Held-Out Patients)")
        st.caption(
            "Loaded directly from each team member's saved results CSV in `results/` "
            "plus the shared `DummyClassifier` baseline."
        )

        st.dataframe(
            bench_df.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                }
            ).highlight_max(
                subset=["Accuracy", "Precision", "F1-Score", "ROC-AUC"],
                props="background-color: #D1FAE5; color: #064E3B; font-weight: 700;",
            ),
            width="stretch",
            hide_index=True,
        )

        melted = bench_df.melt(
            id_vars=["Model", "Owner"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        comp_chart = (
            alt.Chart(melted)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Metric:N", sort=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05])),
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                xOffset="Model:N",
                tooltip=["Model", "Owner", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(height=380)
        )
        st.altair_chart(comp_chart, width="stretch")

        c_rec, c_lim = st.columns(2, gap="large")
        with c_rec:
            st.markdown("#### Why Random Forest Is Recommended")
            st.markdown(
                """
                - **Best Probability Ranking:** Achieves the highest **ROC-AUC (0.7604)** and highest **F1-Score (0.8255)** across all 5 models.
                - **High Screening Sensitivity:** **90.25% Recall** minimizes missed positive patients while keeping stronger overall balance (0.7604 AUC) than Logistic Regression (0.7428 AUC) and GaussianNB (0.7344 AUC).
                - **Low Generalization Gap:** **0.7378 Accuracy** with low train/test gap (+0.0384), while **Decision Tree (Depth 5)** serves as the transparent rule-based runner-up (**0.8249 F1**, **0.7551 AUC**).
                """
            )
        with c_lim:
            st.markdown("#### Honest Limitations & Future Work")
            st.markdown(
                """
                - **Missing Alcohol Encoding:** 33.32% of `alcohol_consumption` entries were `NaN` (likely `"None"`) and imputed to `"Heavy"` in preprocessing; preserving `"None"` as an explicit category would reduce noise.
                - **Feature Ceiling (~0.76 AUC):** Survey/exposure history alone lacks CT imaging, spirometry (FEV1), or lab biomarkers.
                - **Class Imbalance (68.7% Yes):** Unweighted trees achieve ~90% Recall with lower specificity on `No` (~39%), making probability threshold calibration valuable per clinic capacity.
                """
            )

    # -----------------------------------------------------------------------
    # TAB 3: Batch CSV Triage
    # -----------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Patient Screening (CSV Upload)")
        st.caption(
            "Upload a CSV containing patient records (columns: `age`, `gender`, `pack_years`, "
            "`radon_exposure`, `asbestos_exposure`, `secondhand_smoke_exposure`, `copd_diagnosis`, "
            "`alcohol_consumption`, `family_history`) to score every patient at once."
        )

        col_up, col_sample = st.columns([2, 1])
        with col_up:
            uploaded_file = st.file_uploader("Upload patient CSV", type=["csv"])
        with col_sample:
            st.write("")
            st.write("")
            use_sample = st.button(
                "Load 15 Sample Patients from Dataset",
                width="stretch",
                disabled=not RAW_DATA_PATH.exists(),
            )

        batch_df = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_sample and RAW_DATA_PATH.exists():
            batch_df = pd.read_csv(RAW_DATA_PATH).sample(15, random_state=42)

        if batch_df is not None:
            required_cols = [
                "age",
                "gender",
                "pack_years",
                "radon_exposure",
                "asbestos_exposure",
                "secondhand_smoke_exposure",
                "copd_diagnosis",
                "alcohol_consumption",
                "family_history",
            ]
            missing_cols = [c for c in required_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
            else:
                prepared = prepare_raw_dataframe(batch_df[required_cols])
                b_preds, b_probs, _ = predict_with_model(
                    selected_model, prepared, preprocessor, loaded_models, threshold=threshold
                )
                out_df = batch_df.copy()
                out_df["predicted_risk"] = b_preds
                out_df["risk_probability_pct"] = (b_probs * 100).round(2)
                out_df["triage_action"] = np.where(
                    b_preds == "Yes",
                    "Priority Low-Dose CT Screening",
                    "Standard Preventive Guidance",
                )

                n_total = len(out_df)
                n_high = int((b_preds == "Yes").sum())
                b1, b2, b3 = st.columns(3)
                b1.metric("Patients Screened", n_total)
                b2.metric("High-Risk Flagged (Yes)", n_high)
                b3.metric("Low-Risk (No)", n_total - n_high)

                st.dataframe(out_df, width="stretch", hide_index=True)
                st.download_button(
                    label="Download Triaged Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="lung_cancer_triage_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
