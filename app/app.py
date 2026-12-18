"""
Lung Cancer Risk Prediction — Live Clinical Screening Triage Demo
Fundamentals of Machine Learning | Institute of Digital Technology (CADT)

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

from io import BytesIO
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

REQUIRED_FEATURES = [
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
OPTIONAL_DATASET_COLS = {"patient_id", "lung_cancer"}
ALLOWED_CATEGORICAL_VALUES = {
    "gender": {"Female", "Male"},
    "radon_exposure": {"Low", "Medium", "High"},
    "asbestos_exposure": {"Yes", "No"},
    "secondhand_smoke_exposure": {"Yes", "No"},
    "copd_diagnosis": {"Yes", "No"},
    "alcohol_consumption": {"Moderate", "Heavy", "None", "None / Not Reported"},
    "family_history": {"Yes", "No"},
}

MODEL_SPECS = {
    "Decision Tree": {
        "file": "best_model.joblib",
        "is_pipeline": True,
        "owner": "Prak Viriyakbott",
        "badge": "Recommended • Highest Accuracy (0.7381) & Explainable Rules",
        "summary": (
            "Single pruned decision tree (max_depth=5, entropy criterion, min_samples_leaf=50). "
            "Achieves the highest Accuracy (0.7381), strong Recall (89.76%) and F1-Score (0.8249), "
            "zero overfitting, and transparent Yes/No clinical rules."
        ),
    },
    "Random Forest": {
        "file": "best_random_forest_model.joblib",
        "is_pipeline": False,
        "owner": "Roth Thavrak",
        "badge": "Runner-Up • Highest ROC-AUC (0.7604)",
        "summary": (
            "Ensemble of 300 regularized decision trees (max_depth=15, min_samples_split=10, min_samples_leaf=10). "
            "Delivers the strongest probability ranking (0.7604 ROC-AUC), highest F1-Score (0.8255), and high Recall (90.25%) "
            "for early clinical triage."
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
def load_artifacts(cache_key: tuple[tuple[str, float], ...]):
    """Load saved preprocessor and all 5 pre-trained joblib models."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
        loaded_models = {}
        for name, spec in MODEL_SPECS.items():
            model_path = MODELS_DIR / spec["file"]
            loaded_models[name] = joblib.load(model_path)
    return preprocessor, loaded_models


def get_models_cache_key() -> tuple[tuple[str, float], ...]:
    """Return file mtimes so Streamlit invalidates cache when joblib files change."""
    files = ["preprocessor.joblib"] + [spec["file"] for spec in MODEL_SPECS.values()]
    return tuple(
        (fname, (MODELS_DIR / fname).stat().st_mtime)
        for fname in files
        if (MODELS_DIR / fname).exists()
    )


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
    for col in ALLOWED_CATEGORICAL_VALUES:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "alcohol_consumption" in df.columns:
        df["alcohol_consumption"] = df["alcohol_consumption"].replace(
            {"None / Not Reported": np.nan, "None": np.nan, "nan": np.nan, "": np.nan}
        )
    df["age"] = pd.to_numeric(df["age"], errors="coerce").clip(18, 100)
    df["pack_years"] = pd.to_numeric(df["pack_years"], errors="coerce").clip(0.0, 100.0)
    df["age_group"] = compute_age_group(df["age"])
    return df


def validate_csv_upload(uploaded_file) -> tuple[pd.DataFrame | None, list[str]]:
    """Strictly validate CSV file format, required features, and row values."""
    errors: list[str] = []

    if not uploaded_file.name.lower().endswith(".csv"):
        return None, ["Invalid file format: file must have a `.csv` extension."]

    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes or not raw_bytes.strip():
        return None, ["Invalid file format: uploaded CSV file is empty."]

    try:
        df = pd.read_csv(BytesIO(raw_bytes), keep_default_na=False, dtype=str)
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        return None, [f"Invalid CSV format — could not parse file: {exc}"]

    if df.empty or len(df) == 0:
        return None, ["Invalid CSV content: file contains headers only and 0 patient rows."]

    df.columns = [str(c).strip() for c in df.columns]
    if len(df.columns) != len(set(df.columns)):
        errors.append("Invalid CSV header: duplicate column names detected.")

    unnamed_cols = [c for c in df.columns if not c or c.startswith("Unnamed:")]
    if unnamed_cols:
        errors.append(f"Invalid CSV header: blank or unnamed columns detected ({', '.join(unnamed_cols)}).")

    missing_cols = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required feature columns: {', '.join(missing_cols)}.")

    unexpected_cols = [
        c for c in df.columns if c not in set(REQUIRED_FEATURES) | OPTIONAL_DATASET_COLS
    ]
    if unexpected_cols:
        errors.append(
            "Unexpected columns not matching dataset schema: "
            f"{', '.join(unexpected_cols)}."
        )

    if errors:
        return None, errors

    # Check completeness & domain constraints for all 9 required features
    for col in REQUIRED_FEATURES:
        series = df[col].astype(str).str.strip()
        empty_rows = df.index[series == ""].tolist()
        if empty_rows:
            sample_rows = ", ".join(str(r + 1) for r in empty_rows[:5])
            errors.append(
                f"Column `{col}` has {len(empty_rows)} blank/unfulfilled cell(s) (CSV data row(s): {sample_rows})."
            )

    if not errors:
        age_vals = pd.to_numeric(df["age"].str.strip(), errors="coerce")
        bad_age = df.index[age_vals.isna() | (age_vals < 18) | (age_vals > 100)].tolist()
        if bad_age:
            sample_rows = ", ".join(str(r + 1) for r in bad_age[:5])
            errors.append(
                f"Column `age` must be numeric between 18 and 100 ({len(bad_age)} invalid row(s): {sample_rows})."
            )

        pack_vals = pd.to_numeric(df["pack_years"].str.strip(), errors="coerce")
        bad_pack = df.index[pack_vals.isna() | (pack_vals < 0.0) | (pack_vals > 100.0)].tolist()
        if bad_pack:
            sample_rows = ", ".join(str(r + 1) for r in bad_pack[:5])
            errors.append(
                f"Column `pack_years` must be numeric between 0 and 100 ({len(bad_pack)} invalid row(s): {sample_rows})."
            )

        for col, allowed_vals in ALLOWED_CATEGORICAL_VALUES.items():
            vals = df[col].str.strip()
            invalid_mask = ~vals.isin(allowed_vals)
            if invalid_mask.any():
                bad_vals = sorted(vals[invalid_mask].unique().tolist())[:5]
                errors.append(
                    f"Column `{col}` contains invalid value(s) {bad_vals}. "
                    f"Allowed: {sorted(allowed_vals)}."
                )

    if errors:
        return None, errors

    return df, []


def predict_with_model(
    model_name: str,
    df_features: pd.DataFrame,
    preprocessor,
    loaded_models: dict,
    threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run inference using saved joblib model(s) without retraining."""
    model_obj = loaded_models[model_name]

    feature_names = preprocessor.get_feature_names_out()
    X_proc = pd.DataFrame(
        preprocessor.transform(df_features),
        columns=feature_names,
        index=df_features.index,
    )

    estimator = (
        model_obj.named_steps["classifier"]
        if hasattr(model_obj, "named_steps")
        else model_obj
    )
    probs_all = estimator.predict_proba(X_proc)

    yes_idx = list(estimator.classes_).index("Yes")
    yes_probs = probs_all[:, yes_idx]
    preds = np.where(yes_probs >= threshold, "Yes", "No")
    return preds, yes_probs, X_proc


def get_model_feature_signals(
    model_name: str, loaded_models: dict, feature_names: list[str]
) -> tuple[pd.DataFrame, str]:
    """Extract global feature importance or signed linear weights for explanation."""
    model_obj = loaded_models[model_name]
    estimator = (
        model_obj.named_steps["classifier"]
        if hasattr(model_obj, "named_steps")
        else model_obj
    )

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
    /* Executive clinical layout & theme-adaptive surfaces */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #07221D 0%, #0D3D34 55%, #115E50 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(52, 211, 153, 0.25);
        border-left: 6px solid #10B981;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .hero-kicker {
        font-size: 0.74rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #6EE7B7;
        font-weight: 700;
        margin-bottom: 0.28rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #D1FAE5;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(167, 243, 208, 0.3);
        color: #ECFDF5;
        padding: 0.45rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .result-card-high, .result-card-low {
        border-radius: 12px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.95rem;
        transition: all 0.25s ease;
    }
    .result-card-high {
        background: rgba(220, 38, 38, 0.11);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-left: 6px solid #EF4444;
    }
    .result-card-low {
        background: rgba(16, 185, 129, 0.11);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 6px solid #10B981;
    }
    .result-label-high {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #F87171;
        margin-bottom: 0.22rem;
    }
    .result-label-low {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #34D399;
        margin-bottom: 0.22rem;
    }
    .result-headline {
        font-size: 1.32rem;
        font-weight: 800;
        color: var(--text-color);
        margin: 0 0 0.35rem 0;
    }
    .result-body {
        margin: 0;
        color: var(--text-color);
        opacity: 0.9;
        font-size: 0.92rem;
        line-height: 1.45;
    }
    .gauge-wrap {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.95rem;
    }
    .gauge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: var(--text-color);
        opacity: 0.82;
        font-weight: 600;
    }
    .gauge-track {
        width: 100%;
        height: 12px;
        background: rgba(128, 128, 128, 0.25);
        border-radius: 999px;
        overflow: visible;
        position: relative;
        margin: 0.5rem 0 0.2rem 0;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.35s ease, background-color 0.25s ease;
    }
    .gauge-threshold {
        position: absolute;
        top: -5px;
        width: 3px;
        height: 22px;
        background: var(--text-color);
        border-radius: 2px;
        transition: left 0.25s ease;
    }
    .age-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-top: 0.25rem;
        white-space: nowrap;
    }
    .risk-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0 0.9rem 0;
    }
    .risk-chip {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 999px;
        padding: 0.28rem 0.72rem;
        font-size: 0.8rem;
        color: var(--text-color);
    }
    .rec-card {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-left: 5px solid #10B981;
        border-radius: 12px;
        padding: 1.05rem 1.3rem;
        margin-top: 0.6rem;
        color: var(--text-color);
    }
    .rec-card h4 {
        color: #34D399;
        margin-top: 0;
        margin-bottom: 0.5rem;
        font-size: 1.05rem;
    }
    .rec-card ul {
        margin-bottom: 0;
        padding-left: 1.2rem;
        line-height: 1.55;
    }
    .app-footer {
        margin-top: 2rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
        font-size: 0.8rem;
        color: var(--text-color);
        opacity: 0.65;
        text-align: center;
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
    preprocessor, loaded_models = load_artifacts(get_models_cache_key())
    bench_df = load_benchmark_results()

    # Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div>
                <div class="hero-kicker">Fundamentals of Machine Learning • CADT Institute of Digital Technology</div>
                <h1 class="hero-title">Lung Cancer Risk Prediction — Early Screening Triage</h1>
                <p class="hero-sub">
                    Live inference powered by pre-trained <code>joblib</code> models (50,000-patient cohort, 80/20 stratified split)
                    to prioritize patients for urgent low-dose CT screening.
                </p>
            </div>
            <div class="hero-badge">5 Models Loaded • Live Inference</div>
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
            help="Defaults to the team's recommended Decision Tree pipeline.",
        )
        spec = MODEL_SPECS[selected_model]
        st.caption(f"**Owner:** {spec['owner']}  \n**Status:** {spec['badge']}")
        st.info(spec["summary"])

        st.divider()
        st.subheader("Quick Patient Presets")
        st.caption("Click a preset to auto-fill the patient form:")
        for preset_label in PRESETS:
            if st.button(preset_label, width="stretch", key=f"sb_{preset_label}"):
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
            "Lower thresholds catch more positive cases; higher thresholds reduce false alarms."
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
        # Quick 1-click preset bar right on the main canvas
        p_cols = st.columns([0.9, 1, 1, 1], vertical_alignment="center")
        with p_cols[0]:
            st.markdown("**Quick Fill:**")
        for idx, preset_label in enumerate(PRESETS):
            short_label = preset_label.split(" (")[0]
            if p_cols[idx + 1].button(short_label, width="stretch", key=f"main_{preset_label}"):
                apply_preset(preset_label)
                st.rerun()

        col_form, col_output = st.columns([1.05, 1.25], gap="large")

        with col_form:
            with st.container(border=True):
                st.subheader("Patient Clinical & Exposure Profile")
                st.caption("Adjust sliders or tap options below — predictions update live.")

                c1, c2 = st.columns(2)
                with c1:
                    age = st.slider("Age (years)", min_value=18, max_value=100, key="age")
                    age_grp = str(compute_age_group(pd.Series([age])).iloc[0])
                    st.markdown(
                        f'<span class="age-pill">Age Group: {age_grp}</span>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    gender = st.segmented_control(
                        "Gender",
                        options=["Female", "Male"],
                        key="gender",
                        selection_mode="single",
                    ) or "Female"

                pack_years = st.slider(
                    "Smoking History (Pack-Years)",
                    min_value=0.0,
                    max_value=100.0,
                    step=0.5,
                    key="pack_years",
                    help="Packs smoked per day × years smoked. Top predictor in EDA and models.",
                )

                st.divider()
                st.markdown("##### Environmental & Medical History")
                c3, c4 = st.columns(2)
                with c3:
                    radon_exposure = st.segmented_control(
                        "Radon Exposure",
                        options=["Low", "Medium", "High"],
                        key="radon_exposure",
                        selection_mode="single",
                    ) or "Low"
                    asbestos_exposure = st.segmented_control(
                        "Asbestos Exposure",
                        options=["No", "Yes"],
                        key="asbestos_exposure",
                        selection_mode="single",
                    ) or "No"
                    secondhand_smoke = st.segmented_control(
                        "Secondhand Smoke",
                        options=["No", "Yes"],
                        key="secondhand_smoke_exposure",
                        selection_mode="single",
                    ) or "No"
                with c4:
                    copd_diagnosis = st.segmented_control(
                        "COPD Diagnosis",
                        options=["No", "Yes"],
                        key="copd_diagnosis",
                        selection_mode="single",
                    ) or "No"
                    family_history = st.segmented_control(
                        "Family History",
                        options=["No", "Yes"],
                        key="family_history",
                        selection_mode="single",
                    ) or "No"
                    alcohol_consumption = st.selectbox(
                        "Alcohol Consumption",
                        options=["Moderate", "Heavy", "None / Not Reported"],
                        key="alcohol_consumption",
                    )

                if alcohol_consumption == "None / Not Reported":
                    st.caption(
                        "Note: In the shared preprocessing pipeline, missing/`None` alcohol entries "
                        "are mode-imputed to `Heavy`."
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
                        <div class="result-label-high">Predicted Class: YES (High Risk)</div>
                        <p class="result-headline">Priority Low-Dose CT Screening Referral</p>
                        <p class="result-body">
                            Estimated lung cancer risk probability is <strong>{prob_yes * 100:.1f}%</strong>
                            (above the {threshold * 100:.0f}% triage threshold). Clinician should prioritize
                            diagnostic follow-up and low-dose CT imaging.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                bar_color = "#EF4444"
            else:
                st.markdown(
                    f"""
                    <div class="result-card-low">
                        <div class="result-label-low">Predicted Class: NO (Low Risk)</div>
                        <p class="result-headline">Standard Preventive Guidance</p>
                        <p class="result-body">
                            Estimated lung cancer risk probability is <strong>{prob_yes * 100:.1f}%</strong>
                            (below the {threshold * 100:.0f}% triage threshold). Routine preventive counseling
                            and standard periodic checkups are recommended.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                bar_color = "#10B981"

            # Dynamic Risk Gauge Bar with live threshold marker
            st.markdown(
                f"""
                <div class="gauge-wrap">
                    <div class="gauge-labels">
                        <span>0% (No Risk)</span>
                        <span>Cutoff: {threshold * 100:.0f}%</span>
                        <span>100% (High Risk)</span>
                    </div>
                    <div class="gauge-track">
                        <div class="gauge-fill" style="width:{prob_yes * 100:.1f}%;background:{bar_color};"></div>
                        <div class="gauge-threshold" style="left:{threshold * 100:.0f}%;" title="Threshold {threshold * 100:.0f}%"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Risk Probability (Yes)", f"{prob_yes * 100:.1f}%")
            m2.metric("Low-Risk Probability (No)", f"{prob_no * 100:.1f}%")
            m3.metric("Active Model", selected_model)

            # Patient Risk Factors Summary as clean chips
            st.markdown("##### Key Patient Risk Drivers")
            risk_factors = identify_patient_risk_factors(patient_raw)
            if risk_factors:
                chips_html = "".join(
                    f'<span class="risk-chip"><strong>{title}:</strong> {detail}</span>'
                    for title, detail in risk_factors
                )
                st.markdown(f'<div class="risk-chip-row">{chips_html}</div>', unsafe_allow_html=True)
            else:
                st.success("No major elevated smoking, clinical, or environmental risk factors reported.")

            # All 5 Models Consensus with visual probability bar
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
                            "Risk Probability": float(mprob[0]) * 100.0,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(consensus_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Risk Probability": st.column_config.ProgressColumn(
                            "Risk Probability",
                            format="%.1f%%",
                            min_value=0.0,
                            max_value=100.0,
                        )
                    },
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
                .mark_bar(cornerRadiusEnd=5)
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

        # Top KPI Highlight Cards
        best_acc_row = bench_df.loc[bench_df["Accuracy"].idxmax()]
        best_auc_row = bench_df.loc[bench_df["ROC-AUC"].idxmax()]
        best_f1_row = bench_df.loc[bench_df["F1-Score"].idxmax()]
        non_dummy = bench_df[~bench_df["Model"].str.contains("Dummy", case=False)]
        best_rec_row = non_dummy.loc[non_dummy["Recall"].idxmax()]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Accuracy", f"{best_acc_row['Accuracy']:.4f}", best_acc_row["Model"])
        k2.metric("Best ROC-AUC", f"{best_auc_row['ROC-AUC']:.4f}", best_auc_row["Model"])
        k3.metric("Best F1-Score", f"{best_f1_row['F1-Score']:.4f}", best_f1_row["Model"])
        k4.metric("Best Model Recall", f"{best_rec_row['Recall']:.4f}", best_rec_row["Model"])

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

        metric_focus = st.segmented_control(
            "Chart View",
            options=["All Metrics", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            default="All Metrics",
            selection_mode="single",
        ) or "All Metrics"

        if metric_focus == "All Metrics":
            melted = bench_df.melt(
                id_vars=["Model", "Owner"],
                value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                var_name="Metric",
                value_name="Score",
            )
            comp_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", sort=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05])),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                    xOffset="Model:N",
                    tooltip=["Model", "Owner", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=360)
            )
        else:
            comp_chart = (
                alt.Chart(bench_df)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    x=alt.X(f"{metric_focus}:Q", scale=alt.Scale(domain=[0, 1.05]), title=metric_focus),
                    y=alt.Y("Model:N", sort="-x"),
                    color=alt.Color("Model:N", legend=None),
                    tooltip=["Model", "Owner", alt.Tooltip(f"{metric_focus}:Q", format=".4f")],
                )
                .properties(height=290)
            )
        st.altair_chart(comp_chart, width="stretch")

        st.markdown(
            """
            <div class="rec-card">
                <h4>Why Decision Tree Is Recommended</h4>
                <ul>
                    <li><strong>Highest Accuracy &amp; Near-Top F1:</strong> Achieves the best <strong>Accuracy (0.7381)</strong> and <strong>0.8249 F1-Score</strong> (essentially tied with Random Forest's 0.8255).</li>
                    <li><strong>Transparent Clinical Rules &amp; Zero Overfitting:</strong> Depth-5 pruning produces clear Yes/No thresholds clinicians can audit, with zero overfitting (train 0.7363 vs. test 0.7381).</li>
                    <li><strong>High Screening Sensitivity:</strong> <strong>89.76% Recall</strong> and <strong>0.7551 ROC-AUC</strong> catch high-risk patients reliably while being faster and simpler to explain than <strong>Random Forest</strong> (300 trees, 0.7604 AUC).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # TAB 3: Batch CSV Triage
    # -----------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Patient Screening (CSV Upload)")
        st.caption(
            "Strict upload validation: CSV must contain all 9 required features with complete, "
            "valid values (`age` 18–100, `pack_years` 0–100, valid categorical labels) before predictions run."
        )

        template_df = pd.DataFrame(
            [
                PRESETS["Low-Risk Profile (Slide Ex. 1)"],
                PRESETS["High-Risk Profile (Slide Ex. 2)"],
                PRESETS["Borderline / Moderate Profile"],
            ]
        )[REQUIRED_FEATURES]

        col_up, col_tpl, col_sample = st.columns([1.8, 1.0, 1.2], vertical_alignment="bottom")
        with col_up:
            uploaded_file = st.file_uploader("Upload patient CSV", type=["csv"])
        with col_tpl:
            st.download_button(
                label="Download CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="lung_cancer_batch_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_sample:
            use_sample = st.button(
                "Load 15 Sample Patients from Dataset",
                width="stretch",
                disabled=not RAW_DATA_PATH.exists(),
            )

        batch_df = None
        if uploaded_file is not None:
            validated_df, validation_errors = validate_csv_upload(uploaded_file)
            if validation_errors:
                st.error(
                    "CSV upload rejected — file must pass format, feature, and value checks before prediction:\n\n"
                    + "\n".join(f"- {err}" for err in validation_errors)
                )
            else:
                st.success(
                    f"CSV verified: `{uploaded_file.name}` passed format, all 9 required features, "
                    f"and completeness checks ({len(validated_df)} patient rows)."
                )
                batch_df = validated_df
        elif use_sample and RAW_DATA_PATH.exists():
            batch_df = pd.read_csv(RAW_DATA_PATH, keep_default_na=False).sample(15, random_state=42)

        if batch_df is not None:
            prepared = prepare_raw_dataframe(batch_df[REQUIRED_FEATURES])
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
            b2.metric("High-Risk Flagged (Yes)", n_high, f"{(n_high / n_total) * 100:.1f}%")
            b3.metric("Low-Risk (No)", n_total - n_high, f"{((n_total - n_high) / n_total) * 100:.1f}%")

            filter_choice = st.segmented_control(
                "Filter Table",
                options=["All Patients", "High-Risk Only", "Low-Risk Only"],
                default="All Patients",
                selection_mode="single",
            ) or "All Patients"

            view_df = out_df
            if filter_choice == "High-Risk Only":
                view_df = out_df[out_df["predicted_risk"] == "Yes"]
            elif filter_choice == "Low-Risk Only":
                view_df = out_df[out_df["predicted_risk"] == "No"]

            st.dataframe(
                view_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "risk_probability_pct": st.column_config.ProgressColumn(
                        "Risk Probability (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    )
                },
            )
            st.download_button(
                label="Download Triaged Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="lung_cancer_triage_predictions.csv",
                mime="text/csv",
            )

    st.markdown(
        '<div class="app-footer">Fundamentals of Machine Learning • CADT Institute of Digital Technology • '
        'Educational Screening Triage Prototype (not for clinical diagnosis)</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
