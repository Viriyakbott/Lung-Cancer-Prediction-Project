# Lung Cancer Risk Prediction — Early Clinical Screening Triage

**Course:** Fundamentals of Machine Learning (CADT — Institute of Digital Technology)  
**Lecturer:** Mr. HIM Soklong  
**Team Name:** Team 2 (Group B)

---

## 1. Business Problem & Objective

- **Business Question:** *Can we accurately predict whether a patient has high lung cancer risk (`Yes` / `No`) from smoking history, age, and environmental/medical exposures to help clinics prioritize early low-dose CT screening?*
- **Target Users:** Preventive healthcare clinics and hospital screening triage teams.
- **Problem Type & Target:** Binary classification on `lung_cancer` (`Yes` vs. `No`).
- **Primary Evaluation Metrics:** **Recall**, **F1-Score**, and **ROC-AUC** (rather than Accuracy alone). Because the target is imbalanced (`68.73% Yes` vs. `31.27% No`) and missing a high-risk patient (False Negative) carries much higher clinical cost than flagging a patient for precautionary follow-up, Recall and probability ranking (ROC-AUC) are prioritized.

---

## 2. Dataset & Source

- **File:** `data/raw/lung_cancer_dataset.csv` (50,000 synthetic patient records, 11 columns, 0 duplicate rows, zero PII).
- **Source:** Kaggle — *Lung Cancer Risk Dataset* (*[Insert exact Kaggle dataset URL before submission]*).
- **Features Used (9 raw → 21 preprocessed):**
  - **Numerical:** `age` (18–100), `pack_years` (0.0–100.0)
  - **Categorical:** `gender`, `radon_exposure`, `asbestos_exposure`, `secondhand_smoke_exposure`, `copd_diagnosis`, `alcohol_consumption`, `family_history`
  - **Engineered Feature:** `age_group` (`18-39`, `40-59`, `60-79`, `80-100`)
  - **Excluded Identifier:** `patient_id` (dropped before splitting to prevent ID leakage)
- **Preprocessing & Split:** Stratified 80/20 train/test split (`random_state=42`: 40,000 train / 10,000 test) performed **before** fitting `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` (training set only) to prevent data leakage. Saved in `data/processed/`.

---

## 3. Team Members & Contributions

| Name | GitHub Username | Algorithm | Notebook | Shared Tasks |
|---|---|---|---|---|
| **Roth Thavrak** (`IDTB110327`) | *[Update GitHub username]* | Random Forest | `notebooks/02_Roth_Thavrak_Random_Forest.ipynb` | Data inspection, missing/duplicate check, target check, `age_group` feature engineering, slides |
| **Ty Sokheng** (`IDTB110016`) | *[Update GitHub username]* | Logistic Regression | `notebooks/02_Ty_Sokheng_Logistic_Regression.ipynb` | EDA visualizations (5 charts + observations), slides |
| **Prak Viriyakbott** (`IDTB110127`) | `Viriyakbott` | Decision Tree | `notebooks/02_Prak_Viriyakbott_Decision_Tree.ipynb` | Repository setup, group comparison (`03_comparison.ipynb`), demo app, slides |
| **Saroeun Vannreach** (`IDTB110334`) | *[Update GitHub username]* | SVM (Linear) | `notebooks/02_Saroeun_Vannreach_SVM.ipynb` | Stratified 80/20 split, `ColumnTransformer` preprocessing pipeline, saved `data/processed/` |
| **Tong Sokhan** (`IDTB110314`) | *[Update GitHub username]* | Gaussian Naive Bayes | `notebooks/02_Tong_Sokhan_GaussianNB.ipynb` | `DummyClassifier` baseline evaluation & classification report |

---

## 4. Repository Structure

```text
ML_Logistic/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── lung_cancer_dataset.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_Prak_Viriyakbott_Decision_Tree.ipynb
│   ├── 02_Roth_Thavrak_Random_Forest.ipynb
│   ├── 02_Saroeun_Vannreach_SVM.ipynb
│   ├── 02_Tong_Sokhan_GaussianNB.ipynb
│   ├── 02_Ty_Sokheng_Logistic_Regression.ipynb
│   └── 03_comparison.ipynb
├── results/
│   ├── Prak_Viriyakbott_Decision_Tree_Result.csv
│   ├── Roth_Thavrak_Random_Forest.csv
│   ├── Saroeun_Vannreach_svm_results.csv
│   ├── Tong_Sokhan_Gaussian_NB_Result.csv
│   ├── Ty_Sokheng_logistic_regression_results.csv
│   └── group_model_comparison.csv
├── models/
│   ├── preprocessor.joblib
│   ├── best_model.joblib
│   ├── best_decision_tree_model.joblib
│   ├── best_gaussian_nb_model.joblib
│   ├── best_logistic_regression_model.joblib
│   ├── best_random_forest_model.joblib
│   └── best_svm_model.joblib
├── app/
│   ├── app.py
│   └── screenshot.png
└── slides/
    ├── slides.pdf
    └── slides.pptx
```

---

## 5. Setup & How to Run

### Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Notebooks

Execute the notebooks in order using **Restart and Run All** (all notebooks resolve `data/`, `models/`, and `results/` relative to the repository root):

1. `notebooks/01_eda_preprocessing.ipynb` — EDA, feature engineering (`age_group`), 80/20 split, preprocessing pipeline, and `DummyClassifier` baseline.
2. Individual model notebooks (`notebooks/02_*.ipynb`) — each member trains, runs 5-fold cross-validation (`GridSearchCV` or `RandomizedSearchCV`), evaluates on the shared test set, checks overfitting, and saves `.joblib` and `.csv` outputs.
3. `notebooks/03_comparison.ipynb` — loads all five member CSVs + `DummyClassifier`, plots comparison and ROC curves, exports `results/group_model_comparison.csv`, and saves the recommended production pipeline to `models/best_model.joblib`.

### Run the Streamlit Demo App

The demo app loads the pre-trained `joblib` models directly without retraining:

```bash
streamlit run app/app.py
```

![Lung Cancer Risk Prediction Streamlit Demo](app/screenshot.png)

---

## 6. Results Summary & Recommended Model

Evaluated on the held-out shared test set (`10,000` patients):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** *(Recommended)* | 0.7378 | 0.7606 | 0.9025 | **0.8255** | **0.7604** |
| Decision Tree (Depth 5) | **0.7381** | **0.7631** | 0.8976 | 0.8249 | 0.7551 |
| Logistic Regression | 0.7269 | 0.7368 | **0.9376** | 0.8251 | 0.7428 |
| SVM (Linear) | 0.7268 | 0.7498 | 0.9041 | 0.8198 | 0.7440 |
| Gaussian Naive Bayes | 0.7078 | 0.7727 | 0.8145 | 0.7930 | 0.7344 |
| DummyClassifier (Baseline) | 0.6873 | 0.6873 | 1.0000 | 0.8147 | 0.5000 |

- **Recommended Model:** **Random Forest** (`models/best_model.joblib` — `Pipeline` bundling `preprocessor.joblib` and tuned `RandomForestClassifier` with `n_estimators=300`, `max_depth=15`, `min_samples_split=10`, `min_samples_leaf=10`, `max_features='log2'`). It achieves the highest **ROC-AUC (`0.7604`)**, highest **F1-Score (`0.8255`)**, and **90.25% Recall** with low overfitting (`+0.0384` train/test accuracy gap).
- **Explainable Runner-Up:** **Decision Tree (Depth 5)** matches Random Forest closely (`0.8249` F1-Score, `0.7381` Accuracy, `0.7551` ROC-AUC) with zero overfitting (`-0.0018` gap) and transparent Yes/No clinical rules.
- **Key Limitations:**
  1. Synthetic dataset — requires validation on real hospital cohorts before clinical use.
  2. `33.32%` of `alcohol_consumption` values were literal `"None"` parsed as `NaN` and imputed to `"Heavy"`; preserving `"None"` as an explicit category would reduce noise.
  3. Exposure/survey features alone plateau around `0.76` ROC-AUC without CT imaging or spirometry (`FEV1`).

---

## 7. AI Tools & References

- **AI Tools Used:** Antigravity / Claude / ChatGPT — used to assist with Streamlit demo app UI layout, notebook path/error debugging, and README/documentation formatting. All preprocessing decisions, model tuning, metric evaluation, and explanations were reviewed and verified by the team.
- **Libraries & References:** `scikit-learn`, `pandas`, `numpy`, `joblib`, `streamlit`, `altair`, `matplotlib`, `seaborn`, and the Kaggle *Lung Cancer Risk Dataset*.
