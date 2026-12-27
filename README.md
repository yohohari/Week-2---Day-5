# Customer Churn Prediction — Week 2, Day 5

Weekly Machine Learning Project: Building an end-to-end Customer Churn Prediction pipeline from raw data and EDA through feature engineering, baseline models, XGBoost tuning, final evaluation, SHAP explainability, CLI prediction, and a Streamlit dashboard.

---

## Project Structure

```text
Week 2 - Day 5/
├── Task 1/          # Part 1 - Task 1: Data & EDA
├── Task 2/          # Part 1 - Task 2: Features & Baseline Models
├── Task 3/          # Part 2 - Task 1: XGBoost, Tuning & Comparison
├── Task 4/          # Part 2 - Task 2: Final Predictions, Report, SHAP & Streamlit App
│   ├── Data.ipynb
│   ├── churn_model.joblib
│   ├── predict_new.py
│   ├── streamlit_app.py
│   ├── new_customers.csv
│   └── predictions.csv
└── README.md
```

---

## Part 1 — Data, EDA, Features & Baseline Models

### Task 1: Data and EDA
- **Goal:** Set up the project on branch `feature/churn-model`, inspect the dataset, explore relationships with the target, and isolate a clean held-out test set.
- **Steps Completed:**
  - Loaded the churn dataset (Telco Customer Churn / IBM HR Attrition) and checked shape, data types, missing values, duplicates, and class balance.
  - Created **5 EDA charts** showing how churn relates to key features.
  - Split and held out a **20% test set** immediately (untouched until final evaluation).
  - Documented key assumptions and selected the optimization metric (**ROC-AUC** / **F1**) with justification.
- **Submission:** Notebook EDA section with 5 charts.
- **Concepts:** Project setup, EDA, held-out test set, metric selection.

### Task 2: Features and Baseline Models
- **Goal:** Engineer domain features, build leak-free preprocessing pipelines, and establish baseline performance using cross-validation.
- **Steps Completed:**
  - Created **at least 4 new features** (e.g., tenure groups, spend per month, service counts).
  - Built a `ColumnTransformer` + `Pipeline` for preprocessing numeric and categorical features.
  - Trained baseline **Logistic Regression** and **Random Forest** pipelines with **5-fold cross-validation**.
  - Recorded CV ROC-AUC and CV F1 in a comparison table.
  - **Bonus:** Added a `DummyClassifier` baseline to the table.
- **Submission:** Notebook and baseline results table.
- **Concepts:** Feature engineering, pipelines, baselines, cross-validation.

---

## Part 2 — XGBoost, Tuning, Comparison & Final Predictions

### Task 3 (Part 2, Task 1): XGBoost, Tuning and Comparison
- **Goal:** Train a gradient-boosted model, handle class imbalance, tune top models, optimize the decision threshold, and interpret feature importances.
- **Steps Completed:**
  - Added an **XGBClassifier** pipeline with imbalance handling (`scale_pos_weight` / class weights).
  - Tuned the best 2 models using `RandomizedSearchCV` with `scoring='roc_auc'`.
  - Compared all 3 models (Logistic Regression, Random Forest, XGBoost) on **ROC-AUC** and **F1** in a single table and **ROC curve chart**.
  - Selected a business-cost-aware **decision threshold** (e.g., targeting high recall of churners).
  - Visualized **feature importances** of the best model and explained the top 5 features in business terms.
- **Submission:** Model comparison table, ROC chart, and feature importance chart.
- **Concepts:** Model comparison, hyperparameter tuning, threshold choice, feature importance.

### Task 4 (Part 2, Task 2): Final Predictions and Report
- **Goal:** Evaluate once on the untouched test set, deploy a reusable prediction script and dashboard, and summarize findings.
- **Steps Completed:**
  - Evaluated the final chosen model **once** on the held-out 20% test set (ROC-AUC, F1, confusion matrix).
  - Saved the trained pipeline to `churn_model.joblib` using `joblib`.
  - Created `predict_new.py` to score new customer CSV files and output `predictions.csv` with churn probabilities.
  - Built `streamlit_app.py` (ChurnGuard dashboard) for interactive CSV scoring, risk-tier visualization, filtering, and export.
  - **Bonus:** Added **SHAP** (`shap.TreeExplainer`) local explanations and plots for 3 individual test customers.
  - Prepared a one-page report (problem, data, method, results, limitations, recommendations), PR review, and 5-minute presentation.
- **Submission:** One-page report, `predictions.csv`, PR link, and 5-minute presentation.
- **Concepts:** Final evaluation, model saving, reporting, SHAP explainability, presentation.

---

## How to Run (`Task 4`)

### 1. Run CLI Prediction Script
```powershell
cd "Task 4"
python predict_new.py
```
Optional custom input/output filenames:
```powershell
python predict_new.py new_customers.csv predictions.csv
```

### 2. Run Streamlit Dashboard
```powershell
cd "Task 4"
python -m streamlit run streamlit_app.py
```
Then upload `new_customers.csv` in the sidebar to view KPIs, risk tier charts, scored customer tables, and download `predictions.csv`.
