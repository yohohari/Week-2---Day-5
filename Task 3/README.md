# Task 1: XGBoost, Tuning and Comparison

A beginner-friendly machine learning project that compares **Logistic Regression**, **Random Forest**, and **XGBoost** on the Telco Customer Churn dataset.

## Files in This Folder
- `task3_xgboost_tuning.ipynb` — Main Jupyter Notebook with step-by-step Markdown (Step 1 to Step 5) and individual code cells.
- `train.csv` / `test.csv` — Train and test splits of the Telco Customer Churn dataset.
- `comparison_table.csv` — Model comparison table (ROC-AUC, F1, Precision, Recall).
- `roc_curve_comparison.png` — Combined ROC curve comparing all 3 models.
- `threshold_choice.png` — Precision, Recall, and F1 vs. probability threshold chart.
- `feature_importance.png` — Top 10 feature importances of the best model.

## Step-by-Step Overview
1. **Step 1 — XGBoost Pipeline & Class Imbalance:** Add an `XGBClassifier` pipeline with `scale_pos_weight = (non-churners / churners)` and use `class_weight='balanced'` for Logistic Regression and Random Forest.
2. **Step 2 — Hyperparameter Tuning:** Pick the top 2 models from 5-fold cross-validation and tune them with `RandomizedSearchCV(scoring='roc_auc')`.
3. **Step 3 — Model Comparison:** Compare all 3 models on **ROC-AUC** and **F1** in a single table (`comparison_table.csv`) and one ROC chart (`roc_curve_comparison.png`).
4. **Step 4 — Business-Cost Threshold Choice:** Choose the highest probability threshold that catches at least **75% of churners** (`Recall >= 0.75`) and visualize the trade-off (`threshold_choice.png`).
5. **Step 5 — Feature Importance:** Plot the top 10 features of the best model (`feature_importance.png`) and explain the top 5 in business terms.

## How to Run
```bash
pip install pandas numpy scikit-learn xgboost matplotlib jupyter
jupyter notebook task3_xgboost_tuning.ipynb
```
Or run headless:
```bash
python -m jupyter nbconvert --to notebook --execute --inplace task3_xgboost_tuning.ipynb
```
