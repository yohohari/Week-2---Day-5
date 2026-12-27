# Task 2: Final Predictions and Report

A beginner-friendly machine learning project that evaluates a tuned **XGBoost** churn model once on the held-out test set, saves it with `joblib`, predicts on new customers via `predict_new.py`, provides a one-page report (`report.md`), and includes **SHAP explanations** for 3 individual predictions (Bonus Challenge).

## Files in This Folder
- `task2_final_predictions.ipynb` — Main Jupyter Notebook with step-by-step Markdown (Step 1 to Step 5 + Bonus) and individual code cells.
- `predict_new.py` — Standalone script that loads `churn_model.joblib`, predicts on a CSV of new customers, and saves `predictions.csv` with probabilities.
- `churn_model.joblib` — Saved preprocessing + XGBoost pipeline.
- `train.csv` / `test.csv` — Train and held-out test splits of the Telco Customer Churn dataset.
- `new_customers.csv` — Sample input CSV (no `Churn` column) for testing `predict_new.py`.
- `predictions.csv` — Output CSV containing `churn_probability` and `predicted_churn`.
- `final_evaluation_charts.png` — Confusion Matrix and ROC Curve on the held-out test set.
- `shap_3_customers.png` — SHAP feature contribution bar plots for 3 individual customers.
- `report.md` — One-page report covering problem, data, method, results, limitations, and recommendations.

## Step-by-Step Overview
1. **Step 1 — Final Evaluation:** Evaluate the chosen XGBoost model once on `test.csv` and report **ROC-AUC**, **F1**, and the **confusion matrix**.
2. **Step 2 — Save Model & Predict on New Data:** Save the pipeline with `joblib` and run `predict_new.py` to generate `predictions.csv` with probabilities.
3. **Step 3 — One-Page Report:** Summarize problem, data, method, results, limitations, and recommendations in `report.md`.
4. **Step 4 — Pull Request & Review:** Commit on a feature branch, open a PR on GitHub, and merge after review.
5. **Step 5 — 5-Minute Presentation:** Present using the timed outline inside the notebook.
6. **Bonus — SHAP Explanations:** Compute and plot SHAP values for 3 individual customer predictions.

## How to Run
```bash
pip install pandas numpy scikit-learn xgboost joblib matplotlib shap jupyter
jupyter notebook task2_final_predictions.ipynb
```
To run predictions on new customers from the command line:
```bash
python predict_new.py new_customers.csv predictions.csv
```
