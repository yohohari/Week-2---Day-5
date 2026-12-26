# Task 1: Data and EDA — Telco Customer Churn

End-to-end machine learning pipeline project predicting customer churn using the **IBM Telco Customer Churn** dataset on branch `feature/churn-model`.

## Project Structure

```text
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv   # Raw dataset (7,043 rows × 21 columns)
│   └── processed/
│       ├── train.csv                  # 80% training set (stratified)
│       └── test.csv                   # 20% held-out test set (untouched)
├── notebooks/
│   └── 01_data_and_eda.ipynb          # Task 1 notebook (Steps 1–5 + 5 EDA charts)
├── src/                               # Pipeline scripts (upcoming tasks)
├── models/                            # Saved model artifacts (upcoming tasks)
├── requirements.txt
└── README.md
```

## Task 1 Steps (in `notebooks/01_data_and_eda.ipynb`)

1. **Step 1 — Project Setup & Load Data:** Import libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`) and load `data/raw/Telco-Customer-Churn.csv`.
2. **Step 2 — Data Inspection:** Check shape, column types, missing values (including blank strings in `TotalCharges`), duplicate rows, and `Churn` class balance.
3. **Step 3 — Hold Out 20% Test Set:** Perform a stratified 80/20 split immediately and save `train.csv` and `test.csv`. Keep `test.csv` untouched until final evaluation.
4. **Step 4 — EDA (5 Charts on Training Data):**
   - Chart 1: Churn by Contract Type
   - Chart 2: Churn by Tenure (Months)
   - Chart 3: Monthly Charges by Churn
   - Chart 4: Churn by Internet Service
   - Chart 5: Churn by Payment Method
5. **Step 5 — Assumptions & Metric Selection:** Document key assumptions and choose **F1-Score** (primary) and **ROC-AUC** (secondary) due to class imbalance (~73.5% No vs. ~26.5% Yes).

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_data_and_eda.ipynb
```
