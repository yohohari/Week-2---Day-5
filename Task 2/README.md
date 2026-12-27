# Task 2: Features and Baseline Models

This project builds **4 engineered features**, a **scikit-learn preprocessing pipeline**, and **3 baseline models** (including the Dummy Classifier bonus challenge) evaluated with **5-fold stratified cross-validation** on the Telco Customer Churn training dataset.

## Requirements Checklist

- **Step 1:** Import libraries and load `train.csv`
- **Step 2:** Create at least 4 new features:
  1. `TenureGroup` — bins `tenure` into `0-12m`, `13-24m`, `25-48m`, `49-72m`
  2. `AvgSpendPerMonth` — `TotalCharges / tenure` (replacing `0` tenure with `1`)
  3. `TotalServices` — count of `"Yes"` across 6 add-on services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`)
  4. `IsMonthToMonth` — binary flag (`1` if `Contract == 'Month-to-month'`, else `0`)
- **Step 3:** Build a `ColumnTransformer` + `Pipeline` for preprocessing:
  - Numeric columns: `SimpleImputer(strategy='median')` + `StandardScaler()`
  - Categorical columns: `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')`
- **Step 4:** Train baseline models with **5-fold cross-validation** and record **CV ROC-AUC** and **CV F1** in a results table:
  - `DummyClassifier(strategy='most_frequent')` *(Bonus Challenge)*
  - `LogisticRegression(max_iter=1000, random_state=42)`
  - `RandomForestClassifier(n_estimators=200, random_state=42)`
- **Step 5:** Summarize findings and commit the notebook and results table

## Results Table (5-Fold Cross-Validation)

| Model | CV ROC-AUC | CV F1 |
| :--- | :---: | :---: |
| Dummy Classifier | 0.5000 | 0.0000 |
| Logistic Regression | 0.8460 | 0.5938 |
| Random Forest | 0.8268 | 0.5561 |

## Visualizations

- [Engineered Features vs Churn Rate](engineered_features.png)
- [Baseline Model Comparison](model_comparison.png)

## Project Files

- `Task2_Features_and_Baseline_Models.ipynb` — beginner-friendly Jupyter Notebook separated into individual cells (Step 1 to Step 5)
- `Task2_Features_and_Baseline_Models.py` — standalone Python script version of the same workflow
- `results_table.csv` — saved CV ROC-AUC and CV F1 results table
- `results_table.md` — Markdown version of the results table
- `engineered_features.png` — churn rate by `TenureGroup` and `TotalServices`
- `model_comparison.png` — bar chart comparing CV ROC-AUC and CV F1 across models
- `train.csv` — training dataset used for cross-validation
- `test.csv` — held-out test dataset

## How to Run

1. Open `Task2_Features_and_Baseline_Models.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run all cells from top to bottom.
3. Commit your work:
   ```bash
   git add Task2_Features_and_Baseline_Models.ipynb results_table.csv results_table.md engineered_features.png model_comparison.png README.md
   git commit -m "Add Task 2: feature engineering and baseline models"
   ```
