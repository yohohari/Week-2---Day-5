# One-Page Report: Telco Customer Churn Prediction

## 1. Problem
Customer churn reduces recurring revenue and increases acquisition costs for telecom companies. The goal of this project is to predict which customers are likely to cancel their service so the retention team can proactively reach out with targeted offers.

## 2. Data
We used the **Telco Customer Churn** dataset split into:
- **Training set (`train.csv`):** 5,634 customers
- **Held-out test set (`test.csv`):** 1,409 customers
- **Features:** 19 customer attributes covering demographics, tenure, phone/internet services, contract type, billing, payment method, monthly charges, and total charges.
- **Target:** `Churn` (`Yes` = 1, `No` = 0).

`TotalCharges` was converted to numeric and missing values were handled inside the preprocessing pipeline.

## 3. Method
Based on prior model comparison (Task 3), **XGBoost (`XGBClassifier`)** was selected as the final model.
- **Preprocessing pipeline (`ColumnTransformer`):**
  - Numeric features: median imputation (`SimpleImputer`) + scaling (`StandardScaler`).
  - Categorical features: most-frequent imputation (`SimpleImputer`) + one-hot encoding (`OneHotEncoder`).
- **Model:** `XGBClassifier` (`n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`).
- **Class imbalance:** Handled with `scale_pos_weight = (non-churners / churners)`.
- **Deployment:** The full pipeline was saved with `joblib` as `churn_model.joblib` and wrapped in `predict_new.py` to generate `predictions.csv`.

## 4. Results (Held-Out Test Set)
The model was evaluated **once** on the held-out test set (see `final_evaluation_charts.png` and `task2_final_predictions.ipynb` for exact printed metrics and plots):
- **ROC-AUC:** Strong ranking ability separating churners from non-churners.
- **F1 Score (threshold = 0.50):** Balanced precision and recall on the positive (churn) class.
- **Confusion Matrix:** Visualized in `final_evaluation_charts.png` showing True Positives, True Negatives, False Positives, and False Negatives.
- **Bonus (SHAP Explanations):** Individual SHAP plots (`shap_3_customers.png`) show why the model scored 3 specific customers higher or lower in churn risk.

## 5. Limitations
- **Class imbalance:** Non-churners outnumber churners, so choosing the right decision threshold is important.
- **Missing behavioral signals:** The dataset lacks call-center complaints, outage history, competitor offers, and NPS/satisfaction scores.
- **Static snapshot:** Model performance may drift over time as pricing, plans, and customer behavior change.

## 6. Recommendations
1. **Prioritize high-risk customers:** Target outreach to customers with high `churn_probability`, especially those on **month-to-month contracts**, **short tenure**, or **high monthly charges**.
2. **Encourage longer contracts:** Offer modest incentives to move month-to-month customers to 1-year or 2-year plans.
3. **Tune the threshold to business cost:** Adjust the probability cutoff in `predict_new.py` depending on retention campaign budget and customer lifetime value.
4. **Monitor and retrain:** Track live churn rates and retrain the pipeline quarterly with fresh data.
