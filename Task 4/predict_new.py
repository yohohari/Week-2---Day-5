"""
predict_new.py
--------------
Loads the saved churn_model.joblib pipeline, predicts churn probabilities
for a CSV file of new customers, and saves the results to predictions.csv.

Usage:
    python predict_new.py new_customers.csv
    python predict_new.py new_customers.csv predictions.csv
"""

import sys
import joblib
import numpy as np
import pandas as pd


def main():
    # Default input and output filenames
    input_csv = sys.argv[1] if len(sys.argv) > 1 else "new_customers.csv"
    output_csv = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    model_path = "churn_model.joblib"
    threshold = 0.50

    # 1. Load the saved model pipeline
    model = joblib.load(model_path)

    # 2. Load new customer data
    df = pd.read_csv(input_csv)

    # Ensure TotalCharges is numeric (matches training preprocessing)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop Churn column if it happens to be present in the input CSV
    features = df.drop(columns=["Churn"], errors="ignore")

    # 3. Generate churn probabilities and predicted labels
    churn_probs = model.predict_proba(features)[:, 1]
    churn_preds = (churn_probs >= threshold).astype(int)

    # 4. Save results to CSV
    output_df = df.copy()
    output_df["churn_probability"] = np.round(churn_probs, 4)
    output_df["predicted_churn"] = np.where(churn_preds == 1, "Yes", "No")
    output_df.to_csv(output_csv, index=False)

    print(f"Predicted {len(output_df)} customers from '{input_csv}'.")
    print(f"Saved results to '{output_csv}'.")


if __name__ == "__main__":
    main()
