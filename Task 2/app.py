import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# Step 1: Load the Data
# ---------------------------------------------------------
df = pd.read_csv("train.csv")
print("Dataset shape:", df.shape)

# ---------------------------------------------------------
# Step 2: Create 4 New Features (Feature Engineering)
# ---------------------------------------------------------
# 1. Tenure groups
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12m", "13-24m", "25-48m", "49-72m"]
).astype(str)

# 2. Average spend per month
df["AvgSpendPerMonth"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

# 3. Count of add-on services
service_cols = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]
df["TotalServices"] = (df[service_cols] == "Yes").sum(axis=1)

# 4. Month-to-month contract flag
df["IsMonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)

# Plot engineered features vs churn rate
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

tenure_churn = df.groupby("TenureGroup")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
tenure_churn = tenure_churn.reindex(["0-12m", "13-24m", "25-48m", "49-72m"])
axes[0].bar(tenure_churn.index, tenure_churn.values, color="#4C72B0")
axes[0].set_title("Churn Rate by Tenure Group")
axes[0].set_xlabel("Tenure Group")
axes[0].set_ylabel("Churn Rate (%)")

svc_churn = df.groupby("TotalServices")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
axes[1].bar(svc_churn.index.astype(str), svc_churn.values, color="#55A868")
axes[1].set_title("Churn Rate by Number of Add-On Services")
axes[1].set_xlabel("Total Add-On Services")
axes[1].set_ylabel("Churn Rate (%)")

plt.tight_layout()
plt.savefig("engineered_features.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# Step 3: Build ColumnTransformer + Pipeline
# ---------------------------------------------------------
y = df["Churn"].map({"Yes": 1, "No": 0})
X = df.drop(columns=["Churn"])

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ---------------------------------------------------------
# Step 4: Train Baseline Models with 5-Fold CV
# ---------------------------------------------------------
models = {
    "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, model in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    scores = cross_validate(
        pipe, X, y,
        cv=cv,
        scoring=["roc_auc", "f1"],
        n_jobs=-1
    )
    results.append({
        "Model": name,
        "CV ROC-AUC": round(float(scores["test_roc_auc"].mean()), 4),
        "CV F1": round(float(scores["test_f1"].mean()), 4)
    })

results_df = pd.DataFrame(results)
print("\n5-Fold Cross-Validation Results:")
print(results_df.to_string(index=False))

# Save results table to CSV and Markdown
results_df.to_csv("results_table.csv", index=False)

md_lines = [
    "| Model | CV ROC-AUC | CV F1 |",
    "| :--- | :---: | :---: |"
]
for _, row in results_df.iterrows():
    md_lines.append(f"| {row['Model']} | {row['CV ROC-AUC']:.4f} | {row['CV F1']:.4f} |")

with open("results_table.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines) + "\n")

# Plot model comparison
fig, ax = plt.subplots(figsize=(8, 4.5))
x_pos = np.arange(len(results_df))
width = 0.35

bars1 = ax.bar(x_pos - width / 2, results_df["CV ROC-AUC"], width, label="CV ROC-AUC", color="#4C72B0")
bars2 = ax.bar(x_pos + width / 2, results_df["CV F1"], width, label="CV F1", color="#DD8452")

ax.set_ylabel("Score")
ax.set_title("5-Fold Cross-Validation Baseline Model Comparison")
ax.set_xticks(x_pos)
ax.set_xticklabels(results_df["Model"])
ax.set_ylim(0, 1.0)
ax.legend()

for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# Step 5: Done!
# ---------------------------------------------------------
print("\nSaved: results_table.csv, results_table.md, engineered_features.png, model_comparison.png")
