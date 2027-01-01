
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.inspection import permutation_importance

# Load processed dataset
df = pd.read_csv("data/processed/crop_yield_features.csv")

target = "yield_tons_per_hectare"

X = df.drop(columns=[target, "hg/ha_yield"], errors="ignore")
y = df[target]

# Recreate the same chronological train-test split
years = np.sort(df["Year"].unique())

split_index = int(len(years) * 0.8)
split_index = min(max(split_index, 1), len(years) - 1)

cutoff_year = years[split_index]

train_mask = df["Year"] < cutoff_year
test_mask = df["Year"] >= cutoff_year

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

# Load trained Random Forest pipeline
model = joblib.load("models/random_forest.pkl")

print("Calculating permutation importance...")

# Calculate feature importance
importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)

# Create results table
importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean,
    "Std_Deviation": importance.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RESULTS:")
print(importance_df.to_string(index=False))

# Save results
os.makedirs("outputs", exist_ok=True)

importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance (increase in MAE)")
plt.ylabel("Features")
plt.title("Crop Yield Prediction - Feature Importance")

plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFEATURE IMPORTANCE COMPLETED!")
print("Results saved inside outputs/")
