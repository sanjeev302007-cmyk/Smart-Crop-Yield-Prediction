
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

df = pd.read_csv(
    "data/processed/crop_yield_features.csv"
)

target = "yield_tons_per_hectare"

# Remove rows without target values
df = df.dropna(subset=[target]).copy()

# Remove original yield column to prevent target leakage
X = df.drop(
    columns=[target, "hg/ha_yield"],
    errors="ignore"
)

y = df[target]

print("Dataset Shape:", df.shape)

# -----------------------------------------
# 2. CHRONOLOGICAL TRAIN-TEST SPLIT
# -----------------------------------------

years = np.sort(df["Year"].unique())

if len(years) < 2:
    raise ValueError("At least two different years are required.")

split_index = int(len(years) * 0.8)
split_index = min(max(split_index, 1), len(years) - 1)

cutoff_year = years[split_index]

train_mask = df["Year"] < cutoff_year
test_mask = df["Year"] >= cutoff_year

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)
print("Training through year:", cutoff_year - 1)
print("Testing from year:", cutoff_year)

# -----------------------------------------
# 3. IDENTIFY NUMERIC AND CATEGORICAL DATA
# -----------------------------------------

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

# -----------------------------------------
# 4. PREPROCESSING PIPELINE
# -----------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# -----------------------------------------
# 5. DEFINE BASELINE MODELS
# -----------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
}

results = []
predictions = {}

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------------------
# 6. TRAIN AND EVALUATE MODELS
# -----------------------------------------

for name, estimator in models.items():

    print(f"\nTraining {name}...")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", estimator)
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    # MAPE calculated for non-zero actual yields
    nonzero = y_test.to_numpy() != 0

    mape = np.mean(
        np.abs(
            (y_test.to_numpy()[nonzero] -
             y_pred[nonzero]) /
            y_test.to_numpy()[nonzero]
        )
    ) * 100

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape
    })

    predictions[name] = y_pred

    # Save trained pipeline
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}.pkl"
    )

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))
    print("MAPE:", round(mape, 2), "%")

# -----------------------------------------
# 7. SAVE EVALUATION RESULTS
# -----------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/baseline_metrics.csv",
    index=False
)

print("\nBASELINE MODEL COMPARISON:")
print(results_df.to_string(index=False))

# -----------------------------------------
# 8. SAVE ACTUAL AND PREDICTED VALUES
# -----------------------------------------

prediction_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Linear_Regression": predictions["Linear Regression"],
    "Random_Forest": predictions["Random Forest"]
})

prediction_df.to_csv(
    "outputs/baseline_predictions.csv",
    index=False
)

# -----------------------------------------
# 9. CREATE MODEL COMPARISON CHART
# -----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    results_df["Model"],
    results_df["R2"]
)

axes[0].set_title("R2 Score Comparison")
axes[0].set_ylabel("R2 Score")

axes[1].bar(
    results_df["Model"],
    results_df["RMSE"]
)

axes[1].set_title("RMSE Comparison")
axes[1].set_ylabel("RMSE")

plt.tight_layout()

plt.savefig(
    "outputs/baseline_comparison.png",
    dpi=300
)

plt.show()

print("\nBASELINE TRAINING COMPLETED!")
print("Models saved inside models/")
print("Metrics saved inside outputs/")
