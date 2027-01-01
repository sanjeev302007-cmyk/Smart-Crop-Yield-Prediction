
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau
)

# 1. Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# 2. Load dataset
df = pd.read_csv("data/processed/crop_yield_features.csv")

target = "yield_tons_per_hectare"
df = df.dropna(subset=[target]).copy()

X = df.drop(columns=[target, "hg/ha_yield"], errors="ignore")
y = df[target]

# 3. Chronological train/test split
years = np.sort(df["Year"].unique())

if len(years) < 3:
    raise ValueError(
        "At least 3 different years are needed "
        "for chronological train, validation and test splits."
    )

test_index = int(len(years) * 0.8)
test_index = min(max(test_index, 1), len(years) - 1)

test_start_year = years[test_index]

train_val_mask = df["Year"] < test_start_year
test_mask = df["Year"] >= test_start_year

X_train_val = X.loc[train_val_mask]
y_train_val = y.loc[train_val_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

# 4. Create chronological validation split
train_years = np.sort(
    df.loc[train_val_mask, "Year"].unique()
)

val_index = int(len(train_years) * 0.8)
val_index = min(max(val_index, 1), len(train_years) - 1)

validation_start_year = train_years[val_index]

train_mask = X_train_val["Year"] < validation_start_year
val_mask = X_train_val["Year"] >= validation_start_year

X_train = X_train_val.loc[train_mask]
X_val = X_train_val.loc[val_mask]

y_train = y_train_val.loc[train_mask]
y_val = y_train_val.loc[val_mask]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Validation starts from:", validation_start_year)
print("Testing starts from:", test_start_year)

# 5. Preprocessing
numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
], sparse_threshold=0.0)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# 6. Build DNN architecture
model = Sequential([
    Input(shape=(X_train_processed.shape[1],)),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(1, activation="linear")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae", "mse"]
)

model.summary()

# 7. Training callbacks
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

# 8. Train the DNN
history = model.fit(
    X_train_processed,
    y_train,
    validation_data=(X_val_processed, y_val),
    epochs=150,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# 9. Evaluate on untouched test data
y_pred = model.predict(
    X_test_processed
).flatten()

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

actual = y_test.to_numpy()
nonzero = actual != 0

mape = np.mean(
    np.abs(
        (actual[nonzero] - y_pred[nonzero]) /
        actual[nonzero]
    )
) * 100 if nonzero.any() else np.nan

print("\nDNN TEST RESULTS")
print("----------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))
print("MAPE:", round(mape, 2), "%")

# 10. Save model and preprocessing pipeline
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/dnn", exist_ok=True)

model.save("models/dnn_model.keras")

joblib.dump(
    preprocessor,
    "models/dnn_preprocessor.pkl"
)

# 11. Save DNN metrics
metrics = pd.DataFrame([{
    "Model": "Deep Neural Network",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "MAPE": mape
}])

metrics.to_csv(
    "outputs/dnn/dnn_metrics.csv",
    index=False
)

# 12. Save actual and predicted values
prediction_df = pd.DataFrame({
    "Actual": actual,
    "DNN_Predicted": y_pred
})

prediction_df.to_csv(
    "outputs/dnn/dnn_predictions.csv",
    index=False
)

# 13. Training and validation loss graph
plt.figure(figsize=(9, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("DNN Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(
    "outputs/dnn/dnn_training_loss.png",
    dpi=300
)
plt.show()

# 14. Actual vs predicted graph
plt.figure(figsize=(7, 6))
plt.scatter(actual, y_pred, alpha=0.5)
min_value = min(actual.min(), y_pred.min())
max_value = max(actual.max(), y_pred.max())
plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)
plt.xlabel("Actual Yield (tons/hectare)")
plt.ylabel("Predicted Yield (tons/hectare)")
plt.title("DNN: Actual vs Predicted Yield")
plt.tight_layout()
plt.savefig(
    "outputs/dnn/dnn_actual_vs_predicted.png",
    dpi=300
)
plt.show()

# 15. Residual distribution
residuals = actual - y_pred

plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("DNN Residual Distribution")
plt.tight_layout()
plt.savefig(
    "outputs/dnn/dnn_residuals.png",
    dpi=300
)
plt.show()

print("\nDNN TRAINING COMPLETED SUCCESSFULLY!")
print("Model saved: models/dnn_model.keras")
print("Preprocessor saved: models/dnn_preprocessor.pkl")
print("Results saved inside outputs/dnn/")
