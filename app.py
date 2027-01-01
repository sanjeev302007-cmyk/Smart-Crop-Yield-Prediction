
import os
import joblib
import numpy as np
import pandas as pd

from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model and preprocessor
MODEL_PATH = "models/dnn_model.keras"
PREPROCESSOR_PATH = "models/dnn_preprocessor.pkl"
DATA_PATH = "data/processed/crop_yield_features.csv"

model = load_model(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Get the minimum training year for year_from_start
training_data = pd.read_csv(DATA_PATH)
MIN_YEAR = training_data["Year"].min()


def prepare_input(form_data):
    year = int(form_data["Year"])
    rainfall = float(form_data["average_rain_fall_mm_per_year"])
    pesticides = float(form_data["pesticides_tonnes"])
    temperature = float(form_data["avg_temp"])

    # Original input features
    row = {
        "Area": form_data["Area"],
        "Item": form_data["Item"],
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": temperature
    }

    # Engineered features used during training
    row["year_from_start"] = year - MIN_YEAR
    row["temperature_squared"] = temperature ** 2
    row["pesticide_log"] = np.log1p(max(pesticides, 0))
    row["rainfall_temperature_interaction"] = rainfall * temperature

    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            input_df = prepare_input(request.form)

            # Apply the same preprocessing used during training
            processed_input = preprocessor.transform(input_df)

            # Predict crop yield
            result = model.predict(processed_input, verbose=0)

            prediction = round(float(np.asarray(result).reshape(-1)[0]), 4)

            if not np.isfinite(prediction):
                raise ValueError("The model returned an invalid prediction.")

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
