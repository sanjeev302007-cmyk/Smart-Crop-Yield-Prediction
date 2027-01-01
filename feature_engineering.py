
import pandas as pd
import numpy as np
import os

# 1. Load cleaned dataset
input_path = "data/processed/crop_yield_cleaned.csv"

df = pd.read_csv(input_path)

print("Original Shape:", df.shape)

# 2. Feature: Year from starting year
df["year_from_start"] = df["Year"] - df["Year"].min()

# 3. Feature: Temperature squared
df["temperature_squared"] = df["avg_temp"] ** 2

# 4. Feature: Log transformed pesticide usage
df["pesticide_log"] = np.log1p(
    df["pesticides_tonnes"].clip(lower=0)
)

# 5. Feature: Rainfall and temperature interaction
df["rainfall_temperature_interaction"] = (
    df["average_rain_fall_mm_per_year"] * df["avg_temp"]
)

# 6. Check newly created features
print("\nNEW FEATURES CREATED:")

new_features = [
    "year_from_start",
    "temperature_squared",
    "pesticide_log",
    "rainfall_temperature_interaction"
]

print(df[new_features].head())

# 7. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 8. Save feature-engineered dataset
os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/crop_yield_features.csv"

df.to_csv(output_path, index=False)

print("\nFinal Dataset Shape:", df.shape)

print("\nFEATURE ENGINEERING COMPLETED!")

print("Saved at:", output_path)
