
import pandas as pd
import numpy as np
import os

# 1. Load dataset
input_path = "data/raw/yield_df.csv"

df = pd.read_csv(input_path)

print("Original Dataset Shape:", df.shape)

# 2. Remove unnecessary index columns
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# 3. Remove duplicate records
df = df.drop_duplicates()

print("After Removing Duplicates:", df.shape)

# 4. Identify numerical and categorical columns
numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    exclude=np.number
).columns.tolist()

# 5. Handle missing numerical values
for col in numeric_columns:
    if col == "hg/ha_yield":
        continue

    df[col] = df[col].fillna(df[col].median())

# 6. Handle missing categorical values
for col in categorical_columns:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])

# 7. Remove rows with missing target values
target = "hg/ha_yield"

if target not in df.columns:
    raise ValueError("Target column hg/ha_yield not found!")

df = df.dropna(subset=[target])

# 8. Convert yield from hg/ha to tons/ha
df["yield_tons_per_hectare"] = df[target] / 10000

# 9. Check remaining missing values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 10. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/crop_yield_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned Dataset Shape:", df.shape)

print("\nYield Summary:")
print(df["yield_tons_per_hectare"].describe())

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")
print("Saved at:", output_path)
