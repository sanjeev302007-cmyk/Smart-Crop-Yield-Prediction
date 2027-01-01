
import pandas as pd
import numpy as np
import os

# Dataset path
file_path = "data/raw/yield_df.csv"

# Check whether dataset exists
if not os.path.exists(file_path):
    print("Dataset not found!")
    exit()

# Load dataset
df = pd.read_csv(file_path)

# Display first five rows
print("\nFIRST FIVE ROWS:")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Data types
print("\nDATA TYPES:")
print(df.dtypes)

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

print("\nDATASET INSPECTION COMPLETED!")
