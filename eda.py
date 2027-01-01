
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set visualization style
sns.set_theme(style="whitegrid")

# Create output directory
os.makedirs("outputs/eda", exist_ok=True)

# Load feature-engineered dataset
df = pd.read_csv(
    "data/processed/crop_yield_features.csv"
)

# Target column
target = "yield_tons_per_hectare"

print("DATASET SHAPE:", df.shape)
print("\nDATASET COLUMNS:")
print(df.columns.tolist())

# --------------------------------
# CHART 1: Yield Distribution
# --------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x=target,
    kde=True
)

plt.title("Distribution of Crop Yield")
plt.xlabel("Yield (Tons per Hectare)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("outputs/eda/01_yield_distribution.png")
plt.show()
plt.close()


# --------------------------------
# CHART 2: Yield by Crop Type
# --------------------------------

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df,
    x="Item",
    y=target
)

plt.title("Crop Yield by Crop Type")
plt.xlabel("Crop Type")
plt.ylabel("Yield (Tons per Hectare)")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("outputs/eda/02_yield_by_crop.png")
plt.show()
plt.close()


# --------------------------------
# CHART 3: Year vs Average Yield
# --------------------------------

year_yield = df.groupby("Year")[target].mean().reset_index()

plt.figure(figsize=(10, 5))

sns.lineplot(
    data=year_yield,
    x="Year",
    y=target,
    marker="o"
)

plt.title("Average Crop Yield Over the Years")
plt.xlabel("Year")
plt.ylabel("Average Yield (Tons per Hectare)")

plt.tight_layout()
plt.savefig("outputs/eda/03_yield_over_years.png")
plt.show()
plt.close()


# --------------------------------
# CHART 4: Rainfall vs Yield
# --------------------------------

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="average_rain_fall_mm_per_year",
    y=target,
    alpha=0.5
)

plt.title("Rainfall vs Crop Yield")
plt.xlabel("Annual Rainfall (mm)")
plt.ylabel("Yield (Tons per Hectare)")

plt.tight_layout()
plt.savefig("outputs/eda/04_rainfall_vs_yield.png")
plt.show()
plt.close()


# --------------------------------
# CHART 5: Temperature vs Yield
# --------------------------------

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="avg_temp",
    y=target,
    alpha=0.5
)

plt.title("Temperature vs Crop Yield")
plt.xlabel("Average Temperature")
plt.ylabel("Yield (Tons per Hectare)")

plt.tight_layout()
plt.savefig("outputs/eda/05_temperature_vs_yield.png")
plt.show()
plt.close()


# --------------------------------
# CHART 6: Correlation Heatmap
# --------------------------------

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Agricultural Features")

plt.tight_layout()
plt.savefig("outputs/eda/06_correlation_heatmap.png")
plt.show()
plt.close()


print("\nALL EDA CHARTS GENERATED SUCCESSFULLY!")
print("Charts saved inside outputs/eda/")
