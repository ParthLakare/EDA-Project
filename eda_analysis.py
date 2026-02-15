import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("raw_data.csv")

# -------------------------
# BASIC EXPLORATION
# -------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -------------------------
# VISUALIZATIONS
# -------------------------

# Histogram (Numerical columns)
df.hist(figsize=(10, 6))
plt.suptitle("Histogram of Numerical Columns")
plt.show()

# Bar chart (Categorical column example)
if "Gender" in df.columns:
    df["Gender"].value_counts().plot(kind="bar")
    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.show()

# Correlation heatmap (NUMERIC columns only)
numeric_df = df.select_dtypes(include="number")

if not numeric_df.empty:
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()
else:
    print("Not enough numeric data for correlation heatmap")
