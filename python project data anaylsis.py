# -------------------------------------------------------
# EXPLORATORY DATA ANALYSIS ON RAINFALL IN INDIA DATASET
# -------------------------------------------------------

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------
# Load Dataset
# -------------------------------------------------------

df = pd.read_csv("Rainfall in india.csv")

print("------------- DATASET INFORMATION -------------")
print(df.info(), end="\n\n")

print("------------- FIRST 5 RECORDS -------------")
print(df.head(), end="\n\n")

print("Shape of Dataset :", df.shape, end="\n\n")

print("------------- STATISTICAL SUMMARY -------------")
print(df.describe(), end="\n\n")

# -------------------------------------------------------
# Missing Value Analysis
# -------------------------------------------------------

print("------------- MISSING VALUES -------------")
print(df.isnull().sum(), end="\n\n")

missing_percent = (df.isnull().sum() / len(df)) * 100

print("------------- MISSING VALUE PERCENTAGE -------------")
print(missing_percent, end="\n\n")

# Fill Missing Values
df.fillna(0, inplace=True)

# -------------------------------------------------------
# Duplicate Records
# -------------------------------------------------------

print("------------- DUPLICATES -------------")
print("Duplicates :", df.duplicated().sum())

df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates :", df.shape)

# -------------------------------------------------------
# Unique Values
# -------------------------------------------------------

print("\n------------- UNIQUE VALUES -------------")
print("Number of Subdivisions :", df["SUBDIVISION"].nunique())
print("Number of Years :", df["YEAR"].nunique())

# -------------------------------------------------------
# Outlier Detection using IQR Method
# -------------------------------------------------------

print("\n------------- OUTLIER DETECTION -------------")

Q1 = df["ANNUAL"].quantile(0.25)
Q3 = df["ANNUAL"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("Q1 :", Q1)
print("Q3 :", Q3)
print("IQR :", IQR)

print("Lower Bound :", lower_bound)
print("Upper Bound :", upper_bound)

df = df[
    (df["ANNUAL"] >= lower_bound) &
    (df["ANNUAL"] <= upper_bound)
]

print("Dataset Shape After Outlier Removal :", df.shape)

# -------------------------------------------------------
# Skewness and Kurtosis
# -------------------------------------------------------

print("\n------------- DISTRIBUTION ANALYSIS -------------")
print("Skewness of Annual Rainfall :", df["ANNUAL"].skew())
print("Kurtosis of Annual Rainfall :", df["ANNUAL"].kurt())

# -------------------------------------------------------
# Average Annual Rainfall Over Years
# -------------------------------------------------------

annual_trend = df.groupby("YEAR")["ANNUAL"].mean()

plt.figure(figsize=(14,6))

plt.plot(
    annual_trend.index,
    annual_trend.values,
    marker='o'
)

plt.title("Average Annual Rainfall Over the Years in India")
plt.xlabel("Year")
plt.ylabel("Average Annual Rainfall (mm)")
plt.grid(True)

plt.show()

# -------------------------------------------------------
# Top 10 Subdivisions with Highest Rainfall
# -------------------------------------------------------

top_10_subdivisions = (
    df.groupby("SUBDIVISION")["ANNUAL"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12,7))

sns.barplot(
    x=top_10_subdivisions.values,
    y=top_10_subdivisions.index,
    palette="viridis"
)

plt.title("Top 10 Subdivisions with Highest Average Annual Rainfall")

plt.xlabel("Average Annual Rainfall (mm)")
plt.ylabel("SUBDIVISION")

plt.show()

# -------------------------------------------------------
# Monthly Contribution to Total Rainfall
# -------------------------------------------------------

months = [
    "JAN", "FEB", "MAR", "APR",
    "MAY", "JUN", "JUL", "AUG",
    "SEP", "OCT", "NOV", "DEC"
]

monthly_rainfall = df[months].sum()

plt.figure(figsize=(10,10))

plt.pie(
    monthly_rainfall,
    labels=months,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Monthly Contribution to Total Rainfall in India")

plt.show()

# -------------------------------------------------------
# Monthly Rainfall Distribution (Boxplot)
# -------------------------------------------------------

plt.figure(figsize=(14,7))

sns.boxplot(data=df[months])

plt.title("Monthly Rainfall Distribution")

plt.xlabel("Month")
plt.ylabel("Rainfall")

plt.show()

# -------------------------------------------------------
# Correlation Heatmap
# -------------------------------------------------------

correlation_matrix = df[months].corr()

plt.figure(figsize=(12,8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="YlGnBu"
)

plt.title("Correlation Matrix of Monthly Rainfall")

plt.show()

# -------------------------------------------------------
# Annual Rainfall Distribution
# -------------------------------------------------------

plt.figure(figsize=(12,6))

sns.histplot(
    df["ANNUAL"],
    bins=40,
    kde=True,
    color="purple"
)

plt.title("Annual Rainfall Distribution")

plt.xlabel("ANNUAL")
plt.ylabel("Count")

plt.show()

# -------------------------------------------------------
# Highest and Lowest Rainfall Year
# -------------------------------------------------------

highest_rainfall_year = annual_trend.idxmax()
lowest_rainfall_year = annual_trend.idxmin()

print("\n------------- INSIGHTS -------------")

print("Highest Average Rainfall Year :", highest_rainfall_year)
print("Lowest Average Rainfall Year :", lowest_rainfall_year)

print("\nTop 10 Rainfall Receiving Subdivisions :")
print(top_10_subdivisions)

# -------------------------------------------------------
# PROJECT CONCLUSION
# -------------------------------------------------------

print("\n------------- CONCLUSION -------------")
print("""
1. Rainfall in India is mainly concentrated during the monsoon season.
2. July contributes the highest share of annual rainfall.
3. Coastal Karnataka receives the highest average annual rainfall.
4. Monsoon months show strong positive correlations.
5. Annual rainfall exhibits significant variability across years.
6. Rainfall analysis can help in agriculture, water resource planning,
   flood forecasting, and climate studies.
""")
