"""Day 1 — ML Classification Project: load + explore the Titanic dataset.

Run:  pip install -r requirements.txt
       python explore.py

Dataset: Titanic, via seaborn (no Kaggle account needed).
Target: survived (0 = did not survive, 1 = survived).
Source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("titanic")

print("Shape (rows, columns):", df.shape)
print("\nColumns:", list(df.columns))
print("\nFirst 5 rows:")
print(df.head())
print("\nData types + non-null counts:")
print(df.info())
print("\nNumeric summary:")
print(df.describe())

print("\nMissing values (only columns with missing data):")
missing = df.isna().sum()
print(missing[missing > 0])

print("\nTarget distribution — survived:")
print(df["survived"].value_counts())
print(df["survived"].value_counts(normalize=True).round(3))

print("\nSurvival rate by sex:")
print(df.groupby("sex")["survived"].mean().round(3))
print("\nSurvival rate by passenger class:")
print(df.groupby("pclass")["survived"].mean().round(3))

# Chart 1: target balance
df["survived"].value_counts().plot(kind="bar")
plt.title("Target balance: survived (0) vs survived (1)")
plt.xlabel("survived")
plt.ylabel("passengers")
plt.tight_layout()
plt.savefig("target_balance.png")
plt.close()

# Chart 2: survival rate by sex and class
pd.crosstab(df["sex"], df["survived"], normalize="index").plot(kind="bar")
plt.title("Survival rate by sex")
plt.ylabel("share")
plt.tight_layout()
plt.savefig("survival_by_sex.png")
plt.close()

print("\nSaved: target_balance.png, survival_by_sex.png")
print("Day 1 done when you can answer: how many rows, what is missing,")
print("and how imbalanced is the target? (Answers are in the output above.)")
