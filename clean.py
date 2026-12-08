"""Day 2 — ML Classification Project: clean the Titanic dataset.

Run:  pip install -r requirements.txt
       python clean.py

What it does:
1. Drops 'deck' (688 missing / 891 = 77% missing — not useful)
2. Fills missing Age with the median Age for that passenger class
3. Fills missing Embarked (2 rows) with the most common port 'S'
4. Drops columns we won't use for modelling
5. Checks that no missing values remain
6. Saves titanic_clean.csv + 2 new charts
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = sns.load_dataset("titanic")
print("Before cleaning:", df.shape)
print("Missing before:")
print(df.isna().sum()[df.isna().sum() > 0])

# 1. Drop deck — 77% missing
df = df.drop(columns=["deck"])

# 2. Fill Age with median Age by passenger class
df["age"] = df.groupby("pclass")["age"].transform(lambda x: x.fillna(x.median()))

# 3. Fill Embarked with the most common value
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# 4. Drop columns we won't use for modelling
df = df.drop(columns=["embark_town", "alive", "class", "who", "adult_male", "alone"])

print("\nAfter cleaning:", df.shape)
print("Missing after (should be all 0):")
print(df.isna().sum())
print("\nColumns kept:", list(df.columns))
print("\nAge median by class:")
print(df.groupby("pclass")["age"].median().round(1))

df.to_csv("titanic_clean.csv", index=False)
print("\nSaved: titanic_clean.csv")

# Chart 3: survival rate by passenger class
df.groupby("pclass")["survived"].mean().plot(kind="bar")
plt.title("Survival rate by passenger class")
plt.xlabel("passenger class (1 = 1st, 3 = 3rd)")
plt.ylabel("survival rate")
plt.tight_layout()
plt.savefig("survival_by_class.png")
plt.close()

# Chart 4: age distribution — survivors vs non-survivors
df[df["survived"] == 1]["age"].plot(kind="hist", alpha=0.7, label="survived")
df[df["survived"] == 0]["age"].plot(kind="hist", alpha=0.7, label="did not survive")
plt.title("Age distribution: survived vs did not survive")
plt.xlabel("age")
plt.ylabel("passengers")
plt.legend()
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.close()

print("Saved: survival_by_class.png, age_distribution.png")
print("Day 2 done — no missing values left, ready for Day 3 training.")
