"""Day 3 — ML Classification Project: train and compare 3 models.

Run:  python train.py
       (run clean.py first — this reads titanic_clean.csv)

What it does:
1. Loads titanic_clean.csv (891 rows x 8 columns, 0 missing values)
2. Turns sex / embarked into numbers, keeps the rest as-is
3. Splits 80% train / 20% test (stratified, so both sets keep the
   same 38.4% survival rate)
4. Trains Logistic Regression, Decision Tree, and SVM
5. Compares them on accuracy, precision, recall, and F1
6. Saves results.csv + 1 chart (model_comparison.png)
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("titanic_clean.csv")
print("Loaded:", df.shape)
print("Columns:", list(df.columns))

# 1. Features / target — sex and embarked are words, so turn them into 0/1 columns
X = pd.get_dummies(df.drop(columns=["survived"]), columns=["sex", "embarked"], drop_first=True)
y = df["survived"]
print("\nFeatures after encoding:", list(X.columns))

# 2. Train / test split — stratify keeps 38.4% survived in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Survived in train: %.1f%% | in test: %.1f%%"
      % (100 * y_train.mean(), 100 * y_test.mean()))

# 3. The 3 models — scaling matters for Logistic Regression and SVM,
#    so they get a StandardScaler; the tree does not need one.
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}

# 4. Train each one and score it on the test set
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "model": name,
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
    })

results = pd.DataFrame(rows)
print(f"\nResults (test set, {len(y_test)} passengers):")
print(results.to_string(index=False))

best = results.loc[results["f1"].idxmax(), "model"]
print("\nBest model by F1:", best)

results.to_csv("results.csv", index=False)
print("Saved: results.csv")

# Chart: F1 score by model
results.plot(kind="bar", x="model", y="f1", legend=False)
plt.title("F1 score by model (test set)")
plt.xlabel("model")
plt.ylabel("F1 score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()
print("Saved: model_comparison.png")
print("Day 3 done — upload train.py, results.csv and model_comparison.png to GitHub.")
