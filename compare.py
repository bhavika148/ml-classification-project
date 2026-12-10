"""Day 4 — ML Classification Project: compare the 3 models properly.

Run:  python compare.py
       (run train.py first — this uses the same split and models)

What it does:
1. Loads titanic_clean.csv (891 rows x 8 columns, 0 missing values)
2. Uses the SAME train/test split as Day 3 (80/20, random_state=42,
   stratified, test set 179 passengers: 69 survived, 110 did not)
3. Trains the SAME 3 models: Logistic Regression, Decision Tree, SVM
4. Prints the confusion matrix for each model, in plain words:
   - Found survivors (TP): said "survived" and was right
   - Missed survivors (FN): said "did not survive" but they did
   - False alarms (FP): said "survived" but they did not
   - Correct "did not survive" (TN): said "did not survive" and was right
5. Saves one chart (confusion_comparison.png)

Expected results (from Day 3, verified):
  Logistic Regression: found 48, missed 21, false alarms 12
  Decision Tree:       found 52, missed 17, false alarms 18
  SVM:                 found 43, missed 26, false alarms 8
If your numbers are different, stop and check — the split or the
models changed.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("titanic_clean.csv")

# Same features and same split as train.py (Day 3)
X = pd.get_dummies(df.drop(columns=["survived"]), columns=["sex", "embarked"], drop_first=True)
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Test set:", len(y_test), "passengers —",
      int(y_test.sum()), "survived,", int((1 - y_test).sum()), "did not.")

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({"model": name, "found": tp, "missed": fn, "false alarms": fp, "correct no": tn})
    print(f"\n{name}")
    print(f"  Found survivors (right):     {tp} of 69")
    print(f"  Missed survivors:            {fn}")
    print(f"  False alarms:                {fp}")
    print(f"  Correct 'did not survive':   {tn} of 110")

results = pd.DataFrame(rows)

# Chart: found vs missed vs false alarms, per model
results.plot(kind="bar", x="model",
             y=["found", "missed", "false alarms"])
plt.title("What each model got right and wrong (test set, 179 passengers)")
plt.xlabel("model")
plt.ylabel("passengers")
plt.tight_layout()
plt.savefig("confusion_comparison.png")
plt.close()
print("\nSaved: confusion_comparison.png")
print("Day 4 done — add this table to the README, then upload")
print("compare.py and confusion_comparison.png to GitHub.")
