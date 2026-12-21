# ML Classification Project

Computer Science senior, Quincy College (graduating May 2027).
Building in public: this is Project 1 of 4, started the week of Dec 8, 2026.

## Dataset
**Titanic** — 891 passengers, loaded with `seaborn.load_dataset("titanic")`
(no Kaggle account needed).
Target: `survived` (0 = did not survive, 1 = survived).
Source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

Why Titanic over Heart Disease: 891 rows vs ~303, a target anyone can
understand, and real missing-data decisions (Age, Deck) to show cleaning work.
Heart Disease is a good follow-up, not the starter.

## Day 1 findings (verified Dec 8, 2026)
- Shape: **891 rows × 15 columns**
- Target: 342 survived (38.4%), 549 did not (61.6%) — imbalanced, but not extreme
- Missing values: Age 177, Deck 688, Embarked 2, Embark_town 2
- Cleaning decision to make on Day 2: drop `deck` (77% missing); fill Age
  (median, or median by passenger class) instead of dropping those rows

## Day 2 cleaning (completed Dec 8, 2026)
`clean.py` was test-run here: 891 rows × 8 columns, **0 missing
values left**. It saves `titanic_clean.csv` plus 2 charts
(`survival_by_class.png`, `age_distribution.png`).
- Dropped `deck` (688/891 missing, 77%), plus `embark_town`, `alive`, `class`, `who`, `adult_male`, `alone` (duplicates of columns we keep).
- Filled Age (177 missing) with the median age of that passenger's class:
  1st 37.0, 2nd 29.0, 3rd 24.0. Filled Embarked (2 missing) with S (Southampton).
- Columns kept: survived, pclass, sex, age, sibsp, parch, fare, embarked.
- After cleaning, survival by class is unchanged: 1st 63.0%, 2nd 47.3%, 3rd 24.2%.

## Day 3 results (completed Dec 9, 2026 — run by Bhavika)
Trained Logistic Regression, Decision Tree, and SVM on the cleaned data
(891 rows × 8 columns). Train/test split 80/20, stratified, test set 179 passengers.

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.816 | 0.800 | 0.696 | 0.744 |
| Decision Tree | 0.804 | 0.743 | 0.754 | 0.748 |
| SVM | 0.810 | 0.843 | 0.623 | 0.717 |

Best model by F1: **Decision Tree (0.748)**, narrowly ahead of Logistic Regression (0.744).
SVM had the highest precision (0.843) but the lowest recall (0.623) — so accuracy alone does not tell the full story.
Files saved: `results.csv`, `model_comparison.png`.

## Day 4 results (completed Dec 10, 2026 — run by Bhavika)
Compared the 3 models on the same test set (179 passengers — 69 survived, 110 did not),
using the confusion matrix in plain words: found survivors, missed survivors, false alarms,
and correct "did not survive".

| Model | Found survivors | Missed survivors | False alarms | Correct "did not survive" |
| --- | --- | --- | --- | --- |
| Logistic Regression | 48 of 69 | 21 | 12 | 98 of 110 |
| Decision Tree | 52 of 69 | 17 | 18 | 92 of 110 |
| SVM | 43 of 69 | 26 | 8 | 102 of 110 |

Decision Tree found the most survivors (52), so it had the best recall — that is why it won
narrowly on F1 (0.748 vs 0.744). SVM was the most careful, with only 8 false alarms, but it
missed the most survivors (26). Accuracy alone does not tell the full story.
Files saved: `compare.py`, `confusion_comparison.png`.

## Plan
- [x] Day 1 (Dec 8): load + explore, charts for target balance
- [x] Day 2 (Dec 8): clean data, handle missing values, 2–3 charts — ran `python clean.py`
- [x] Day 3 (Dec 9): train/test split; train Logistic Regression, Decision Tree, SVM — ran `python train.py`
- [x] Day 4 (Dec 10): compare precision, recall, F1; note which model won and why — ran `python compare.py`
- [x] Day 5 (Dec 21): final README polish + push to GitHub

## How to run
```bash
pip install -r requirements.txt
python explore.py        # prints the exploration + saves 2 charts
python clean.py          # Day 2: saves titanic_clean.csv + 2 charts
python train.py          # Day 3: trains 3 models, saves results.csv + model_comparison.png
python compare.py        # Day 4: compares the 3 models, saves confusion_comparison.png
# or open notebook.ipynb in Jupyter / VS Code
```

## Status
Project complete Dec 21, 2026. Decision Tree found the most survivors (52 of 69), so it won narrowly on F1 (0.748). I learned that accuracy alone does not tell the full story; precision, recall, and F1 help compare models fairly.
