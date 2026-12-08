# ML Classification Project — in progress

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

## Day 2 cleaning (script ready, verified Dec 8, 2026 — run it Dec 9)
`clean.py` is ready and was test-run here: 891 rows × 12 columns, **0 missing
values left**. It saves `data/titanic_clean.csv` plus 3 charts
(`age_distribution.png`, `survival_by_class.png`, `missing_before_after.png`).
- Dropped `deck` (688/891 missing, 77%), `alive` (same info as the target —
  keeping it would leak the answer), and `embark_town` (duplicates `embarked`).
- Filled Age (177 missing) with the median age of that passenger's class:
  1st 37.0, 2nd 29.0, 3rd 24.0. Filled Embarked (2 missing) with S (Southampton).
- After cleaning, survival by class is unchanged: 1st 63.0%, 2nd 47.3%, 3rd 24.2%;
  median fare by class: 1st $60.29, 2nd $14.25, 3rd $8.05.

## Plan
- [x] Day 1 (Dec 8): load + explore, charts for target balance
- [ ] Day 2 (Dec 9): clean data, handle missing values, 2–3 charts — run `python clean.py`
- [ ] Day 3 (Dec 10): train/test split; train Logistic Regression, Decision Tree, SVM
- [ ] Day 4 (Dec 11): compare precision, recall, F1; note which model won and why
- [ ] Day 5 (Dec 12): README with results table + charts, push to GitHub

## How to run
```bash
pip install -r requirements.txt
python explore.py        # prints the exploration + saves 2 charts
python clean.py          # Day 2: saves data/titanic_clean.csv + 3 charts
# or open notebook.ipynb in Jupyter / VS Code
```

## Status
In progress — no model results yet. Results will be added here only after
they actually run, with the real precision / recall / F1 numbers.
