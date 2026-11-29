# Diabetes Risk Prediction — Pima Indians Diabetes Database

Repo 01 of the GitHub 200-notebooks project.

A reproduction and extension of a Kaggle notebook, with a full 30-cell EDA,
model training and validation.

Training and results are identical to the checked baseline (same split, seed 42,
same preprocessing, same 3 models and tuned versions). Only the variable names
were renamed consistently throughout the notebook, and 10 extra EDA cells
(EDA 21–30) were added. No new models were added and nothing in the training
pipeline was changed.

- **Source notebook:** https://www.kaggle.com/code/oshiurrahman/242-16-037-20-a-cis313-assignment
- **Source author:** oshiurrahman — published 2026-11-28 — License: Apache 2.0
- **Dataset:** Pima Indians Diabetes Database — 768 rows, 8 features, target `Outcome` (0 = non-diabetic, 1 = diabetic)
- **Notebook:** `diabetes-risk-prediction-pima.ipynb` (46 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Results (reproduced, test set n=154, seed 42)

The downloaded source file has no stored outputs, so there is no source-claimed
accuracy in the file to compare against. These numbers were produced by
re-running the code.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| Random Forest | 0.7403 | 0.6522 | 0.5556 | 0.6000 | 0.8168 |
| k-NN (k=5) | **0.7532** | 0.6600 | 0.6111 | 0.6346 | 0.7899 |
| Logistic Regression (C=10, tuned) | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| Random Forest (depth=10, tuned) | **0.7532** | 0.6818 | 0.5556 | 0.6122 | 0.8130 |
| k-NN (k=15, tuned) | 0.7403 | 0.6522 | 0.5556 | 0.6000 | 0.8068 |

5-fold CV (training set): Logistic Regression F1 0.6511, Random Forest F1 0.6426,
k-NN (k=5) F1 0.5876. Strongest feature: Glucose, then BMI.

## What's inside

- `diabetes-risk-prediction-pima.ipynb` — clean notebook: 46 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
  preprocessing, 3 models + tuning, validation (CV, confusion matrices, ROC, classification reports, fairness check)
- `data/diabetes.csv` — dataset (768 rows)
- `outputs/figures/` — 30 PNG charts
- `outputs/tables/` — 18 CSV tables (model comparison, CV, classification report, dataset summary, …)
- `REPORT.md` — complete report (claimed vs reproduced, validation, limitations)

## How to run

```bash
cd 01-diabetes-risk-prediction-pima
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  diabetes-risk-prediction-pima.ipynb \
  --output diabetes-risk-prediction-pima.ipynb \
  --ExecutePreprocessor.timeout=300
```

Runs in about 1 minute and regenerates `outputs/figures/` and `outputs/tables/`.

## License / attribution

Source notebook by oshiurrahman, Apache 2.0:
https://www.kaggle.com/code/oshiurrahman/242-16-037-20-a-cis313-assignment

This reproduction is released under the same Apache 2.0 terms. Please credit
the original author when reusing it. This is a learning notebook, not a medical
diagnosis tool.
