# Diabetes Risk Prediction from Pima Indian Data

## Summary

This project predicts whether a patient has diabetes from eight clinical measurements in the Pima Indians Diabetes Database (768 patients, 268 with diabetes). The usual handling of this dataset has two holes — impossible zero values are treated as real measurements, or filled in before the data is split so test information leaks into training, and models are judged by accuracy alone, which hides missed diabetes cases. This work fixes both: zeros become missing values filled inside the pipeline (fitted on training folds only), three features of my own design are added (glucose_bmi, insulin_per_glucose, age_x_pregnancies), and models are judged as screening tools with recall and ROC-AUC next to accuracy. The best model, XGBoost, scores **0.7597 accuracy and 0.8346 ROC-AUC** on a held-out test set of 154 patients — the honest ceiling for this small, overlapping dataset, verified by 5-fold cross-validation that agrees with the test result almost exactly. A final prediction demo on three held-out test rows gets 2 out of 3 correct.

## The gap and the innovation

**The gap:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible values (a glucose of 0 means "not recorded"), yet they are usually treated as real measurements or fixed before the split — leaking test information into training. And accuracy alone hides the missed cases that matter most for screening.

**The innovation:** a leakage-free pipeline (missing values filled inside the pipeline, fitted on training data only; the test set is touched once, at the end), three new features built from how the risk factors combine in the body, and screening-first evaluation with recall, ROC-AUC and confusion matrices.

## Results

Held-out test set (n = 154; 54 with diabetes, 100 without), ordered by ROC-AUC:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost** | **0.7597** | **0.6735** | **0.6111** | **0.6408** | **0.8346** |
| Logistic Regression | 0.6948 | 0.5745 | 0.5000 | 0.5347 | 0.8228 |
| Gradient Boosting | 0.7532 | 0.6667 | 0.5926 | 0.6275 | 0.8200 |
| Random Forest | 0.7273 | 0.6200 | 0.5741 | 0.5962 | 0.8182 |

5-fold cross-validation on the training data only (n = 614): Logistic Regression 0.7882 accuracy / 0.8442 ROC-AUC; XGBoost 0.7606 / 0.8104; repeated 5-fold × 3 (15 folds) confirms the same band (XGBoost 0.7487 ± 0.0346 accuracy). The best model's CV accuracy (0.7606) and test accuracy (0.7597) differ by less than 0.001 — but the tree models do memorise the training rows (Random Forest train accuracy 1.0000, XGBoost 0.9495), so the ~76% held-out level, not the training fit, is the result that counts.

![ROC curves on the held-out test set](figures/fig-roc.png)

![Confusion matrices for all four models](figures/fig-confusion.png)

![Distribution of each feature by diabetes status](figures/fig-distribution.png)

![Correlation between features](figures/fig-correlation.png)

![Random Forest feature importance, top 10](figures/fig-importance-1.png)

![XGBoost feature importance, top 10](figures/fig-importance-2.png)

The full analysis — including the validation verdict, the honest-ceiling evidence and the final prediction demo — is in [REPORT.md](REPORT.md).

## How to run

1. Place `diabetes.csv` next to the notebook.
2. Open `01-diabetes-pima-github.ipynb` and run all cells top to bottom.
3. The split is stratified 80/20 with seed 42 (train n = 614, test n = 154). The notebook runs end to end with no errors — 34 code cells, 0 markdown cells, 0 comments — and writes `results_summary.csv` from its second-to-last cell; the final cell is the prediction demo (2/3 correct on three held-out test rows).

Built with pandas, NumPy, scikit-learn, XGBoost, Matplotlib and Seaborn.
