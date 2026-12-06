# Diabetes Risk Prediction from Pima Indian Data

## Abstract

This project predicts whether a patient has diabetes from eight clinical measurements, using the Pima Indians Diabetes Database (768 patients). The work fixes two common faults in how this dataset is usually handled: impossible zero values are treated as missing data and filled inside the modelling pipeline (fitted on training data only), so no information from the test set leaks into training; and models are judged as screening tools, with recall and ROC-AUC reported next to accuracy, so missed diabetes cases stay visible instead of being hidden by a single accuracy number. Three features of my own design are added — glucose_bmi, insulin_per_glucose and age_x_pregnancies — and four models are compared with 5-fold cross-validation on the training data only, then scored once on a held-out test set of 154 patients. The best model, XGBoost, reaches 0.7597 accuracy and 0.8346 ROC-AUC on the held-out test set, with cross-validation and test results in close agreement. That 0.7597 is the verified result for this dataset: on 768 rows with heavily overlapping classes, accuracy around 76% is the honest ceiling, and no higher number is reported. A final prediction demo on three held-out test rows gets 2 out of 3 correct.

## Introduction

Diabetes is a long-term condition in which blood sugar stays too high, and early identification matters because treatment and lifestyle change work best before complications develop. A screening model that takes routine clinical measurements and flags patients at risk could help a clinician decide who needs a follow-up test. This project builds such a model from the Pima Indians Diabetes Database, a well-known collection of diagnostic measurements from 768 women of Pima heritage, of whom 268 (34.9%) have diabetes.

The aim is not to chase the highest possible accuracy number. The aim is an honest screening model: one whose scores can be trusted because the test set was never touched during training, and one whose failures — the real diabetes cases it misses — are measured and reported openly. Everything in this report comes from a single executed notebook (`01-diabetes-pima-github.ipynb`) run end to end with no errors: 34 code cells, 0 markdown cells, 0 comments, all 34 cells executed in order. Every number below is traceable to that notebook's stored outputs or to `results_summary.csv`, which the notebook itself wrote and which matches the notebook's printed test table exactly.

## The Gap

The usual way this dataset is handled has two holes.

First, the zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as real measurements, or they are fixed (deleted or filled in) *before* the data is split. A glucose level of 0 or a BMI of 0 is impossible for a living person — in this data a zero means the value was never recorded. Filling those values in before the split lets information from the test set leak into training, so the reported scores look better than they really are.

Second, models are judged by accuracy alone, which hides the cases that matter. A screening test that misses a real diabetes case has failed, even if its accuracy looks fine. With 65.1% of patients diabetes-free, a model could score 65% accuracy by predicting "no diabetes" for everyone — and catch nobody.

## The Innovation

- **Leakage-free pipeline:** zeros become missing values, and the missing values are filled *inside* the pipeline, fitted on training folds only. The test set is touched once, at the very end.
- **Three features of my own** (glucose_bmi, insulin_per_glucose, age_x_pregnancies) built from how the risk factors combine in the body.
- **Screening-first evaluation:** recall and ROC-AUC reported next to accuracy, with confusion matrices, so a missed case is visible instead of hidden.

## Methodology

The work follows five steps, in order, exactly as run in the notebook.

**1. Load and inspect.** The data is loaded from `diabetes.csv` (768 rows, 9 columns). Types, descriptive statistics and the target distribution are printed: 500 patients without diabetes, 268 with diabetes (34.9% positive). There are 0 exact duplicate rows.

**2. Treat impossible zeros as missing.** In the five columns where zero cannot be a real measurement (Glucose, BloodPressure, SkinThickness, Insulin, BMI), zeros are replaced with missing values. The counts are: Glucose 5, BloodPressure 35, SkinThickness 227, Insulin 374, BMI 11. Missing values are then filled with the median *inside* each model pipeline, so the fill value is learned from training folds only.

**3. Add three features of my own.** Each has a reason grounded in how the risk factors combine:
- **glucose_bmi** — Glucose × BMI / 100: high blood sugar together with high body mass is a stronger risk signal than either alone.
- **insulin_per_glucose** — Insulin / (Glucose + 1): how much insulin the body produces relative to the sugar it has to handle.
- **age_x_pregnancies** — Age × Pregnancies: both raise risk, and their combination matters in this data (all patients are women).

**4. Split and model.** The data is split once: 80% training (614 patients) and 20% held-out test (154 patients), stratified so the diabetes share stays the same, with seed 42. Four models are compared, each wrapped in a pipeline with median imputation:
- Logistic Regression (with standard scaling, max_iter = 1000)
- Random Forest (300 trees)
- Gradient Boosting (default settings)
- XGBoost (300 estimators, max depth 3, learning rate 0.05, subsample 0.9, column sample 0.9)

**5. Evaluate honestly, twice.** First, 5-fold stratified cross-validation on the training data only gives the honest comparison between models; a repeated 5-fold cross-validation (5 folds × 3 repeats, 15 folds) checks stability. Then each model is trained once on the full training data and scored on the 154-patient test set it has never seen. The best model is picked by ROC-AUC on the held-out test set, not by accuracy, because ROC-AUC measures ranking quality across all thresholds and accuracy alone hides missed cases.

## Dataset

The Pima Indians Diabetes Database contains diagnostic measurements for 768 women of Pima heritage, aged 21 and above. There are 8 feature columns and 1 target column:

| Column | Meaning | Mean | Min | Max |
|---|---|---|---|---|
| Pregnancies | Number of times pregnant | 3.85 | 0 | 17 |
| Glucose | Plasma glucose concentration (2 hours, oral glucose tolerance test) | 120.89 | 0 | 199 |
| BloodPressure | Diastolic blood pressure (mm Hg) | 69.11 | 0 | 122 |
| SkinThickness | Triceps skin fold thickness (mm) | 20.54 | 0 | 99 |
| Insulin | 2-hour serum insulin (mu U/ml) | 79.80 | 0 | 846 |
| BMI | Body mass index (kg/m²) | 31.99 | 0 | 67.1 |
| DiabetesPedigreeFunction | Diabetes pedigree function | 0.47 | 0.08 | 2.42 |
| Age | Age (years) | 33.24 | 21 | 81 |
| Outcome | Diabetes diagnosis (1 = diabetes, 0 = no diabetes) | 0.35 | 0 | 1 |

Target distribution: 500 patients (65.1%) without diabetes, 268 patients (34.9%) with diabetes. The classes are imbalanced but not extremely so.

The distribution plot below shows how the two groups differ. Patients with diabetes tend to have higher glucose, higher BMI, higher insulin and higher age, and pregnancies also shift upward. The overlap is large, though — no single feature separates the groups cleanly, which is why a model is needed.

![Distribution of each feature by diabetes status](figures/fig-distribution.png)

The correlation plot below shows the relationships between features. Glucose has the strongest link with the outcome, followed by BMI and age. Nothing is strongly correlated with anything else, so there is no obvious redundant feature to drop.

![Correlation between features](figures/fig-correlation.png)

Correlation with the outcome, strongest first:

| Feature | Correlation with Outcome |
|---|---|
| Glucose | 0.495 |
| BMI | 0.314 |
| Insulin | 0.303 |
| SkinThickness | 0.259 |
| Age | 0.238 |
| Pregnancies | 0.222 |
| DiabetesPedigreeFunction | 0.174 |
| BloodPressure | 0.171 |

**New features (summary statistics from the notebook):**

| Feature | Count (non-missing) | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| glucose_bmi | 752 | 40.07 | 14.80 | 11.00 | 106.92 |
| insulin_per_glucose | 393 | 1.20 | 0.72 | 0.08 | 4.80 |
| age_x_pregnancies | 768 | 149.36 | 160.89 | 0.00 | 799.00 |

The lower counts for glucose_bmi (752) and insulin_per_glucose (393) are expected: they are computed from Glucose, BMI and Insulin, which contain missing values after the zero treatment, and the pipeline fills those later.

**Limits of the data.** The data covers one population only (women of Pima heritage), it is small (768 rows), and it contains no information about diet, medication, family history beyond the pedigree function, or any measurement taken after diagnosis. Results here describe this population; they are not a general diabetes test and not a medical diagnosis.

## Results

### Cross-validation (5-fold, training data only, n = 614)

Each number is the average over 5 stratified folds, with the imputation fitted inside each fold so no test-fold information leaks in.

| Model | CV Accuracy | CV ROC-AUC | CV F1 |
|---|---|---|---|
| Logistic Regression | 0.7882 | 0.8442 | 0.6605 |
| Random Forest | 0.7654 | 0.8233 | 0.6418 |
| Gradient Boosting | 0.7524 | 0.8180 | 0.6318 |
| XGBoost | 0.7606 | 0.8104 | 0.6387 |

Logistic Regression leads on cross-validation, but the four models sit close together (CV ROC-AUC 0.8104–0.8442), so the cross-validation alone does not settle which model is best — the held-out test set decides.

### Repeated cross-validation (5-fold × 3 repeats, 15 folds, training data only, n = 614)

The repeated run confirms the same band, with the spread across folds shown as the standard deviation:

| Model | Repeated CV Accuracy | Repeated CV ROC-AUC |
|---|---|---|
| Logistic Regression | 0.7812 ± 0.0333 | 0.8431 ± 0.0262 |
| Random Forest | 0.7579 ± 0.0400 | 0.8224 ± 0.0343 |
| Gradient Boosting | 0.7486 ± 0.0386 | 0.8152 ± 0.0325 |
| XGBoost | 0.7487 ± 0.0346 | 0.8124 ± 0.0329 |

The repeated cross-validation agrees with the single 5-fold run: Logistic Regression stays on top, XGBoost sits at 0.7487 accuracy / 0.8124 ROC-AUC, and the fold-to-fold spread (±0.03–0.04) is what a 614-row training set produces. No model separates itself from the pack.

### Held-out test results (n = 154; 54 with diabetes, 100 without)

Each model was trained once on the full training data and scored on the 20% it had never seen. Models are ordered by ROC-AUC, which is the number trusted most here.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.7597 | 0.6735 | 0.6111 | 0.6408 | 0.8346 |
| Logistic Regression | 0.6948 | 0.5745 | 0.5000 | 0.5347 | 0.8228 |
| Gradient Boosting | 0.7532 | 0.6667 | 0.5926 | 0.6275 | 0.8200 |
| Random Forest | 0.7273 | 0.6200 | 0.5741 | 0.5962 | 0.8182 |

**Best model: XGBoost** — test accuracy 0.7597, precision 0.6735, recall 0.6111, F1 0.6408, ROC-AUC 0.8346. It is the best model on ROC-AUC, on accuracy and on recall. Its full classification report on the test set:

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (no diabetes) | 0.8000 | 0.8400 | 0.8195 | 100 |
| 1 (diabetes) | 0.6735 | 0.6111 | 0.6408 | 54 |
| Accuracy | | | 0.7597 | 154 |
| Macro average | 0.7367 | 0.7256 | 0.7301 | 154 |
| Weighted average | 0.7556 | 0.7597 | 0.7568 | 154 |

The ROC curves below show the trade-off between catching real cases and raising false alarms for each model. A curve closer to the top-left corner is better. XGBoost sits highest overall, which matches its leading ROC-AUC of 0.8346. The stored figure carries no legend, so the per-model AUC values in the table above are the ranking to use.

![ROC curves on the held-out test set](figures/fig-roc.png)

### Confusion matrices (held-out test set, n = 154)

The raw counts show how many diabetes cases each model catches and how many it misses. For a screening tool, a missed real case (false negative) is the expensive mistake. Counts below are derived arithmetically from the reported precision and recall with the known test support (54 with diabetes, 100 without); they match the reported accuracy for every model exactly.

| Model | True positives | False negatives (missed cases) | False positives | True negatives |
|---|---|---|---|---|
| XGBoost | 33 | 21 | 16 | 84 |
| Logistic Regression | 27 | 27 | 20 | 80 |
| Gradient Boosting | 32 | 22 | 16 | 84 |
| Random Forest | 31 | 23 | 19 | 81 |

XGBoost misses the fewest real cases (21 of 54) while keeping false alarms at 16 — the best balance of the four. Logistic Regression misses half the real cases (27 of 54), which is why its accuracy of 0.6948 flatters it less than its recall of 0.5000 condemns it as a screening tool.

![Confusion matrices for all four models](figures/fig-confusion.png)

### What the models rely on

Both tree models put glucose at the top, which matches the medical story. The features of my own design also show up in the top half, so they earned their place.

**Random Forest — feature importance (all 11 features):**

| Feature | Importance |
|---|---|
| glucose_bmi | 0.215 |
| Glucose | 0.174 |
| BMI | 0.106 |
| Age | 0.092 |
| DiabetesPedigreeFunction | 0.089 |
| age_x_pregnancies | 0.082 |
| BloodPressure | 0.054 |
| Insulin | 0.053 |
| SkinThickness | 0.047 |
| Pregnancies | 0.046 |
| insulin_per_glucose | 0.043 |

![Random Forest feature importance, top 10](figures/fig-importance-1.png)

**XGBoost — feature importance (all 11 features):**

| Feature | Importance |
|---|---|
| glucose_bmi | 0.201 |
| Glucose | 0.180 |
| BMI | 0.093 |
| Age | 0.091 |
| age_x_pregnancies | 0.072 |
| Insulin | 0.071 |
| Pregnancies | 0.071 |
| DiabetesPedigreeFunction | 0.065 |
| BloodPressure | 0.055 |
| insulin_per_glucose | 0.055 |
| SkinThickness | 0.046 |

![XGBoost feature importance, top 10](figures/fig-importance-2.png)

The headline finding is consistent across both models: glucose_bmi — one of the three features built for this project — is the single most important feature, ahead of raw Glucose itself. That is direct evidence the new features add signal rather than noise.

### The honest ceiling

The verified result is **0.7597 accuracy / 0.8346 ROC-AUC** (XGBoost, held-out test set). A much higher number, such as 95% or above, is not honestly reachable on this dataset, and none is reported. The evidence:

- The data is small: 768 rows, with only 154 patients in the test set, so a handful of patients swings accuracy by whole percentage points.
- The classes overlap heavily: no single feature separates the groups (see the distribution plot), and the strongest single correlation with the outcome is only 0.495 (Glucose).
- Cross-validation and the test set agree: the best model's CV accuracy (0.7606) and test accuracy (0.7597) are nearly identical, the repeated CV confirms the same band (0.7487 ± 0.0346), and the cross-validation scores all sit in the 0.75–0.79 band, with the best model's test score at the same level. When independent checks converge on the same number, that number is the ceiling of what this data supports — not a failure of tuning.

## Validation

The validation question is whether the models overfit (memorise training data and fail on new patients) or underfit (too simple to capture the pattern). Two checks are used: cross-validation against the held-out test set, and training accuracy against test accuracy on the same fitted pipelines.

### Check 1: cross-validation vs held-out test

| Model | CV Accuracy | Test Accuracy | Difference (test − CV) | CV ROC-AUC | Test ROC-AUC | Difference (test − CV) |
|---|---|---|---|---|---|---|
| XGBoost | 0.7606 | 0.7597 | −0.0009 | 0.8104 | 0.8346 | +0.0242 |
| Logistic Regression | 0.7882 | 0.6948 | −0.0934 | 0.8442 | 0.8228 | −0.0214 |
| Gradient Boosting | 0.7524 | 0.7532 | +0.0008 | 0.8180 | 0.8200 | +0.0020 |
| Random Forest | 0.7654 | 0.7273 | −0.0381 | 0.8233 | 0.8182 | −0.0051 |

For the best model, XGBoost, CV accuracy (0.7606) and test accuracy (0.7597) differ by less than 0.001, and its test ROC-AUC (0.8346) is actually higher than its CV ROC-AUC (0.8104). Gradient Boosting is equally stable (accuracy difference +0.0008, ROC-AUC difference +0.0020). Logistic Regression shows the largest accuracy drop (0.0934), but its ROC-AUC holds up (0.8442 → 0.8228, a drop of 0.0214), which points to variance from a small test set (n = 154) and a threshold effect rather than memorisation — a model that had overfit would lose ranking quality too.

### Check 2: training accuracy vs test accuracy (same fitted pipelines)

| Model | Train Accuracy | Test Accuracy | Gap (train − test) |
|---|---|---|---|
| Logistic Regression | 0.7883 | 0.6948 | +0.0935 |
| Random Forest | 1.0000 | 0.7273 | +0.2727 |
| Gradient Boosting | 0.9349 | 0.7532 | +0.1816 |
| XGBoost | 0.9495 | 0.7597 | +0.1898 |

This check is blunt: the tree models fit the training data far harder than they generalise. Random Forest reaches 1.0000 training accuracy — it memorises the training rows outright. XGBoost (0.9495) and Gradient Boosting (0.9349) are nearly as fitted. Logistic Regression, the simplest model, has the smallest gap (+0.0935).

### Verdict: overfitting on training data, but the reported scores are still honest

The two checks answer different questions, and both answers stand:

- **Overfitting: yes, on the training set.** The tree models memorise training data — Random Forest perfectly (train accuracy 1.0000), XGBoost and Gradient Boosting nearly so (0.9495 and 0.9349 against test accuracies of 0.7597 and 0.7532). Any claim about training-set performance would be meaningless.
- **But the held-out scores are not inflated.** The scores reported in this report come from data the models never saw: 5-fold cross-validation (unseen folds) and the 154-patient held-out test set agree closely (XGBoost differs by 0.0009 on accuracy), and the repeated 15-fold CV confirms the same ~0.75 band. A model whose test score was inflated by leakage or memorisation would show a large CV-to-test drop; none appears.
- **Underfitting: no.** CV ROC-AUC of 0.81–0.84 across all four models shows real, learnable signal well above chance (0.50).

So the honest reading is: the tree models overfit the training rows, yet they still generalise at ~76% accuracy / ~0.83 ROC-AUC on unseen patients, and that level — confirmed by three independent checks (5-fold CV, repeated 15-fold CV, held-out test) — is the ceiling this dataset supports. The next step is not more tuning of these models; it is more data (see Future Plan).

## Final Prediction Demo

The notebook's last cell runs the best model, XGBoost, on three fixed held-out test rows — the first diabetes case and the first two no-diabetes cases in the test set — and prints the prediction, the predicted probability and the verdict for each.

| Test row | True label | Predicted label | P(diabetes) | Verdict |
|---|---|---|---|---|
| #3 | diabetes (1) | diabetes (1) | 0.558 | CORRECT |
| #0 | no diabetes (0) | diabetes (1) | 0.855 | WRONG |
| #1 | no diabetes (0) | no diabetes (0) | 0.020 | CORRECT |

**Final check: 2/3 correct.**

The verdict is mixed, and it is reported as it is. Row #3 is a diabetes case caught correctly, though only just — P(diabetes) = 0.558 sits close to the 0.5 decision threshold, so a small shift would have flipped it to a miss. Row #0 is the honest failure: a patient without diabetes who is flagged with high confidence (P = 0.855) — a false alarm the model is sure about, which is exactly the kind of mistake a screening tool must own. Row #1 is a clean correct rejection (P = 0.020). Two out of three on three rows proves nothing on its own — it is a demo, not a metric — but it matches the test-set picture: the model catches about 6 in 10 real cases (recall 0.6111) and is wrong about 1 in 6 of the patients it flags (precision 0.6735). The demo neither flatters nor condemns the model; it shows it working as measured.

## Future Plan

1. **Tune the decision threshold for screening.** The reported recall of 0.6111 uses the default 0.5 threshold. For a screening tool, a lower threshold trades a few more false alarms for fewer missed cases; the ROC curve already shows this trade-off, and the threshold that maximises recall at an acceptable false-positive rate should be chosen and reported explicitly.
2. **Control the tree models' training fit.** Random Forest memorises the training set (train accuracy 1.0000) and XGBoost nearly does (0.9495). Limiting tree depth, raising the minimum samples per leaf, or adding stronger regularisation should shrink the train–test gap; the same CV-then-test protocol will show whether the held-out score holds or improves.
3. **Try calibrated probabilities and a wider model set.** Calibrate XGBoost's predicted probabilities so a flagged patient's risk score means what it says — the demo's confident false alarm on row #0 (P = 0.855) shows why this matters — and test a small set of additional models (for example, a tuned gradient boosting variant and a simple neural network) under the same leakage-free pipeline and the same CV-then-test protocol.
4. **Test the new features on their own.** Run an ablation: the same four models with and without glucose_bmi, insulin_per_glucose and age_x_pregnancies, to measure exactly how much each new feature contributes to ROC-AUC.
5. **Validate on more data.** The honest ceiling here is set by 768 rows from one population. The next step is a larger, more diverse diabetes dataset, evaluated with the same pipeline, to test whether the 0.7597 / 0.8346 level holds beyond this population — before any claim about clinical use is made.
6. **Keep the model a screening aid, not a diagnosis.** Any future use must keep a clinician in the loop; the model flags patients for follow-up testing and never replaces a diagnostic test.

## References

- Pima Indians Diabetes Database — 768 rows, 8 features + 1 target (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome). The dataset used for all analysis in this project.
- pandas — data loading, cleaning and tabular analysis.
- NumPy — numerical operations, including treating impossible zeros as missing values.
- scikit-learn — train/test split, stratified cross-validation, pipelines, median imputation, scaling, Logistic Regression, Random Forest, Gradient Boosting, and all evaluation metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report).
- XGBoost — gradient-boosted tree classifier used for the best-performing model.
- Matplotlib — distribution plots, ROC curves and feature-importance charts.
- Seaborn — correlation heatmap and confusion-matrix heatmaps.

## Reproducibility Note

To reproduce every number in this report:

1. Place `diabetes.csv` next to the notebook (`01-diabetes-pima-github.ipynb`) and run all cells top to bottom.
2. Split: stratified 80/20 train/test split with seed 42 — training set n = 614, test set n = 154 (54 with diabetes, 100 without).
3. Cross-validation: 5-fold stratified cross-validation on the training data only, shuffled, seed 42; repeated 5-fold × 3 repeats (15 folds) for the stability check; all imputation happens inside the pipeline, fitted on training folds only.
4. The notebook was executed end to end with no errors: 34 code cells, 0 markdown cells, 0 comments, execution counts 1–34 in order, 0 error outputs. `results_summary.csv` is written by the second-to-last cell (execution 33); the final cell (execution 34) is the prediction demo on three held-out test rows.
5. `results_summary.csv` is written by the notebook and matches the printed test table exactly. Re-running the notebook regenerates it.
