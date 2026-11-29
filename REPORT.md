# Diabetes Risk Prediction — Pima Indians Diabetes Database

## Complete Report — Repo 01 of the GitHub 200-Notebooks Project

**Notebook:** `diabetes-risk-prediction-pima.ipynb` (46 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**What changed in this rebuild (29 November 2026, revised instruction):**
training and results are identical to the checked baseline — same split
(seed 42), same preprocessing, same 3 models and tuned versions, and the
same verified numbers. Only the variable names were renamed consistently
throughout the notebook, and 10 extra EDA cells (EDA 21–30) were added.
No new models were added and nothing in the training pipeline was changed.

**No-markdown rebuild (29 November 2026, user rule):** all 46 markdown cells were
removed — the notebook is now 46 code cells only (0 markdown cells), each EDA
code cell starting with a short `print("EDA N")` line. It was re-executed
end-to-end and the results are unchanged (k-NN 0.7532, Random Forest 0.7403,
Logistic Regression 0.7078).

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/oshiurrahman/242-16-037-20-a-cis313-assignment |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/01-diabetes/242-16-037-20-a-cis313-assignment.ipynb` (55 KB, as downloaded) |
| Author | oshiurrahman (Kaggle username) |
| Published | 2026-11-28 |
| License | Apache 2.0 |
| Dataset used by the source | Pima Indians Diabetes Database |
| Models in the source | Logistic Regression, Random Forest, k-NN (k=5), with tuning and a fairness check |

**Attribution:** This repo is a reproduction and extension of the Kaggle notebook above.
The original work is by oshiurrahman, licensed under Apache 2.0. The new notebook,
the 30-cell EDA, the validation tables and this report are new work built on it.
The source notebook is kept unchanged in `_source-archive/01-diabetes/` for audit
only; it is not part of this repo folder.

**Important note on the source file:** The downloaded source `.ipynb` contains
**115 code cells, 0 markdown cells and 0 stored outputs** (all execution counts
are empty). That means **no accuracy, ROC-AUC or other result can be read from
the file itself** — there is no claimed number written in the file to copy.
Section 5 therefore lists the source claim as "not recorded in the file" and
compares it with the numbers produced by re-running the code. Nothing in this
report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 0–11:** imports (pandas, numpy, matplotlib, seaborn, scikit-learn).
- **Cell 12:** loads the data — `/kaggle/working/diabetes.csv` if present, otherwise
  downloads `https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv`.
- **Cells 13–33:** first look at the data, target counts, zero-as-missing check,
  count plots, pair plot, scatter plots, box plot, correlation heatmap.
- **Cells 34–49:** zeros replaced with NaN, train/test split (80/20, seed 42,
  stratified), median imputation (fit on train only), StandardScaler (fit on train only).
- **Cells 50–62:** Logistic Regression (`max_iter=1000`).
- **Cells 63–74:** Random Forest (`n_estimators=200`).
- **Cells 75–86:** k-NN (`k=5`).
- **Cell 87:** ROC curves for all three models.
- **Cells 88–89:** Random Forest learning curve.
- **Cells 90–92:** Random Forest feature importance, Logistic Regression coefficients.
- **Cells 93–101:** tuning — Logistic Regression C, Random Forest max_depth and n_estimators.
- **Cells 102–106:** best Random Forest (max_depth=10, n_estimators=200).
- **Cells 107–111:** tuning k-NN k, best k=15.
- **Cells 112–114:** fairness check by age group (under 40 vs 40 and over) for the tuned Random Forest.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Pima Indians Diabetes Database |
| Source used for this reproduction | The source notebook's own fallback URL: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv (same file the source loads in its cell 12) |
| Local copy in this repo | `data/diabetes.csv` (768 rows, 23 KB, saved from that URL) |
| Kaggle dataset attempt | `kaggle datasets download -d uciml/pima-indians-diabetes-database` returned **403 Forbidden** ("You don't have access to this resource"), so the Kaggle dataset could not be downloaded with the CLI. The fallback URL above was used instead — it is the exact URL the source notebook itself uses. |
| Rows | **768** |
| Columns | **9** — Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, **Outcome** (target) |
| Target | `Outcome`: 0 = non-diabetic, 1 = diabetic |
| Target distribution | 0: **500 (65.1%)**; 1: **268 (34.9%)**. The data is imbalanced — diabetics are the minority. |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, stratified, seed 42 → train **614** (400 non-diabetic, 214 diabetic), test **154** (100 non-diabetic, 54 diabetic) |

### Missing / zero handling

Zeros are physically impossible for five measurements, so they are treated as
missing values, exactly as in the source (cell 24 / cell 34):

| Column | Zeros (count) | Zeros (%) |
|---|---|---|
| Glucose | 5 | 0.7% |
| BloodPressure | 35 | 4.6% |
| SkinThickness | 227 | 29.6% |
| Insulin | 374 | 48.7% |
| BMI | 11 | 1.4% |

Handling: zeros in those five columns are replaced with NaN, then filled with
the **training-set median** (`SimpleImputer`, strategy="median", fitted on the
training set only, so no test information leaks). Training medians used:
Pregnancies 3.0, Glucose 117.0, BloodPressure 72.0, SkinThickness 29.0,
Insulin 125.0, BMI 32.4, DiabetesPedigreeFunction 0.38, Age 29.0.

Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| Pregnancies | 3.85 | 3.37 | 0 | 1 | 3 | 6 | 17 |
| Glucose | 120.89 | 31.97 | 0 | 99 | 117 | 140.25 | 199 |
| BloodPressure | 69.11 | 19.36 | 0 | 62 | 72 | 80 | 122 |
| SkinThickness | 20.54 | 15.95 | 0 | 0 | 23 | 32 | 99 |
| Insulin | 79.80 | 115.24 | 0 | 0 | 30.5 | 127.25 | 846 |
| BMI | 31.99 | 7.88 | 0 | 27.3 | 32 | 36.6 | 67.1 |
| DiabetesPedigreeFunction | 0.47 | 0.33 | 0.08 | 0.24 | 0.37 | 0.63 | 2.42 |
| Age | 33.24 | 11.76 | 21 | 24 | 29 | 41 | 81 |

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`eda_df`), so they cannot change the training
data or the results.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 768 rows × 9 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real patient records; Glucose/BMI/Age look informative |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean Glucose ≈ 121, mean BMI ≈ 32, mean Age ≈ 33; Insulin max 846 |
| 5 | Target balance | Counts, % and bar chart | 500 non-diabetic (65.1%) vs 268 diabetic (34.9%) — imbalanced |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs; zeros-as-missing: Insulin 374, SkinThickness 227 |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; Outcome has 2 values; Age 21–81 |
| 8 | Histograms of all features | 9 histograms | Glucose/BMI roughly bell-shaped; Insulin and SkinThickness strongly right-skewed |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 8 boxplots | Most outliers in Insulin; outliers kept — they are real values |
| 10 | Correlation matrix (numbers) | Full correlation table | Glucose–Outcome 0.47, BMI–Outcome 0.29, Age–Outcome 0.24 |
| 11 | Correlation heatmap | Heatmap of the same matrix | Glucose is the darkest cell in the Outcome column |
| 12 | Glucose distribution by Outcome | Histograms + KDE by Outcome | Diabetic median Glucose ≈ 140 vs ≈ 108 non-diabetic |
| 13 | BMI distribution by Outcome | Histograms + KDE by Outcome | Diabetic median BMI ≈ 34 vs ≈ 31; overlap is larger than Glucose |
| 14 | Age distribution by Outcome | Histograms + KDE by Outcome | Diabetic mean Age ≈ 37 vs ≈ 31; large overlap |
| 15 | Glucose vs BMI by Outcome | Scatter plot, coloured by Outcome | High Glucose + high BMI points more often to diabetes; no clean dividing line |
| 16 | Glucose vs Age by Outcome | Scatter plot, coloured by Outcome | Older patients with high Glucose are more often diabetic |
| 17 | Boxplot — Glucose by Outcome | Boxplot | Diabetic box sits clearly higher — Glucose is the best single feature |
| 18 | Boxplot — BMI by Outcome | Boxplot | BMI higher for diabetics, but boxes overlap more than Glucose |
| 19 | Group means by Outcome | Mean per feature, both groups | Diabetics higher on every feature; biggest gaps: Glucose +32, BMI +4.5, Age +6 |
| 20 | Pair relationships | Pair plot (Glucose, BMI, Age, Pregnancies) | Glucose separates the groups best; other features help only in combination |
| 21 | Pregnancies distribution by Outcome | Summary + histogram by Outcome | Pregnancies distribution shown by group; diabetes rate by count is in EDA 29 |
| 22 | BloodPressure distribution by Outcome | Summary + histogram by Outcome | Distribution shown by group; zeros in this column mean missing (see EDA 6) |
| 23 | SkinThickness and Insulin by Outcome | Summary + boxplots by Outcome | Both columns have many zeros-as-missing and long right tails |
| 24 | DiabetesPedigreeFunction by Outcome | Summary + histogram by Outcome | Heredity score distribution shown by group |
| 25 | Correlation of every feature with Outcome, ranked | Ranked table + bar chart | Glucose 0.467, BMI 0.293, Age 0.238, Pregnancies 0.222, Pedigree 0.174, Insulin 0.131, SkinThickness 0.075, BloodPressure 0.065 |
| 26 | Glucose bins vs diabetes rate | Bands + rate table and chart | <100: 0.073 (n=192); 100–125: 0.277 (n=274); 126–200: 0.593 (n=297). The >200 band is empty — Glucose max is 199 |
| 27 | BMI categories vs diabetes rate | Categories + rate table and chart | Underweight 0.000 (n=4); Normal 0.065 (n=108); Overweight 0.244 (n=180); Obese 0.462 (n=465) |
| 28 | Age bands vs diabetes rate | Bands + rate table and chart | 21–30: 0.216 (n=417); 31–40: 0.484 (n=157); 41–50: 0.566 (n=113); 51+: 0.469 (n=81) |
| 29 | Number of pregnancies vs diabetes rate | Rate per pregnancy count + chart | Rate generally rises with count (0: 0.342; 8: 0.579; 9: 0.643); counts of 14+ have n ≤ 2, so their 1.000 rates are noise |
| 30 | Zeros that mean missing, split by Outcome | Zero counts per column, by Outcome | Insulin zeros: 236 non-diabetic vs 138 diabetic; SkinThickness 139 vs 88; BloodPressure 19 vs 16; Glucose 3 vs 2; BMI 9 vs 2 — missingness is similar in both groups |

**Main EDA conclusions:** Glucose is by far the strongest single signal
(correlation with Outcome 0.47; diabetic median 140 vs 108). BMI, Age and
DiabetesPedigreeFunction help in combination. Insulin is very noisy
(48.7% zeros, max 846) and SkinThickness is missing for almost 30% of patients.
No two features are highly correlated with each other (all |r| < 0.55), so
multicollinearity is not a big problem. The new binned cells (EDA 26–28) show
the same story as rates: diabetes is rare at Glucose <100 (7.3%) and common
at Glucose 126–200 (59.3%), and rises from 6.5% (normal BMI) to 46.2% (obese).

---

## 4. Models

All models use the preprocessing in Section 2 (median imputation, train-only
fitting). Logistic Regression and k-NN use standardised features; Random Forest
uses the imputed (unscaled) features — exactly as in the source.

| Model | Settings (base) | Features |
|---|---|---|
| Logistic Regression | `max_iter=1000`, seed 42 | Scaled |
| Random Forest | `n_estimators=200`, seed 42 | Imputed, unscaled |
| k-NN | `k=5` | Scaled |

### Tuning (5-fold CV F1 on the training set, StratifiedKFold, shuffle, seed 42)

| Search | Grid | Best | Best CV F1 |
|---|---|---|---|
| Logistic Regression C | 0.01, 0.1, 1, 10, 100 | **C = 10** (tied with C = 100) | 0.6529 |
| Random Forest max_depth | None, 5, 7, 10, 15 | **max_depth = 10** | 0.6503 |
| Random Forest n_estimators (at depth 10) | 50, 100, 200, 300 | **n_estimators = 200** (tied with 300) | 0.6503 |
| k-NN k | 3, 5, 7, 9, 11, 15 | **k = 15** | 0.6319 |

Full tuning table: `outputs/tables/tuning_results.csv`.
Tuning gains are small (CV F1 improves by at most about 0.04 over the base k-NN),
which means the base models were already close to the best these settings can do.

Tuned models: Logistic Regression (C=10), Random Forest (n_estimators=200,
max_depth=10), k-NN (k=15).

---

## 5. Results — claimed vs reproduced accuracy

**Read this table carefully.** The source file has no stored outputs, so there
is **no source-claimed accuracy in the file** to compare against. The
"Claimed" column below is therefore honestly marked "not recorded in the file",
and the "Reproduced" column is what this project actually measured by running
the code (test set n=154, seed 42).

| Model | Claimed accuracy (source file) | Reproduced accuracy (this run) | Reproduced precision | Reproduced recall | Reproduced F1 | Reproduced ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | — not recorded in the file | **0.7078** | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| Random Forest | — not recorded in the file | **0.7403** | 0.6522 | 0.5556 | 0.6000 | 0.8168 |
| k-NN (k=5) | — not recorded in the file | **0.7532** | 0.6600 | 0.6111 | 0.6346 | 0.7899 |
| Logistic Regression (C=10, tuned) | — not recorded in the file | **0.7078** | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| Random Forest (depth=10, tuned) | — not recorded in the file | **0.7532** | 0.6818 | 0.5556 | 0.6122 | 0.8130 |
| k-NN (k=15, tuned) | — not recorded in the file | **0.7403** | 0.6522 | 0.5556 | 0.6000 | 0.8068 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** tuning did not change Logistic Regression at all
(C=10 gives the identical test predictions as C=1). The tuned Random Forest
matches the best base accuracy (0.7532) with better precision (0.6818 vs 0.6522).
The tuned k-NN (k=15) is actually slightly *worse* on the test set than k=5
(0.7403 vs 0.7532), even though k=15 was better in cross-validation — a reminder
that a single test split of 154 patients is noisy.

**Best test accuracy (tied, 0.7532):** Random Forest (depth=10, tuned) and
k-NN (k=5, base).
**Best ROC-AUC (0.8168):** Random Forest (base).
**Best F1 (0.6346):** k-NN (k=5, base).

---

## 6. Model validation

### 6.1 5-fold cross-validation (training set, n=614)

StratifiedKFold, 5 splits, shuffle, seed 42. Full table: `outputs/tables/cv_table.csv`.

| Model | CV F1 mean ± std | CV F1 scores | CV Accuracy mean | CV Accuracy scores |
|---|---|---|---|---|
| Logistic Regression | 0.6511 ± 0.0237 | 0.6389, 0.6494, 0.6944, 0.6494, 0.6234 | 0.7866 | 0.7886, 0.7805, 0.8211, 0.7805, 0.7623 |
| Random Forest | 0.6426 ± 0.0212 | 0.6579, 0.6190, 0.6757, 0.6353, 0.6250 | 0.7671 | 0.7886, 0.7398, 0.8049, 0.7480, 0.7541 |
| k-NN (k=5) | 0.5876 ± 0.0489 | 0.5556, 0.5783, 0.6842, 0.5618, 0.5581 | 0.7263 | 0.7398, 0.7154, 0.8049, 0.6829, 0.6885 |

Tuned models, same CV: Logistic Regression (C=10) F1 0.6529 ± 0.0266,
Accuracy 0.7866; Random Forest (depth=10) F1 0.6503 ± 0.0242, Accuracy 0.7736;
k-NN (k=15) F1 0.6319 ± 0.0491, Accuracy 0.7703.

**Reading:** CV accuracy is higher than test accuracy for Logistic Regression
(0.7866 vs 0.7078) and Random Forest (0.7671 vs 0.7403), so the single test
split was a bit unlucky for those models. k-NN is the least stable across folds
(CV F1 std 0.0489, the largest of the three).

### 6.2 Confusion matrices (test set, n=154; rows = true, columns = predicted)

| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Logistic Regression | [[82, 18], [27, 27]] |
| Random Forest | [[84, 16], [24, 30]] |
| k-NN (k=5) | [[83, 17], [21, 33]] |
| Logistic Regression (C=10, tuned) | [[82, 18], [27, 27]] |
| Random Forest (depth=10, tuned) | [[86, 14], [24, 30]] |
| k-NN (k=15, tuned) | [[84, 16], [24, 30]] |

Chart: `outputs/figures/confusion_matrices.png`.
Every model misses many true diabetes cases: false negatives are 21–27 out of
54 diabetic patients in the test set.

### 6.3 ROC-AUC

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.8130 |
| Random Forest | **0.8168** |
| k-NN (k=5) | 0.7899 |
| Logistic Regression (C=10, tuned) | 0.8130 |
| Random Forest (depth=10, tuned) | 0.8130 |
| k-NN (k=15, tuned) | 0.8068 |

Chart: `outputs/figures/roc_curves.png`. All models are clearly better than
chance (0.5) and close to each other; no model dominates the ROC curve.

### 6.4 Classification report (test set)

Full table: `outputs/tables/classification_report.csv`.

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Logistic Regression | Non-diabetic | 0.7523 | 0.8200 | 0.7847 | 100 |
| Logistic Regression | Diabetic | 0.6000 | 0.5000 | 0.5455 | 54 |
| Random Forest | Non-diabetic | 0.7778 | 0.8400 | 0.8077 | 100 |
| Random Forest | Diabetic | 0.6522 | 0.5556 | 0.6000 | 54 |
| k-NN (k=5) | Non-diabetic | 0.7981 | 0.8300 | 0.8137 | 100 |
| k-NN (k=5) | Diabetic | 0.6600 | 0.6111 | 0.6346 | 54 |

**Key weakness:** recall for the diabetic class is only 0.50–0.61. The models
miss 39–50% of true diabetes cases. For a screening tool, that is the number
that matters most, and it is not good enough for medical use.

### 6.5 Feature importance and coefficients

Random Forest feature importance (full table: `outputs/tables/feature_importance.csv`):
Glucose 0.2823, BMI 0.1611, DiabetesPedigreeFunction 0.1196, Age 0.1189,
Insulin 0.0956, BloodPressure 0.0758, Pregnancies 0.0752, SkinThickness 0.0714.

Logistic Regression coefficients (by absolute value): Glucose 1.1826,
BMI 0.6887, Pregnancies 0.3774, DiabetesPedigreeFunction 0.2333, Age 0.1478,
SkinThickness 0.0283, BloodPressure −0.0441, Insulin −0.0661.
Both methods agree: Glucose first, BMI second.

### 6.6 Learning curve (Random Forest)

Chart: `outputs/figures/learning_curve_rf.png`. Training F1 stays high while
validation F1 rises with more data and then flattens — the model is not
strongly overfitting, and more data would help only a little.

### 6.7 Fairness check (tuned Random Forest, by age group)

Full table: `outputs/tables/fairness_age.csv`.

| Age group | n | Diabetic (true) | Accuracy | Recall |
|---|---|---|---|---|
| Age < 40 | 115 | 36 | 0.7478 | **0.4444** |
| Age >= 40 | 39 | 18 | 0.7692 | **0.7778** |

Accuracy is similar in both groups, but recall is much lower for patients
under 40 (0.4444 vs 0.7778): the model misses more than half of the diabetic
patients under 40. That is the main fairness concern in this notebook. Note
the older group is small (n=39), so its recall estimate is noisy.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.

### Figures — `outputs/figures/` (30 files)

| File | Content |
|---|---|
| `eda05_target_balance.png` | Outcome bar chart (500 vs 268) |
| `eda08_histograms.png` | Histograms of all 9 columns |
| `eda09_boxplots.png` | Boxplots of all 8 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_glucose_by_outcome.png` | Glucose distribution by Outcome |
| `eda13_bmi_by_outcome.png` | BMI distribution by Outcome |
| `eda14_age_by_outcome.png` | Age distribution by Outcome |
| `eda15_glucose_vs_bmi.png` | Glucose vs BMI, coloured by Outcome |
| `eda16_glucose_vs_age.png` | Glucose vs Age, coloured by Outcome |
| `eda17_glucose_box_by_outcome.png` | Boxplot, Glucose by Outcome |
| `eda18_bmi_box_by_outcome.png` | Boxplot, BMI by Outcome |
| `eda20_pairplot.png` | Pair plot (Glucose, BMI, Age, Pregnancies) |
| `eda21_pregnancies_by_outcome.png` | Pregnancies distribution by Outcome |
| `eda22_bloodpressure_by_outcome.png` | BloodPressure distribution by Outcome |
| `eda23_skin_insulin_by_outcome.png` | SkinThickness and Insulin boxplots by Outcome |
| `eda24_pedigree_by_outcome.png` | DiabetesPedigreeFunction distribution by Outcome |
| `eda25_feature_outcome_corr.png` | Ranked correlation of each feature with Outcome |
| `eda26_glucose_bins.png` | Diabetes rate by Glucose band |
| `eda27_bmi_categories.png` | Diabetes rate by BMI category |
| `eda28_age_bands.png` | Diabetes rate by age band |
| `eda29_pregnancies_rate.png` | Diabetes rate by number of pregnancies |
| `eda30_zero_by_outcome.png` | Zeros that mean missing, by Outcome |
| `confusion_matrices.png` | Confusion matrices, all 3 base models |
| `roc_curves.png` | ROC curves, all 3 base models |
| `feature_importance.png` | Random Forest feature importance |
| `lr_coefficients.png` | Logistic Regression coefficients |
| `learning_curve_rf.png` | Random Forest learning curve (F1) |
| `tuning_lr_c.png` | Logistic Regression C vs CV F1 |
| `tuning_rf_depth.png` | Random Forest max_depth vs CV F1 |
| `tuning_knn_k.png` | k-NN k vs CV F1 |

### Tables — `outputs/tables/` (18 files)

| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Outcome counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_outcome.csv` | Mean per feature, by Outcome, with difference |
| `eda25_feature_outcome_corr.csv` | Ranked correlation of each feature with Outcome |
| `eda26_glucose_bins.csv` | Patient counts and diabetes rate by Glucose band |
| `eda27_bmi_categories.csv` | Patient counts and diabetes rate by BMI category |
| `eda28_age_bands.csv` | Patient counts and diabetes rate by age band |
| `eda29_pregnancies_rate.csv` | Patient counts and diabetes rate by number of pregnancies |
| `eda30_zero_by_outcome.csv` | Zero counts per column, split by Outcome |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — 6 models (base + tuned) |
| `cv_table.csv` | 5-fold CV F1 and accuracy, base models |
| `classification_report.csv` | Precision, recall, F1 per class, base models |
| `feature_importance.csv` | Random Forest feature importance |
| `tuning_results.csv` | All tuning grid results (CV F1 mean) |
| `fairness_age.csv` | Accuracy and recall by age group (tuned Random Forest) |

### Other files in this folder

| File | Content |
|---|---|
| `diabetes-risk-prediction-pima.ipynb` | **The new notebook** — 46 code cells, 0 markdown cells, executed, no errors |
| `242-16-037-20-a-cis313-assignment.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/01-diabetes/` for audit only |
| `data/diabetes.csv` | The dataset (768 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **No source claim to verify against.** The downloaded source file has no
   stored outputs, so "claimed accuracy" cannot be checked from the file.
   The reproduced numbers stand on their own; they were not compared with a
   Kaggle page score.
2. **Small, old, single-population dataset.** 768 women of Pima Indian heritage,
   collected decades ago. Results do not generalise to men, other populations,
   or modern clinical data.
3. **Noisy features.** Insulin is missing (as zero) for 48.7% of patients and
   SkinThickness for 29.6%. Median imputation is a simple fix, not a real
   measurement.
4. **Low recall.** Diabetic recall is 0.50–0.61, and only 0.44 for patients
   under 40. This model would miss many real cases if used for screening.
5. **Single test split.** The test set has only 154 patients (54 diabetic).
   A different split changes the numbers — see the cross-validation in
   Section 6.1, which is the more honest estimate.
6. **No calibration, no threshold tuning, no external test set.** The 0.5
   decision threshold was not tuned, and no separate hospital or population
   was used to check the model.
7. **Not a medical device.** This is a learning / portfolio notebook. It must
   not be used to diagnose diabetes or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 01-diabetes-risk-prediction-pima

# 2. Use the project Python environment (sklearn, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  diabetes-risk-prediction-pima.ipynb \
  --output diabetes-risk-prediction-pima.ipynb \
  --ExecutePreprocessor.timeout=300
```

The notebook reads `data/diabetes.csv` if present; if the file is missing it
downloads the data from
`https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv`
(the source notebook's own fallback URL). Running it regenerates all files
under `outputs/figures/` and `outputs/tables/`. Runtime is about 1 minute.

---

## 10. License / attribution

- **Source notebook** (oshiurrahman, Kaggle, published 2026-11-28):
  Apache License 2.0. Source: https://www.kaggle.com/code/oshiurrahman/242-16-037-20-a-cis313-assignment
- **Dataset:** Pima Indians Diabetes Database (public dataset, via the URL in
  Section 2).
- **This reproduction, EDA, validation and report:** new work for the
  GitHub 200-notebooks project, released under the same Apache 2.0 terms as
  the source. If you reuse this notebook, please credit the original Kaggle
  author (oshiurrahman) and link the source notebook above.
