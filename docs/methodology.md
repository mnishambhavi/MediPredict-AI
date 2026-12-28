# Methodology

## 1. Data

| | Diabetes | Heart disease |
|---|---|---|
| Source | [OpenML 37, version 1](https://www.openml.org/d/37) | [UCI 45, processed Cleveland file](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| File | `data/raw/diabetes_pima.arff` | `data/raw/heart_cleveland.csv` |
| Licence | Listed as "Public" on OpenML | CC BY 4.0 |
| Inputs | 8 numeric | 6 numeric, 7 categorical |

The diabetes file matches the MD5 checksum published by OpenML
(`3cbaa3e54586aa88cf6aacb4033e4470`).

## 2. Cleaning

- **Diabetes:** zeros in glucose, blood pressure, skin thickness, insulin and BMI
  are physically impossible and mean "not measured", so they become missing values.
  This affects 652 cells, 374 of them insulin. Zero pregnancies is valid and kept.
- **Heart disease:** `?` marks 6 missing values. The original 0-4 severity score
  becomes 0 (no disease) or 1 (any disease).
- Neither dataset contains duplicate rows.

## 3. Split and preprocessing

The data is split 80/20, stratified by outcome, with seed 42. Median imputation and
scaling (numeric) and most-common imputation and one-hot encoding (categorical) sit
inside a scikit-learn `Pipeline`. They are therefore fitted on training folds only,
and the app applies exactly the same steps.

## 4. Models and tuning

Logistic Regression, Decision Tree, Random Forest, Support Vector Machine and
K-Nearest Neighbors are each scored with default settings, then tuned with
`GridSearchCV`: 5-fold stratified cross-validation, scored by ROC-AUC, on training
data only. Grids are in `src/optimize_model.py`. SVM probabilities come from Platt
scaling.

## 5. Selection and threshold

The model with the highest mean cross-validated ROC-AUC is selected. The decision
threshold is the highest one that still reaches 80% recall on out-of-fold training
predictions.

## 6. Final evaluation

The test set is used only for the selected model, after every choice above is made.
A 1,000-sample bootstrap gives a 95% interval for the test ROC-AUC. Calibration is
checked on out-of-fold training predictions and with the Brier score.

## 7. Explaining a prediction

Each input in turn is replaced by its typical training value, and the change in the
estimate is shown. This works with any model but looks at one input at a time. It
does not capture interactions and does not show cause and effect.

## Reproducing the results

Run `python -m src.train_model` with the versions in `requirements.txt`.
