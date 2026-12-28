# Result analysis

Figures come from `results/`, produced with seed 42 and scikit-learn 1.9.1.

## Cross-validated comparison (training data, tuned models)

| Model | Diabetes ROC-AUC | Heart disease ROC-AUC |
|---|---|---|
| Logistic Regression | 0.844 | **0.911** |
| Support Vector Machine | **0.846** | 0.905 |
| Random Forest | 0.841 | 0.900 |
| K-Nearest Neighbors | 0.833 | 0.892 |
| Decision Tree | 0.791 | 0.855 |

The top models are nearly tied. For diabetes, SVM leads Logistic Regression by only
0.002, far less than the variation between folds (0.011 to 0.018), so it should not
be read as a clearly better algorithm. The single decision tree is the weakest on
both tasks.

## Held-out test results (selected model, chosen threshold)

| Metric | Diabetes (SVM) | Heart disease (Logistic Regression) |
|---|---|---|
| Test records | 154 | 61 |
| Threshold | 0.261 | 0.467 |
| Accuracy | 0.708 | 0.885 |
| Precision | 0.557 | 0.839 |
| Recall | 0.815 | 0.929 |
| F1-score | 0.662 | 0.881 |
| ROC-AUC (95% interval) | 0.805 (0.732-0.868) | 0.961 (0.902-0.999) |
| Brier score | 0.176 | 0.087 |

## What this means

**The threshold matters for diabetes.** At the usual 0.5 cutoff the model finds only
50% of diabetic cases. At 0.261 it finds 81.5%, with the same accuracy (0.708).
The cost is lower precision: 35 people without diabetes are flagged, and 10 of the
54 with it are still missed.

**The heart disease score is probably optimistic.** Its test ROC-AUC (0.961) is above
the cross-validated 0.911. With only 61 test records, a favourable split is a likely
reason, and 0.911 is the safer figure to quote.

## Limitations

- Both datasets are small, decades old and from narrow populations.
- The diabetes data covers only women of Pima Indian heritage aged 21 or older.
- The heart data covers patients already referred for angiography, so disease is far
  more common than in the general public.
- About half the insulin values are imputed.
- Results come from one train/test split, with no external validation.
- Nothing here establishes clinical validity.
