"""Train, compare, tune and save models.

    python -m src.train_model                      # every disease
    python -m src.train_model --disease diabetes   # just one
"""
import argparse
import json
import os
import time

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from sklearn.model_selection import cross_val_predict, cross_validate

from src.config import (DISEASES, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED,
                        RESULTS_DIR, TARGET_RECALL, Disease)
from src.data_preprocessing import load_clean, split
from src.evaluate_model import (bootstrap_auc_interval, build_report, choose_threshold,
                                compute_metrics, save_confusion_matrix)
from src.optimize_model import build_pipeline, candidates, cv_splitter, tune

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def cv_scores(pipeline, X, y, n_jobs: int) -> dict:
    scores = cross_validate(pipeline, X, y, cv=cv_splitter(), scoring=SCORING, n_jobs=n_jobs)
    result = {name: float(scores[f"test_{name}"].mean()) for name in SCORING}
    result["roc_auc_std"] = float(scores["test_roc_auc"].std())
    return result


def curve_points(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y]}


def train(disease: Disease, n_jobs: int) -> dict:
    started = time.time()
    for folder in (MODELS_DIR, RESULTS_DIR, PROCESSED_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    df = load_clean(disease)
    df.to_csv(PROCESSED_DIR / f"{disease.key}_clean.csv", index=False)
    X_train, X_test, y_train, y_test = split(df, disease)

    comparison, tuned = [], {}
    for name, (estimator, grid) in candidates().items():
        baseline = build_pipeline(disease, estimator)
        comparison.append({"model": name, "stage": "baseline",
                           **cv_scores(baseline, X_train, y_train, n_jobs)})
        search = tune(baseline, grid, X_train, y_train, n_jobs)
        tuned[name] = search
        comparison.append({"model": name, "stage": "tuned",
                           **cv_scores(clone(search.best_estimator_), X_train, y_train, n_jobs)})
        print(f"[{disease.key}] {name}: tuned CV ROC-AUC {comparison[-1]['roc_auc']:.3f}",
              flush=True)

    # Selection and threshold use training data only. The test set is scored
    # once, for the selected model.
    best_row = max((r for r in comparison if r["stage"] == "tuned"), key=lambda r: r["roc_auc"])
    best_name = best_row["model"]
    pipeline = tuned[best_name].best_estimator_
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv_splitter(),
                            method="predict_proba", n_jobs=n_jobs)[:, 1]
    threshold = choose_threshold(y_train, oof)

    proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    observed, predicted = calibration_curve(y_train, oof, n_bins=8, strategy="quantile")
    # Typical values used as the comparison point for prediction explanations.
    reference = {f.name: float(X_train[f.name].mode().iloc[0] if f.categorical
                               else X_train[f.name].median()) for f in disease.features}

    summary = {
        "disease": disease.key,
        "best_model": best_name,
        "best_params": {k.replace("model__", "").replace("estimator__", ""): v
                        for k, v in tuned[best_name].best_params_.items()},
        "threshold": threshold,
        "target_recall": TARGET_RECALL,
        "seed": RANDOM_SEED,
        "sklearn_version": sklearn.__version__,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "comparison": comparison,
        "oof_metrics": compute_metrics(y_train, oof, threshold),
        "test_metrics": compute_metrics(y_test, proba, threshold),
        "test_metrics_default_threshold": compute_metrics(y_test, proba, 0.5),
        "test_auc_interval": bootstrap_auc_interval(y_test, proba),
        "confusion_matrix": save_confusion_matrix(y_test, proba, threshold, disease),
        "roc_curve": curve_points(fpr, tpr),
        "calibration_curve": curve_points(predicted, observed),
    }

    joblib.dump({"pipeline": pipeline, "threshold": threshold, "reference": reference,
                 "features": disease.feature_names, "model_name": best_name,
                 "sklearn_version": sklearn.__version__},
                MODELS_DIR / f"{disease.key}_model.joblib")
    (RESULTS_DIR / f"{disease.key}_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).round(4).to_csv(
        RESULTS_DIR / f"{disease.key}_model_comparison.csv", index=False)
    report = build_report(disease, summary)
    (RESULTS_DIR / f"{disease.key}_performance_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"[{disease.key}] finished in {time.time() - started:.0f}s")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disease", choices=list(DISEASES), help="default: all")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="parallel workers (default: half the CPU cores)")
    args = parser.parse_args()
    for key in [args.disease] if args.disease else DISEASES:
        train(DISEASES[key], args.jobs)
