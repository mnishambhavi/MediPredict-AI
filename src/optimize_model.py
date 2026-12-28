"""Candidate algorithms and their hyperparameter grids."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, RANDOM_SEED, Disease
from src.data_preprocessing import build_preprocessor


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def candidates() -> dict:
    """name -> (estimator, grid). Grids are small on purpose: with a few hundred
    rows, a large search mostly fits noise."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_SEED),
            {"model__max_depth": [2, 3, 4, 5, 7],
             "model__min_samples_leaf": [5, 10, 20, 30]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
            {"model__max_depth": [4, 7, None],
             "model__min_samples_leaf": [2, 5, 10],
             "model__max_features": ["sqrt", 0.5]}),
        # An SVM has no native probabilities, so it is wrapped in Platt scaling.
        "Support Vector Machine": (
            CalibratedClassifierCV(SVC(random_state=RANDOM_SEED), ensemble=False, cv=3),
            {"model__estimator__C": [0.1, 1, 10],
             "model__estimator__kernel": ["linear", "rbf"],
             "model__estimator__gamma": ["scale", 0.01]}),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 11, 17, 25, 35],
             "model__weights": ["uniform", "distance"]}),
    }


def build_pipeline(disease: Disease, estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(disease)), ("model", estimator)])


def tune(pipeline: Pipeline, grid: dict, X_train, y_train, n_jobs: int) -> GridSearchCV:
    """Grid search using cross-validation inside the training data only."""
    search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv_splitter(), n_jobs=n_jobs)
    return search.fit(X_train, y_train)
