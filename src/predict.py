"""Validate inputs, load saved models, predict and explain."""
import math

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, Disease


class ModelUnavailableError(RuntimeError):
    """The saved model is missing or unusable. The message says how to fix it."""


def load_model(disease: Disease) -> dict:
    path = MODELS_DIR / f"{disease.key}_model.joblib"
    fix = f"Run this in the project folder: python -m src.train_model --disease {disease.key}"
    if not path.exists():
        raise ModelUnavailableError(f"No trained {disease.name.lower()} model was found. {fix}")
    try:
        artifact = joblib.load(path)
        features = artifact["features"]
    except Exception as error:
        raise ModelUnavailableError(
            f"The {disease.name.lower()} model file could not be read. {fix}") from error
    if features != disease.feature_names:
        raise ModelUnavailableError(
            f"The {disease.name.lower()} model does not match the current input fields. {fix}")
    return artifact


def validate(values: dict, disease: Disease) -> list[str]:
    """Return readable problems; an empty list means the input is valid."""
    errors = []
    for f in disease.features:
        value = values.get(f.name)
        if value is None or value == "":
            if not f.optional:
                errors.append(f"{f.label} is required.")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{f.label} must be a number.")
            continue
        if not math.isfinite(number):
            errors.append(f"{f.label} must be a number.")
        elif f.categorical:
            if number not in f.options:
                errors.append(f"{f.label} has an unknown option.")
        elif not f.min <= number <= f.max:
            unit = f" {f.unit}" if f.unit else ""
            errors.append(f"{f.label} must be between {f.min:g} and {f.max:g}{unit}.")
    return errors


def to_frame(values: dict, disease: Disease) -> pd.DataFrame:
    row = {name: np.nan if values.get(name) in (None, "") else float(values[name])
           for name in disease.feature_names}
    return pd.DataFrame([row], columns=disease.feature_names)


def predict(values: dict, disease: Disease, artifact: dict) -> dict:
    errors = validate(values, disease)
    if errors:
        raise ValueError(" ".join(errors))
    probability = float(artifact["pipeline"].predict_proba(to_frame(values, disease))[0, 1])
    return {"probability": probability, "threshold": artifact["threshold"],
            "positive": probability >= artifact["threshold"]}


def explain(values: dict, disease: Disease, artifact: dict) -> pd.DataFrame:
    """How much each input moves the estimate compared with a typical value.

    Each feature in turn is replaced by its training median (or most common
    option) and the change in probability is recorded. This works for any model,
    but it is one-at-a-time: it does not capture interactions or show causes.
    """
    row = to_frame(values, disease)
    names = [n for n in disease.feature_names if not pd.isna(row.at[0, n])]
    variants = pd.concat([row] * (len(names) + 1), ignore_index=True)
    for i, name in enumerate(names, start=1):
        variants.loc[i, name] = artifact["reference"][name]
    proba = artifact["pipeline"].predict_proba(variants)[:, 1]
    result = pd.DataFrame({
        "feature": [disease.feature(n).label for n in names],
        "effect": proba[0] - proba[1:],
    })
    order = result["effect"].abs().sort_values(ascending=False).index
    return result.loc[order].reset_index(drop=True)
