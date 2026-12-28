"""Data, model and evaluation tests (PRD TC-04 to TC-06, TC-08)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import predict as predict_module
from src.config import DISEASES, RESULTS_DIR, TARGET
from src.data_preprocessing import load_clean, load_raw, split
from src.evaluate_model import choose_threshold, compute_metrics
from src.predict import ModelUnavailableError, explain, load_model, predict, validate

ALL = pytest.mark.parametrize("disease", DISEASES.values(), ids=DISEASES.keys())


def defaults(disease) -> dict:
    return {f.name: f.default for f in disease.features}


@ALL
def test_clean_data(disease):
    raw, clean = load_raw(disease), load_clean(disease)
    assert len(clean) == {"diabetes": 768, "heart": 303}[disease.key]
    assert set(clean[TARGET]) == {0, 1}
    for f in disease.features:
        values = clean[f.name].dropna()
        if f.categorical:
            assert set(values) <= set(f.options)
        else:
            assert values.between(f.min, f.max).all()
        if f.zero_is_missing:
            assert (values != 0).all()
    if disease.key == "diabetes":  # zero pregnancies is a real value
        assert (clean["pregnancies"] == 0).sum() == (raw["pregnancies"] == 0).sum() > 0


@ALL
def test_split_is_disjoint_and_stratified(disease):
    X_train, X_test, y_train, y_test = split(load_clean(disease), disease)
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


@ALL
def test_saved_model_loads_and_matches_reported_metrics(disease):
    """TC-04 and TC-05: the saved pipeline reproduces the saved results."""
    artifact = load_model(disease)
    summary = json.loads((RESULTS_DIR / f"{disease.key}_metrics.json").read_text("utf-8"))
    _, X_test, _, y_test = split(load_clean(disease), disease)
    proba = artifact["pipeline"].predict_proba(X_test)[:, 1]
    assert compute_metrics(y_test, proba, artifact["threshold"]) == pytest.approx(
        summary["test_metrics"])


@ALL
def test_preprocessing_was_fitted_on_training_data_only(disease):
    X_train, *_ = split(load_clean(disease), disease)
    imputer = load_model(disease)["pipeline"]["preprocess"].named_transformers_["num"]["impute"]
    assert imputer.statistics_ == pytest.approx(X_train[disease.numeric].median().to_numpy())


@ALL
def test_comparison_covers_all_algorithms(disease):
    """TC-06"""
    table = pd.read_csv(RESULTS_DIR / f"{disease.key}_model_comparison.csv")
    assert table["model"].nunique() == 5
    assert set(table["stage"]) == {"baseline", "tuned"}


@ALL
def test_predict_and_explain(disease):
    artifact, values = load_model(disease), defaults(disease)
    result = predict(values, disease, artifact)
    assert 0 <= result["probability"] <= 1
    assert result["positive"] == (result["probability"] >= result["threshold"])
    effects = explain(values, disease, artifact)
    assert len(effects) == len(disease.features)
    assert np.isfinite(effects["effect"]).all()


@ALL
def test_optional_fields_may_be_blank(disease):
    values = defaults(disease) | {f.name: None for f in disease.features if f.optional}
    assert validate(values, disease) == []
    assert 0 <= predict(values, disease, load_model(disease))["probability"] <= 1


@ALL
@pytest.mark.parametrize("bad", [None, "", "abc", math.nan, math.inf, -5, 99999])
def test_invalid_values_are_rejected(disease, bad):
    values = defaults(disease) | {"age": bad}
    errors = validate(values, disease)
    assert len(errors) == 1 and "Age" in errors[0]
    with pytest.raises(ValueError):
        predict(values, disease, {})


def test_unknown_category_is_rejected():
    heart = DISEASES["heart"]
    assert validate(defaults(heart) | {"thal": 4}, heart)


def test_higher_glucose_raises_diabetes_estimate():
    diabetes = DISEASES["diabetes"]
    artifact, values = load_model(diabetes), defaults(diabetes)
    low = predict(values | {"glucose": 85}, diabetes, artifact)["probability"]
    high = predict(values | {"glucose": 185}, diabetes, artifact)["probability"]
    assert high > low


def test_threshold_is_highest_meeting_recall():
    y = np.array([0, 0, 1, 0, 1, 1, 1, 1])
    p = np.array([.1, .2, .3, .4, .5, .6, .7, .8])
    assert choose_threshold(y, p, 0.8) == 0.5


@ALL
def test_missing_or_corrupt_model_gives_clear_error(disease, tmp_path, monkeypatch):
    """TC-08"""
    monkeypatch.setattr(predict_module, "MODELS_DIR", tmp_path)
    with pytest.raises(ModelUnavailableError, match="python -m src.train_model"):
        load_model(disease)
    (tmp_path / f"{disease.key}_model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelUnavailableError, match="could not be read"):
        load_model(disease)
