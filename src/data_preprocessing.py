"""Load, clean and split the raw datasets, and build the preprocessing steps."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (DISEASES, PROCESSED_DIR, RANDOM_SEED, RAW_DIR, TARGET,
                        TEST_SIZE, Disease)


def load_raw(disease: Disease) -> pd.DataFrame:
    """Read the raw file with friendly column names and a 0/1 target."""
    path = RAW_DIR / disease.raw_file
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See README.md for download steps.")

    columns = disease.feature_names + [TARGET]
    if path.suffix == ".arff":
        lines = path.read_text(encoding="utf-8").splitlines()
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
        rows = [line.split(",") for line in lines[start + 1:]
                if line.strip() and not line.startswith("%")]
        df = pd.DataFrame(rows, columns=columns)
        df[TARGET] = (df[TARGET].str.strip() == "tested_positive").astype(int)
        return df.astype({name: float for name in disease.feature_names})

    df = pd.read_csv(path, header=None, names=columns, na_values="?")
    # The raw target grades severity 0-4; the standard binary task is 0 vs 1-4.
    df[TARGET] = (df[TARGET] > 0).astype(int)
    return df.astype({name: float for name in disease.feature_names})


def mark_missing(df: pd.DataFrame, disease: Disease) -> pd.DataFrame:
    """Turn impossible zeros (e.g. blood pressure of 0) into missing values.

    Only features flagged in the config are touched: 0 pregnancies is valid.
    """
    df = df.copy()
    for feature in disease.features:
        if feature.zero_is_missing:
            df[feature.name] = df[feature.name].replace(0, np.nan)
    return df


def load_clean(disease: Disease) -> pd.DataFrame:
    return mark_missing(load_raw(disease), disease).drop_duplicates().reset_index(drop=True)


def split(df: pd.DataFrame, disease: Disease):
    """Stratified, seeded split. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[disease.feature_names], df[TARGET], test_size=TEST_SIZE,
        stratify=df[TARGET], random_state=RANDOM_SEED)


def build_preprocessor(disease: Disease) -> ColumnTransformer:
    """Imputation, scaling and encoding. Always fitted inside a model Pipeline,
    so statistics come from training folds only (no leakage)."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore",
                                                     sparse_output=False))])
    steps = [("num", numeric, disease.numeric)]
    if disease.categorical:
        steps.append(("cat", categorical, disease.categorical))
    return ColumnTransformer(steps)


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for d in DISEASES.values():
        clean = load_clean(d)
        clean.to_csv(PROCESSED_DIR / f"{d.key}_clean.csv", index=False)
        print(f"{d.name}: {len(clean)} rows, {clean[TARGET].mean():.1%} positive, "
              f"{int(clean.isna().sum().sum())} missing values")
        print(clean.isna().sum()[lambda s: s > 0].to_string())
        out = [(f.name, clean[f.name].min(), clean[f.name].max()) for f in d.features
               if not f.categorical and (clean[f.name].min() < f.min or clean[f.name].max() > f.max)]
        print("Outside configured form range:", out or "none")
