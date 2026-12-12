"""Preprocessing for the churn dataset.

Everything goes through a sklearn ColumnTransformer so the same
transformations apply at train time and at prediction time (the API
reuses this). Numeric columns get standardized, categoricals get
one-hot encoded, target column is split off, and the split is
stratified so train/test keep the same churn rate.

No leakage: the split happens on raw features, the transformer is
fit on train only.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "churn"
ID_COL = "customer_id"

NUMERIC = ["tenure", "monthly_charges", "total_charges", "support_calls"]
CATEGORICAL = ["contract_type", "internet_service", "payment_method"]
BINARY = ["senior_citizen", "partner", "dependents"]  # already 0/1, pass through


def load(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def split_features_target(df: pd.DataFrame):
    # Fail with a readable message instead of a bare KeyError when a
    # column is missing (e.g. a hand-edited CSV that dropped churn).
    # Every feature column is checked too: a CSV missing one used to
    # sail through here and die later inside the ColumnTransformer.
    required = [TARGET, ID_COL] + NUMERIC + CATEGORICAL + BINARY
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    # Presence isn't enough: bad values used to sail through and either
    # die obscurely downstream (sklearn's generic "Input X contains
    # NaN", the scaler's "could not convert string to float") or train
    # silently wrong (senior_citizen=2 as a double-weight senior).
    # Name the offending columns here instead.
    bad_numeric = []
    negative = []
    for c in NUMERIC:
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.isna().any() or coerced.isin([float("inf"), float("-inf")]).any():
            bad_numeric.append(c)
        elif (coerced < 0).any():
            # tenure/charges/support calls can't be negative; prediction
            # already rejects these, training shouldn't learn from them
            negative.append(c)
    if bad_numeric:
        raise ValueError(
            f"non-numeric or missing values in columns: {bad_numeric}"
        )
    if negative:
        raise ValueError(f"negative values in columns: {negative}")
    bad_binary = {}
    for c in BINARY + [TARGET]:
        coerced = pd.to_numeric(df[c], errors="coerce")
        offenders = sorted({v for v in coerced if v not in (0, 1)})
        if offenders or coerced.isna().any():
            bad_binary[c] = offenders
    if bad_binary:
        raise ValueError(f"values outside 0/1 in columns: {bad_binary}")
    # categoricals were never checked: a blank cell (NaN from the CSV,
    # or an empty/whitespace string) was learned by the one-hot
    # encoder as its own category, so "missing contract type" trained
    # as a real signal instead of failing here like every other
    # bad value
    bad_categorical = [
        c
        for c in CATEGORICAL
        if df[c].isna().any()
        or df[c].map(lambda v: isinstance(v, str) and not v.strip()).any()
    ]
    if bad_categorical:
        raise ValueError(
            f"missing or blank values in columns: {bad_categorical}"
        )
    X = df.drop(columns=[TARGET, ID_COL])
    y = df[TARGET]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("bin", "passthrough", BINARY),
        ]
    )


def train_test(csv_path: str, test_size: float = 0.2, seed: int = 42):
    """Load, split (stratified), and fit the preprocessor on train only."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_raw(
        csv_path, test_size=test_size, seed=seed
    )
    pre = build_preprocessor()
    X_train_t = pre.fit_transform(X_train_raw)
    X_test_t = pre.transform(X_test_raw)
    return pre, X_train_t, X_test_t, y_train, y_test


def train_test_split_raw(csv_path: str, test_size: float = 0.2, seed: int = 42):
    """Stratified split on the RAW features (pre-transform).

    evaluate.py needs the raw test features so it can run them through
    the saved preprocessor itself.
    """
    df = load(csv_path)
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def feature_names(pre: ColumnTransformer) -> list:
    """Names of the transformed features (for inspection / debugging)."""
    num = NUMERIC
    cat = list(pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
    return num + cat + BINARY


def full_pipeline(model) -> Pipeline:
    """Preprocessing + model in one pipeline (handy for the API)."""
    return Pipeline([("pre", build_preprocessor()), ("model", model)])
