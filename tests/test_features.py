"""Tests for the preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

import features


@pytest.fixture
def sample_df():
    # tiny hand-made frame covering every column type
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4"],
            "tenure": [5, 40, 12, 60],
            "monthly_charges": [80.0, 45.5, 100.0, 30.0],
            "total_charges": [400.0, 1820.0, 1200.0, 1800.0],
            "contract_type": ["Month-to-month", "Two year", "One year", "Month-to-month"],
            "internet_service": ["Fiber optic", "DSL", "Fiber optic", "No internet"],
            "payment_method": [
                "Electronic check",
                "Credit card",
                "Bank transfer",
                "Mailed check",
            ],
            "senior_citizen": [0, 1, 0, 0],
            "partner": [1, 0, 1, 1],
            "dependents": [0, 0, 1, 0],
            "support_calls": [3, 0, 1, 2],
            "churn": [1, 0, 1, 0],
        }
    )


def test_split_features_target(sample_df):
    X, y = features.split_features_target(sample_df)
    assert "churn" not in X.columns
    assert "customer_id" not in X.columns
    assert list(y) == [1, 0, 1, 0]


def test_preprocessor_no_nans(sample_df):
    X, _ = features.split_features_target(sample_df)
    pre = features.build_preprocessor()
    Xt = pre.fit_transform(X)
    assert not np.isnan(Xt).any()


def test_preprocessor_output_width(sample_df):
    # 4 numeric + one-hot(contract 3 + internet 3 + payment 4) + 3 binary
    X, _ = features.split_features_target(sample_df)
    pre = features.build_preprocessor()
    Xt = pre.fit_transform(X)
    assert Xt.shape[1] == 4 + 10 + 3


def test_full_pipeline_predicts(sample_df):
    from sklearn.linear_model import LogisticRegression

    X, y = features.split_features_target(sample_df)
    pipe = features.full_pipeline(LogisticRegression())
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert set(preds) <= {0, 1}
    assert len(preds) == len(y)


def test_split_missing_target_raises_clear_error(sample_df):
    # a frame without the churn column used to die with a bare KeyError
    df = sample_df.drop(columns=["churn"])
    with pytest.raises(ValueError, match="missing required columns"):
        features.split_features_target(df)


def test_split_missing_feature_column_raises_clear_error(sample_df):
    # a frame missing a feature column used to pass the check and die
    # later inside the ColumnTransformer with sklearn's wording
    df = sample_df.drop(columns=["tenure"])
    with pytest.raises(ValueError, match="missing required columns") as excinfo:
        features.split_features_target(df)
    assert "tenure" in str(excinfo.value)


def test_split_nan_numeric_raises_clear_error(sample_df):
    # a blank tenure cell used to sail through and surface as sklearn's
    # generic "Input X contains NaN" at fit time, with no column named
    df = sample_df.copy()
    df.loc[0, "tenure"] = np.nan
    with pytest.raises(ValueError, match="tenure"):
        features.split_features_target(df)


def test_split_blank_numeric_string_raises_clear_error(sample_df):
    # the classic Telco quirk: total_charges blank (" ") for new
    # customers used to die inside the scaler with "could not convert
    # string to float"
    df = sample_df.copy()
    df["total_charges"] = [" ", 1820.0, 1200.0, 1800.0]
    with pytest.raises(ValueError, match="total_charges"):
        features.split_features_target(df)


def test_split_binary_out_of_range_raises_clear_error(sample_df):
    # senior_citizen=2 used to pass through as a double-weight "senior"
    # value and train silently -- no error anywhere
    df = sample_df.copy()
    df.loc[1, "senior_citizen"] = 2
    with pytest.raises(ValueError, match="senior_citizen"):
        features.split_features_target(df)


def test_split_bad_target_raises_clear_error(sample_df):
    # churn=2 used to be accepted here and die later in f1_score with
    # "Target is multiclass but average='binary'"
    df = sample_df.copy()
    df.loc[2, "churn"] = 2
    with pytest.raises(ValueError, match="churn"):
        features.split_features_target(df)


def test_feature_names_match_width(sample_df):
    X, _ = features.split_features_target(sample_df)
    pre = features.build_preprocessor()
    Xt = pre.fit_transform(X)
    assert len(features.feature_names(pre)) == Xt.shape[1]


def test_split_negative_numeric_raises_clear_error(sample_df):
    # tenure=-5 (or negative charges/support calls) used to train
    # silently on impossible values, though prediction rejects them
    for col in features.NUMERIC:
        df = sample_df.copy()
        df.loc[0, col] = -1
        with pytest.raises(ValueError, match=col):
            features.split_features_target(df)
    # zero is legitimate: a brand-new customer has tenure/total 0
    df = sample_df.copy()
    df.loc[0, ["tenure", "total_charges"]] = 0
    features.split_features_target(df)


def test_split_blank_categorical_raises_clear_error(sample_df):
    # a blank categorical cell used to be learned by the one-hot
    # encoder as its own category ("missing contract type" as a
    # signal) instead of failing like other bad values
    for col in features.CATEGORICAL:
        for bad in (np.nan, "", "  "):
            df = sample_df.copy()
            df.loc[0, col] = bad
            with pytest.raises(ValueError, match=col):
                features.split_features_target(df)
