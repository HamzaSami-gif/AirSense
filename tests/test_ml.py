import pytest
import pandas as pd
import numpy as np
import joblib
from deepchecks.tabular import Dataset
from deepchecks.tabular.checks import (
    FeatureLabelCorrelation,
    FeatureFeatureCorrelation,
    ClassImbalance,
    TrainTestLabelDrift,
    TrainTestFeatureDrift,
)
from sklearn.model_selection import train_test_split

# ── Load data ────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def data():
    uci = pd.read_csv("data/processed/uci_clean.csv")
    uci = uci.replace(-200, np.nan)
    uci["AQI_Category"] = pd.cut(
        uci["CO(GT)"],
        bins=[-np.inf, 1, 2, 4, 6, np.inf],
        labels=["Good", "Fair", "Moderate", "Poor", "VeryPoor"]
    )
    uci = uci.dropna(subset=["AQI_Category"])
    num_cols = uci.select_dtypes(include=np.number).columns.tolist()
    uci[num_cols] = uci[num_cols].fillna(uci[num_cols].median())
    return uci

@pytest.fixture(scope="module")
def train_test(data):
    num_cols = data.select_dtypes(include=np.number).columns.tolist()
    X = data[num_cols]
    y = data["AQI_Category"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    train_df = X_train.copy()
    train_df["AQI_Category"] = y_train.values
    test_df = X_test.copy()
    test_df["AQI_Category"] = y_test.values
    return train_df, test_df

# ── Test 1: Data Integrity ────────────────────────────────────────
def test_no_nulls_in_processed_data(data):
    num_cols = data.select_dtypes(include=np.number).columns.tolist()
    null_counts = data[num_cols].isnull().sum()
    assert null_counts.sum() == 0, f"Found nulls: {null_counts[null_counts > 0]}"

def test_dataset_not_empty(data):
    assert len(data) > 100, "Dataset is too small"

def test_required_columns_exist(data):
    required = ["CO(GT)", "T", "RH", "AH", "AQI_Category"]
    for col in required:
        assert col in data.columns, f"Missing column: {col}"

# ── Test 2: Feature-Label Correlation ────────────────────────────
def test_feature_label_correlation(train_test):
    train_df, _ = train_test
    num_cols = train_df.select_dtypes(include=np.number).columns.tolist()
    ds = Dataset(train_df, label="AQI_Category", cat_features=[])
    check = FeatureLabelCorrelation().add_condition_feature_pps_less_than(0.9)
    result = check.run(ds)
    assert result.passed_conditions(), "Feature-label correlation too high"

# ── Test 3: Class Imbalance ───────────────────────────────────────
def test_class_imbalance(train_test):
    train_df, _ = train_test
    ds = Dataset(train_df, label="AQI_Category", cat_features=[])
    check = ClassImbalance().add_condition_class_imbalance_ratio_less_than(0.9)
    result = check.run(ds)
    assert result.passed_conditions(), "Severe class imbalance detected"

# ── Test 4: Train-Test Drift ──────────────────────────────────────
def test_train_test_label_drift(train_test):
    train_df, test_df = train_test
    train_ds = Dataset(train_df, label="AQI_Category", cat_features=[])
    test_ds  = Dataset(test_df,  label="AQI_Category", cat_features=[])
    check = TrainTestLabelDrift()
    result = check.run(train_ds, test_ds)
    assert result is not None, "Label drift check failed to run"

def test_train_test_feature_drift(train_test):
    train_df, test_df = train_test
    train_ds = Dataset(train_df, label="AQI_Category", cat_features=[])
    test_ds  = Dataset(test_df,  label="AQI_Category", cat_features=[])
    check = TrainTestFeatureDrift().add_condition_drift_score_less_than(0.2)
    result = check.run(train_ds, test_ds)
    assert result.passed_conditions(), "Feature drift detected between train and test"

# ── Test 5: Model Performance ─────────────────────────────────────
def test_model_performance():
    clf = joblib.load("models/saved/classifier.joblib")
    scaler = joblib.load("models/saved/scaler.joblib")
    uci = pd.read_csv("data/processed/uci_clean.csv")
    uci = uci.replace(-200, np.nan)
    uci["AQI_Category"] = pd.cut(
        uci["CO(GT)"],
        bins=[-np.inf, 1, 2, 4, 6, np.inf],
        labels=["Good", "Fair", "Moderate", "Poor", "VeryPoor"]
    )
    uci = uci.dropna(subset=["AQI_Category"])
    num_cols = uci.select_dtypes(include=np.number).columns.tolist()
    uci[num_cols] = uci[num_cols].fillna(uci[num_cols].median())
    X = uci[num_cols]
    y = uci["AQI_Category"].astype(str)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_test_scaled = scaler.transform(X_test)
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, clf.predict(X_test_scaled))
    assert acc >= 0.80, f"Model accuracy too low: {acc:.4f} — minimum is 0.80"