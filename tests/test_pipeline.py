"""Tests for the irrigation prediction pipeline. Run with: pytest"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    return main.load_data()


@pytest.fixture(scope="module")
def trained(dataset):
    return main.train(dataset)


def test_dependencies_import():
    import joblib  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import openpyxl  # noqa: F401
    import pandas  # noqa: F401
    import sklearn  # noqa: F401


def test_load_data_has_expected_columns(dataset):
    assert list(dataset.columns) == [
        "CropType",
        "CropDays",
        "Soil Moisture",
        "Soil Temperature",
        "Temperature",
        "Humidity",
        "Irrigation(Y/N)",
    ]


def test_load_data_drops_unnamed_and_nulls(dataset):
    assert not any(col.startswith("Unnamed") for col in dataset.columns)
    assert not dataset[main.FEATURES + [main.TARGET]].isna().any().any()


def test_target_is_binary(dataset):
    assert set(dataset[main.TARGET].unique()) <= {0, 1}


def test_train_returns_fitted_components(trained):
    model, scaler, X_test_scaled, y_test = trained
    assert X_test_scaled.shape[1] == len(main.FEATURES)
    assert len(X_test_scaled) == len(y_test)
    assert hasattr(model, "coef_")
    assert hasattr(scaler, "mean_")


def test_model_beats_majority_baseline(trained):
    model, _, X_test_scaled, y_test = trained
    accuracy = (model.predict(X_test_scaled) == y_test.values).mean()
    majority = max(y_test.mean(), 1 - y_test.mean())
    assert accuracy >= majority


def test_predict_one_returns_valid_probabilities(trained):
    model, scaler, _, _ = trained
    label, proba = main.predict_one(model, scaler, [120, 24, 33, 45])
    assert label in (0, 1)
    assert proba.shape == (2,)
    assert np.isclose(proba.sum(), 1.0)


def test_save_artifacts_writes_files(trained, tmp_path):
    model, scaler, _, _ = trained
    main.save_artifacts(model, scaler, model_dir=tmp_path)
    assert (tmp_path / "irrigation_model.pkl").exists()
    assert (tmp_path / "scaler.pkl").exists()
