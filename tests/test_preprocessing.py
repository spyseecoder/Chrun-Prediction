"""Unit and integration tests for data cleaning, splitting, and preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_prediction.data.preprocessing import (
    clean_churn_dataset,
    fit_and_transform_splits,
    identify_feature_types,
    load_preprocessing_pipeline,
    load_raw_dataset,
    save_preprocessing_pipeline,
)
from churn_prediction.data.splitting import create_stratified_split
from churn_prediction.utils.config import load_project_config, resolve_project_path


@pytest.fixture
def project_cfg() -> dict:
    """Load project configuration."""
    return load_project_config()


@pytest.fixture
def sample_raw_df(project_cfg: dict) -> pd.DataFrame:
    """Create a small valid DataFrame matching the configured Telco schema."""
    cols = project_cfg["data"]["expected_columns"]
    rows = []
    for i in range(20):
        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": 1 if i % 5 == 0 else 0,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 0 if i == 0 else i * 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL" if i % 2 == 0 else "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if i % 4 != 0 else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 30.0 + i * 2.5,
                "TotalCharges": " " if i == 0 else str((i * 3) * (30.0 + i * 2.5)),
                "Churn": "Yes" if i % 4 == 1 else "No",
            }
        )
    return pd.DataFrame(rows)[cols]


def test_clean_dataset_handles_zero_tenure_total_charges(
    sample_raw_df: pd.DataFrame,
    project_cfg: dict,
) -> None:
    """Blank TotalCharges with tenure == 0 converts cleanly to 0.0 and separates ID/target."""
    cleaned = clean_churn_dataset(sample_raw_df, project_cfg["data"])
    assert len(cleaned.X) == len(sample_raw_df)
    assert "customerID" not in cleaned.X.columns
    assert "Churn" not in cleaned.X.columns
    assert cleaned.X.loc[0, "TotalCharges"] == 0.0
    assert pd.api.types.is_float_dtype(cleaned.X["TotalCharges"])
    assert cleaned.cleaning_report["zero_tenure_total_charges_filled"] == 1
    assert set(cleaned.y.unique()).issubset({0, 1})


def test_clean_dataset_rejects_blank_total_charges_with_nonzero_tenure(
    sample_raw_df: pd.DataFrame,
    project_cfg: dict,
) -> None:
    """Blank TotalCharges when tenure > 0 must raise an explicit validation error."""
    bad_df = sample_raw_df.copy()
    bad_df.loc[1, "TotalCharges"] = " "
    with pytest.raises(ValueError, match="tenure != 0"):
        clean_churn_dataset(bad_df, project_cfg["data"])


def test_clean_dataset_rejects_unexpected_target_value(
    sample_raw_df: pd.DataFrame,
    project_cfg: dict,
) -> None:
    """Unexpected target labels must fail explicitly."""
    bad_df = sample_raw_df.copy()
    bad_df.loc[2, "Churn"] = "Unknown"
    with pytest.raises(ValueError, match="Unexpected target values"):
        clean_churn_dataset(bad_df, project_cfg["data"])


def test_identify_feature_types_treats_senior_citizen_as_numerical(
    sample_raw_df: pd.DataFrame,
    project_cfg: dict,
) -> None:
    """Dynamic feature typing includes SeniorCitizen in numerical and excludes IDs."""
    cleaned = clean_churn_dataset(sample_raw_df, project_cfg["data"])
    groups = identify_feature_types(cleaned.X, excluded_columns=("customerID", "Churn"))
    assert set(groups.numerical) == {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    assert len(groups.numerical) + len(groups.categorical) == cleaned.X.shape[1]


def test_stratified_split_and_leakage_free_pipeline(
    sample_raw_df: pd.DataFrame,
    project_cfg: dict,
    tmp_path: Path,
) -> None:
    """Verify split disjointness, train-only fitting, unseen categories, and persistence."""
    cleaned = clean_churn_dataset(sample_raw_df, project_cfg["data"])
    split = create_stratified_split(
        X=cleaned.X,
        y=cleaned.y,
        ids=cleaned.ids,
        test_size=0.2,
        random_state=42,
        stratify=True,
    )

    assert len(split.X_train) == 16
    assert len(split.X_test) == 4
    assert set(split.train_ids).isdisjoint(set(split.test_ids))

    preprocessor, _, X_train_df, X_test_df = fit_and_transform_splits(
        split=split,
        preprocessing_cfg=project_cfg["preprocessing"],
        excluded_columns=("customerID", "Churn"),
    )

    # Confirm scaler statistics match X_train, not full X (leakage check)
    fitted_scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    tenure_idx = list(preprocessor.named_transformers_["num"].feature_names_in_).index("tenure")
    assert np.isclose(fitted_scaler.mean_[tenure_idx], split.X_train["tenure"].mean())

    # Confirm unseen category + unexpected missing value transform cleanly
    unseen_row = split.X_test.iloc[[0]].copy()
    unseen_row["Contract"] = "Five year"
    unseen_row["MonthlyCharges"] = np.nan
    transformed_unseen = preprocessor.transform(unseen_row)
    assert np.isfinite(transformed_unseen).all()
    assert transformed_unseen.shape[1] == X_train_df.shape[1] == X_test_df.shape[1]

    # Confirm save & reload fidelity
    saved_path = save_preprocessing_pipeline(preprocessor, tmp_path / "pipeline.joblib")
    reloaded = load_preprocessing_pipeline(saved_path)
    np.testing.assert_allclose(reloaded.transform(split.X_test), X_test_df.to_numpy())


def test_raw_dataset_preprocessing_integration(project_cfg: dict) -> None:
    """Validate cleaning and splitting behavior against the actual raw CSV read-only."""
    raw_path = (
        resolve_project_path(project_cfg["paths"]["data_raw"])
        / project_cfg["data"]["raw_filename"]
    )
    raw_df = load_raw_dataset(raw_path)
    cleaned = clean_churn_dataset(raw_df, project_cfg["data"])
    assert cleaned.X.shape == (7043, 19)
    assert cleaned.cleaning_report["zero_tenure_total_charges_filled"] == 11
    assert cleaned.X.isna().sum().sum() == 0
