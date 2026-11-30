"""Reusable, leakage-safe data cleaning and preprocessing pipeline utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.data.splitting import SplitResult, create_stratified_split
from churn_prediction.utils.config import load_project_config, resolve_project_path


@dataclass(frozen=True)
class CleanedDataset:
    """Container for cleaned predictors, validated binary target, and retained IDs."""

    X: pd.DataFrame
    y: pd.Series
    ids: pd.Series
    cleaning_report: dict[str, Any]


@dataclass(frozen=True)
class FeatureGroups:
    """Dynamically detected numerical and categorical feature lists."""

    numerical: list[str]
    categorical: list[str]


def load_raw_dataset(raw_path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset without modifying the source file."""
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {raw_path}")
    return pd.read_csv(raw_path)


def validate_schema(df: pd.DataFrame, expected_columns: list[str]) -> None:
    """Validate that dataset columns match the externally configured schema."""
    actual_set = set(df.columns)
    expected_set = set(expected_columns)
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)

    if missing or unexpected:
        raise ValueError(
            f"Schema validation failed. Missing columns: {missing}; "
            f"Unexpected columns: {unexpected}"
        )


def _convert_numeric_string_column(
    series: pd.Series,
    col_name: str,
) -> tuple[pd.Series, int]:
    """Convert a string-encoded numeric column to float64 after blank normalization."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float), int(series.isna().sum())

    stripped = series.astype("string").str.strip()
    blank_mask = stripped.isna() | (stripped == "")
    converted = pd.to_numeric(stripped.where(~blank_mask, np.nan), errors="raise")
    return converted.astype(float), int(blank_mask.sum())


def clean_churn_dataset(df: pd.DataFrame, data_cfg: dict[str, Any]) -> CleanedDataset:
    """Clean raw Telco churn data and separate predictors, target, and identifiers.

    Cleaning steps:
    1. Validate columns against external schema configuration.
    2. Convert numeric-string columns (e.g., TotalCharges) to float64.
    3. Verify that missing values in the zero-tenure fill column occur strictly
       when tenure == 0 before replacing those values with 0.0.
    4. Validate target values against target_mapping and encode to 0/1.
    5. Exclude customerID from predictors while preserving it separately.
    """
    working = df.copy()
    validate_schema(working, data_cfg["expected_columns"])

    id_col = data_cfg["id_column"]
    target_col = data_cfg["target_column"]
    target_mapping: dict[str, int] = data_cfg["target_mapping"]
    tenure_col = data_cfg["tenure_column"]
    fill_col = data_cfg["zero_tenure_fill_column"]

    blank_counts: dict[str, int] = {}
    for col in data_cfg.get("numeric_string_columns", []):
        converted, blank_count = _convert_numeric_string_column(working[col], col)
        working[col] = converted
        blank_counts[col] = blank_count

    missing_fill_mask = working[fill_col].isna()
    zero_tenure_filled = 0
    if missing_fill_mask.any():
        non_zero_tenure_missing = working.loc[missing_fill_mask, tenure_col] != 0
        if non_zero_tenure_missing.any():
            bad_count = int(non_zero_tenure_missing.sum())
            raise ValueError(
                f"Cannot fill {fill_col} with 0: {bad_count} missing rows have {tenure_col} != 0."
            )
        working.loc[missing_fill_mask, fill_col] = 0.0
        zero_tenure_filled = int(missing_fill_mask.sum())

    if working[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")

    unexpected_targets = set(working[target_col].unique()) - set(target_mapping.keys())
    if unexpected_targets:
        raise ValueError(
            f"Unexpected target values in '{target_col}': {sorted(unexpected_targets)}"
        )

    y = working[target_col].map(target_mapping).astype(int)
    ids = working[id_col].copy()
    X = working.drop(columns=[id_col, target_col])

    report = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "predictor_columns": int(X.shape[1]),
        "numeric_string_blanks": blank_counts,
        "zero_tenure_total_charges_filled": zero_tenure_filled,
        "rows_retained": int(len(X)),
    }
    return CleanedDataset(X=X, y=y, ids=ids, cleaning_report=report)


def identify_feature_types(
    X: pd.DataFrame,
    excluded_columns: tuple[str, ...] = (),
) -> FeatureGroups:
    """Dynamically partition predictor columns into numerical and categorical groups."""
    for forbidden in excluded_columns:
        if forbidden in X.columns:
            raise ValueError(f"Forbidden column '{forbidden}' found in predictor matrix.")

    numerical: list[str] = []
    categorical: list[str] = []

    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
            numerical.append(col)
        elif (
            pd.api.types.is_string_dtype(X[col])
            or isinstance(X[col].dtype, pd.CategoricalDtype)
            or X[col].dtype == object
            or pd.api.types.is_bool_dtype(X[col])
        ):
            categorical.append(col)
        else:
            raise TypeError(f"Unsupported dtype for column '{col}': {X[col].dtype}")

    return FeatureGroups(numerical=numerical, categorical=categorical)


def build_preprocessing_pipeline(
    feature_groups: FeatureGroups,
    preprocessing_cfg: dict[str, Any],
    scale_numerical: bool = True,
) -> ColumnTransformer:
    """Construct an unfitted scikit-learn ColumnTransformer for numerical and categorical data."""
    numeric_steps: list[tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(strategy=preprocessing_cfg["numeric_imputer_strategy"]),
        ),
    ]
    if scale_numerical:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=preprocessing_cfg["categorical_imputer_strategy"]),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown=preprocessing_cfg["encoder_handle_unknown"],
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, feature_groups.numerical),
            ("cat", categorical_pipeline, feature_groups.categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_and_transform_splits(
    split: SplitResult,
    preprocessing_cfg: dict[str, Any],
    excluded_columns: tuple[str, ...],
) -> tuple[ColumnTransformer, FeatureGroups, pd.DataFrame, pd.DataFrame]:
    """Fit preprocessing pipeline on X_train only, then transform X_train and X_test."""
    feature_groups = identify_feature_types(split.X_train, excluded_columns=excluded_columns)
    preprocessor = build_preprocessing_pipeline(feature_groups, preprocessing_cfg)

    # Fit strictly on training predictors (never on test data or target labels)
    X_train_arr = preprocessor.fit_transform(split.X_train)
    X_test_arr = preprocessor.transform(split.X_test)

    feature_names = list(preprocessor.get_feature_names_out())
    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=split.X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=split.X_test.index)

    validate_transformed_matrices(X_train_df, X_test_df)
    return preprocessor, feature_groups, X_train_df, X_test_df


def validate_transformed_matrices(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> None:
    """Verify transformed train/test DataFrames have matching schema and valid finite floats."""
    if list(X_train_df.columns) != list(X_test_df.columns):
        raise ValueError("Train and test transformed feature columns do not match.")

    for name, frame in (("X_train", X_train_df), ("X_test", X_test_df)):
        if frame.isna().any().any():
            raise ValueError(f"{name} contains NaN values after preprocessing.")
        arr = frame.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values after preprocessing.")


def save_preprocessing_pipeline(pipeline: ColumnTransformer, output_path: Path) -> Path:
    """Persist fitted preprocessing pipeline using joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return output_path


def load_preprocessing_pipeline(pipeline_path: Path) -> ColumnTransformer:
    """Reload a previously persisted preprocessing pipeline."""
    if not pipeline_path.is_file():
        raise FileNotFoundError(f"Preprocessing pipeline not found: {pipeline_path}")
    return joblib.load(pipeline_path)


def save_processed_datasets(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    split: SplitResult,
    processed_dir: Path,
    file_names: dict[str, str],
    target_column: str,
) -> dict[str, Path]:
    """Persist processed feature matrices, targets, and customer IDs separately."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "X_train": X_train_df,
        "X_test": X_test_df,
        "y_train": split.y_train.to_frame(name=target_column),
        "y_test": split.y_test.to_frame(name=target_column),
        "train_ids": split.train_ids.to_frame(),
        "test_ids": split.test_ids.to_frame(),
    }

    saved_paths: dict[str, Path] = {}
    for key, frame in outputs.items():
        dest = processed_dir / file_names[key]
        frame.to_csv(dest, index=False)
        saved_paths[key] = dest

    return saved_paths


def run_preprocessing_workflow(project_root: Path | None = None) -> dict[str, Any]:
    """Execute the complete configured cleaning, splitting, fitting, and persistence pipeline."""
    cfg = load_project_config(project_root)
    data_cfg = cfg["data"]
    split_cfg = cfg["splitting"]
    prep_cfg = cfg["preprocessing"]
    paths_cfg = cfg["paths"]

    raw_path = resolve_project_path(paths_cfg["data_raw"], project_root) / data_cfg["raw_filename"]
    processed_dir = resolve_project_path(paths_cfg["data_processed"], project_root)
    models_dir = resolve_project_path(paths_cfg["models_dir"], project_root)

    raw_df = load_raw_dataset(raw_path)
    cleaned = clean_churn_dataset(raw_df, data_cfg)

    split = create_stratified_split(
        X=cleaned.X,
        y=cleaned.y,
        ids=cleaned.ids,
        test_size=float(split_cfg["test_size"]),
        random_state=int(split_cfg["random_state"]),
        stratify=bool(split_cfg["stratify"]),
    )

    preprocessor, feature_groups, X_train_df, X_test_df = fit_and_transform_splits(
        split=split,
        preprocessing_cfg=prep_cfg,
        excluded_columns=(data_cfg["id_column"], data_cfg["target_column"]),
    )

    pipeline_path = save_preprocessing_pipeline(
        preprocessor,
        models_dir / prep_cfg["pipeline_filename"],
    )
    saved_files = save_processed_datasets(
        X_train_df=X_train_df,
        X_test_df=X_test_df,
        split=split,
        processed_dir=processed_dir,
        file_names=cfg["processed_files"],
        target_column=data_cfg["target_column"],
    )

    return {
        "cleaning_report": cleaned.cleaning_report,
        "feature_groups": feature_groups,
        "X_train_shape": X_train_df.shape,
        "X_test_shape": X_test_df.shape,
        "y_train_distribution": split.y_train.value_counts().to_dict(),
        "y_test_distribution": split.y_test.value_counts().to_dict(),
        "pipeline_path": pipeline_path,
        "saved_files": saved_files,
        "preprocessor": preprocessor,
        "split": split,
        "X_train_df": X_train_df,
        "X_test_df": X_test_df,
    }
