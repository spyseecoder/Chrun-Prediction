"""Train-test splitting utilities with stratification and leakage validation."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitResult:
    """Container holding train/test feature, target, and identifier splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_ids: pd.Series
    test_ids: pd.Series


def create_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    ids: pd.Series,
    test_size: float,
    random_state: int,
    stratify: bool = True,
) -> SplitResult:
    """Split predictors, target, and identifiers into stratified train/test sets.

    The split is performed prior to fitting any preprocessing transformers to
    prevent distribution leakage between training and test partitions.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    if not (len(X) == len(y) == len(ids)):
        raise ValueError("X, y, and ids must have identical row counts.")

    if not (X.index.equals(y.index) and X.index.equals(ids.index)):
        raise ValueError("X, y, and ids must share identical index alignment.")

    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test, train_ids, test_ids = train_test_split(
        X,
        y,
        ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )

    result = SplitResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_ids=train_ids,
        test_ids=test_ids,
    )
    validate_split(result, original_target=y)
    return result


def validate_split(
    split: SplitResult,
    original_target: pd.Series,
    tolerance: float = 0.01,
) -> None:
    """Validate split row conservation, zero ID/index overlap, and stratification."""
    total_rows = len(split.X_train) + len(split.X_test)
    if total_rows != len(original_target):
        raise ValueError(
            f"Split row count mismatch: expected {len(original_target)}, got {total_rows}."
        )

    index_overlap = split.X_train.index.intersection(split.X_test.index)
    if len(index_overlap) > 0:
        raise ValueError(f"Detected {len(index_overlap)} overlapping indices across splits.")

    id_overlap = set(split.train_ids).intersection(set(split.test_ids))
    if id_overlap:
        raise ValueError(f"Detected {len(id_overlap)} overlapping customer IDs across splits.")

    orig_dist = original_target.value_counts(normalize=True)
    train_dist = split.y_train.value_counts(normalize=True)
    test_dist = split.y_test.value_counts(normalize=True)

    for label, orig_prop in orig_dist.items():
        train_diff = abs(float(train_dist.get(label, 0.0)) - float(orig_prop))
        test_diff = abs(float(test_dist.get(label, 0.0)) - float(orig_prop))
        if train_diff > tolerance or test_diff > tolerance:
            raise ValueError(
                f"Target distribution drift for class {label}: "
                f"train_diff={train_diff:.4f}, test_diff={test_diff:.4f}"
            )
