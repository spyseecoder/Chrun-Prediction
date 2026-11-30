"""Feature mapping and SHAP aggregation helpers for encoded and original features."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer


def build_encoded_to_original_mapping(preprocessor: ColumnTransformer) -> dict[str, str]:
    """Map every ColumnTransformer output feature name back to its original column name."""
    mapping: dict[str, str] = {}

    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        col_list = list(cols)
        if hasattr(transformer, "named_steps") and "encoder" in transformer.named_steps:
            encoder = transformer.named_steps["encoder"]
            encoded_names = list(encoder.get_feature_names_out(col_list))
            for orig_col, cats in zip(col_list, encoder.categories_):
                prefix = f"{orig_col}_"
                for cat in cats:
                    feat_name = f"{prefix}{cat}"
                    if feat_name in encoded_names:
                        mapping[feat_name] = orig_col
            # Catch any remaining encoded names via prefix longest-match
            for feat_name in encoded_names:
                if feat_name not in mapping:
                    matches = [c for c in col_list if feat_name.startswith(f"{c}_")]
                    if not matches:
                        raise ValueError(f"Could not map encoded feature '{feat_name}' to original column.")
                    mapping[feat_name] = max(matches, key=len)
        else:
            for orig_col in col_list:
                mapping[orig_col] = orig_col

    expected_out = list(preprocessor.get_feature_names_out())
    if set(mapping.keys()) != set(expected_out):
        missing = sorted(set(expected_out) - set(mapping.keys()))
        extra = sorted(set(mapping.keys()) - set(expected_out))
        raise ValueError(f"Feature mapping mismatch. Missing={missing}, Extra={extra}")

    return mapping


def aggregate_shap_to_original_features(
    shap_values: np.ndarray,
    encoded_feature_names: list[str],
    mapping: dict[str, str],
    original_feature_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Sum encoded SHAP contributions per sample into original feature contributions.

    Because Shapley values are additive in log-odds space, summing the SHAP values
    across all one-hot encoded levels of a categorical variable yields the exact
    net log-odds contribution of that original categorical feature for each customer.
    """
    if shap_values.ndim != 2 or shap_values.shape[1] != len(encoded_feature_names):
        raise ValueError(
            f"shap_values shape {shap_values.shape} does not match {len(encoded_feature_names)} encoded features."
        )

    if original_feature_order is None:
        seen: list[str] = []
        for enc in encoded_feature_names:
            orig = mapping[enc]
            if orig not in seen:
                seen.append(orig)
        original_feature_order = seen

    col_groups: dict[str, list[int]] = {orig: [] for orig in original_feature_order}
    for idx, enc in enumerate(encoded_feature_names):
        orig = mapping[enc]
        if orig not in col_groups:
            raise ValueError(f"Mapped feature '{orig}' missing from original_feature_order.")
        col_groups[orig].append(idx)

    agg_matrix = np.column_stack(
        [shap_values[:, col_groups[orig]].sum(axis=1) for orig in original_feature_order]
    )
    return agg_matrix, original_feature_order


def compute_global_shap_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    feature_values: np.ndarray | None = None,
) -> pd.DataFrame:
    """Summarize global SHAP importance magnitude and direction across observations."""
    if shap_values.shape[1] != len(feature_names):
        raise ValueError("Mismatch between SHAP columns and feature_names length.")

    rows: list[dict[str, Any]] = []
    abs_shap = np.abs(shap_values)

    for idx, name in enumerate(feature_names):
        sv_col = shap_values[:, idx]
        abs_col = abs_shap[:, idx]
        corr_dir = np.nan
        if feature_values is not None:
            fv_col = np.asarray(feature_values[:, idx], dtype=float)
            if np.std(fv_col) > 0 and np.std(sv_col) > 0:
                corr_dir = float(np.corrcoef(fv_col, sv_col)[0, 1])

        rows.append(
            {
                "feature": name,
                "mean_abs_shap": float(np.mean(abs_col)),
                "std_abs_shap": float(np.std(abs_col, ddof=1)) if len(abs_col) > 1 else 0.0,
                "mean_shap": float(np.mean(sv_col)),
                "min_shap": float(np.min(sv_col)),
                "max_shap": float(np.max(sv_col)),
                "value_shap_corr": round(corr_dir, 4) if not np.isnan(corr_dir) else np.nan,
            }
        )

    df_out = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df_out.insert(0, "rank", np.arange(1, len(df_out) + 1))
    return df_out
