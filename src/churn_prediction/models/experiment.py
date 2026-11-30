"""Experiment runner for leakage-safe baseline model training and tracking."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd

from churn_prediction.data.preprocessing import (
    clean_churn_dataset,
    identify_feature_types,
    load_raw_dataset,
)
from churn_prediction.data.splitting import SplitResult, create_stratified_split
from churn_prediction.models.baseline import (
    ModelSpec,
    build_model_pipeline,
    load_model_specs,
)
from churn_prediction.models.evaluate import evaluate_pipeline_cv
from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


def prepare_untransformed_split(
    cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    project_root: Path,
) -> SplitResult:
    """Reconstruct cleaned, untransformed train/test split and verify ID parity."""
    data_cfg = cfg["data"]
    split_cfg = cfg["splitting"]
    paths_cfg = cfg["paths"]

    raw_path = resolve_project_path(paths_cfg["data_raw"], project_root) / data_cfg["raw_filename"]
    raw_df = load_raw_dataset(raw_path)
    cleaned = clean_churn_dataset(raw_df, data_cfg)

    split = create_stratified_split(
        X=cleaned.X,
        y=cleaned.y,
        ids=cleaned.ids,
        test_size=float(model_cfg["modeling"]["test_size"]),
        random_state=int(model_cfg["modeling"]["random_state"]),
        stratify=bool(split_cfg["stratify"]),
    )

    # Cross-check against persisted split IDs if present to guarantee exact split parity
    processed_dir = resolve_project_path(paths_cfg["data_processed"], project_root)
    train_ids_path = processed_dir / cfg["processed_files"]["train_ids"]
    test_ids_path = processed_dir / cfg["processed_files"]["test_ids"]
    if train_ids_path.is_file() and test_ids_path.is_file():
        expected_train_ids = pd.read_csv(train_ids_path)[data_cfg["id_column"]].tolist()
        expected_test_ids = pd.read_csv(test_ids_path)[data_cfg["id_column"]].tolist()
        if split.train_ids.tolist() != expected_train_ids or split.test_ids.tolist() != expected_test_ids:
            raise ValueError(
                "Reconstructed train/test split IDs do not match persisted split IDs in data/processed/."
            )

    return split


def run_baseline_experiments(project_root: Path | None = None) -> dict[str, Any]:
    """Run 5-fold stratified CV on untransformed X_train and persist results & models."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    paths_cfg = cfg["paths"]
    modeling_cfg = model_cfg["modeling"]
    eval_cfg = model_cfg["evaluation"]

    split = prepare_untransformed_split(cfg, model_cfg, root)
    feature_groups = identify_feature_types(
        split.X_train,
        excluded_columns=(data_cfg["id_column"], data_cfg["target_column"]),
    )

    specs: list[ModelSpec] = load_model_specs(model_cfg)
    cv_folds = int(modeling_cfg["cv_folds"])
    random_state = int(modeling_cfg["random_state"])
    cv_shuffle = bool(modeling_cfg.get("cv_shuffle", True))

    models_dir = resolve_project_path(paths_cfg["models_dir"], root)
    eval_dir = resolve_project_path(paths_cfg["evaluation_dir"], root)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    experiment_records: list[dict[str, Any]] = []
    saved_models: dict[str, Path] = {}

    for spec in specs:
        unfitted_pipeline = build_model_pipeline(
            spec=spec,
            feature_groups=feature_groups,
            preprocessing_cfg=prep_cfg,
        )

        cv_result = evaluate_pipeline_cv(
            pipeline=unfitted_pipeline,
            model_name=spec.name,
            X_train=split.X_train,
            y_train=split.y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            shuffle=cv_shuffle,
        )

        # Fit candidate pipeline on full X_train only (X_test remains strictly held out)
        full_pipeline = build_model_pipeline(
            spec=spec,
            feature_groups=feature_groups,
            preprocessing_cfg=prep_cfg,
        )
        fit_start = perf_counter()
        full_pipeline.fit(split.X_train, split.y_train)
        full_fit_duration = perf_counter() - fit_start

        model_path = models_dir / f"baseline_{spec.name}.joblib"
        joblib.dump(full_pipeline, model_path)
        saved_models[spec.name] = model_path

        preprocessing_summary = {
            "numeric_imputer": prep_cfg["numeric_imputer_strategy"],
            "scale_numerical": spec.scale_numerical,
            "categorical_imputer": prep_cfg["categorical_imputer_strategy"],
            "encoder": f"OneHotEncoder(handle_unknown={prep_cfg['encoder_handle_unknown']})",
            "n_numerical_features": len(feature_groups.numerical),
            "n_categorical_features": len(feature_groups.categorical),
        }

        summary_row = {
            "model_name": spec.name,
            "class_name": spec.class_name,
            "category": spec.category,
            "scale_numerical": spec.scale_numerical,
            "random_seed": random_state,
            **cv_result.summary_metrics,
            "total_cv_duration_sec": cv_result.total_cv_duration_sec,
            "full_train_fit_duration_sec": round(float(full_fit_duration), 4),
        }
        summary_rows.append(summary_row)
        all_fold_rows.extend(cv_result.fold_metrics)

        experiment_records.append(
            {
                "model_name": spec.name,
                "class_name": spec.class_name,
                "category": spec.category,
                "model_params": spec.params,
                "random_seed": random_state,
                "cv_strategy": {
                    "type": "StratifiedKFold",
                    "n_splits": cv_folds,
                    "shuffle": cv_shuffle,
                    "random_state": random_state,
                },
                "preprocessing_config": preprocessing_summary,
                "fold_metrics": cv_result.fold_metrics,
                "mean_and_std_metrics": cv_result.summary_metrics,
                "total_cv_duration_sec": cv_result.total_cv_duration_sec,
                "full_train_fit_duration_sec": round(float(full_fit_duration), 4),
                "saved_model_path": str(model_path.relative_to(root)),
            }
        )

    ranking_col = f"{eval_cfg['primary_ranking_metric']}_mean"
    summary_df = pd.DataFrame(summary_rows).sort_values(ranking_col, ascending=False).reset_index(drop=True)
    folds_df = pd.DataFrame(all_fold_rows)

    summary_csv_path = eval_dir / eval_cfg["summary_csv"]
    folds_csv_path = eval_dir / eval_cfg["folds_csv"]
    experiment_json_path = eval_dir / eval_cfg["experiment_json"]

    summary_df.to_csv(summary_csv_path, index=False)
    folds_df.to_csv(folds_csv_path, index=False)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_shape": list(split.X_train.shape),
        "held_out_test_shape": list(split.X_test.shape),
        "test_set_evaluated": False,
        "experiments": experiment_records,
    }
    with experiment_json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return {
        "summary_df": summary_df,
        "folds_df": folds_df,
        "summary_csv_path": summary_csv_path,
        "folds_csv_path": folds_csv_path,
        "experiment_json_path": experiment_json_path,
        "saved_models": saved_models,
        "train_shape": split.X_train.shape,
        "test_shape": split.X_test.shape,
    }
