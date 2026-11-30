"""Leakage-safe hyperparameter optimization using RandomizedSearchCV."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn_prediction.data.preprocessing import FeatureGroups, identify_feature_types
from churn_prediction.models.baseline import (
    ModelSpec,
    build_model_pipeline,
    load_model_specs,
)
from churn_prediction.models.evaluate import METRIC_NAMES, evaluate_pipeline_cv
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


@dataclass(frozen=True)
class TuningSpec:
    """Configuration for hyperparameter optimization of one model family."""

    name: str
    base_spec: ModelSpec
    fixed_params: dict[str, Any]
    param_distributions: dict[str, Any] | list[dict[str, Any]]


def load_tuning_specs(model_cfg: dict[str, Any]) -> list[TuningSpec]:
    """Build TuningSpec objects from config/model_config.yaml."""
    base_specs = {spec.name: spec for spec in load_model_specs(model_cfg)}
    tuning_models = model_cfg.get("tuning", {}).get("models", {})
    if not tuning_models:
        raise ValueError("No 'tuning.models' configuration found in model_config.yaml.")

    specs: list[TuningSpec] = []
    for name, entry in tuning_models.items():
        base_name = entry["base_model"]
        if base_name not in base_specs:
            raise ValueError(f"Unknown base_model '{base_name}' in tuning config for '{name}'.")
        base_spec = base_specs[base_name]
        fixed_params = dict(entry.get("fixed_params", {}))
        tuned_base = ModelSpec(
            name=name,
            class_name=base_spec.class_name,
            category=base_spec.category,
            scale_numerical=base_spec.scale_numerical,
            params=fixed_params,
        )
        specs.append(
            TuningSpec(
                name=name,
                base_spec=tuned_base,
                fixed_params=fixed_params,
                param_distributions=entry["param_distributions"],
            )
        )
    return specs


def run_single_randomized_search(
    tuning_spec: TuningSpec,
    feature_groups: FeatureGroups,
    preprocessing_cfg: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    cv_shuffle: bool,
    random_state: int,
    n_iter: int,
    scoring: str,
    n_jobs: int,
) -> tuple[RandomizedSearchCV, float]:
    """Fit RandomizedSearchCV on untransformed X_train with preprocessing inside the Pipeline."""
    pipeline = build_model_pipeline(
        spec=tuning_spec.base_spec,
        feature_groups=feature_groups,
        preprocessing_cfg=preprocessing_cfg,
    )

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=cv_shuffle,
        random_state=random_state if cv_shuffle else None,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=tuning_spec.param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        random_state=random_state,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )

    start = perf_counter()
    search.fit(X_train, y_train)
    duration = perf_counter() - start
    return search, round(float(duration), 4)


def _extract_classifier_params(best_pipeline_params: dict[str, Any]) -> dict[str, Any]:
    """Strip the 'classifier__' prefix from pipeline parameters."""
    prefix = "classifier__"
    return {
        key[len(prefix):]: value
        for key, value in best_pipeline_params.items()
        if key.startswith(prefix)
    }


def build_baseline_comparison_table(
    optimized_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join baseline and optimized CV summaries and compute metric deltas."""
    base_indexed = baseline_df.set_index("model_name")
    rows: list[dict[str, Any]] = []

    for _, opt_row in optimized_df.iterrows():
        name = opt_row["model_name"]
        row: dict[str, Any] = {
            "model_name": name,
            "category": opt_row["category"],
        }
        if name in base_indexed.index:
            base_row = base_indexed.loc[name]
            for metric in METRIC_NAMES:
                base_val = float(base_row[f"{metric}_mean"])
                opt_val = float(opt_row[f"{metric}_mean"])
                row[f"baseline_{metric}"] = round(base_val, 4)
                row[f"optimized_{metric}"] = round(opt_val, 4)
                row[f"delta_{metric}"] = round(opt_val - base_val, 4)
            row["baseline_pr_auc_std"] = round(float(base_row["pr_auc_std"]), 4)
            row["optimized_pr_auc_std"] = round(float(opt_row["pr_auc_std"]), 4)
            row["baseline_cv_duration_sec"] = round(float(base_row["total_cv_duration_sec"]), 4)
        row["search_duration_sec"] = round(float(opt_row["search_duration_sec"]), 4)
        row["optimized_cv_duration_sec"] = round(float(opt_row["total_cv_duration_sec"]), 4)
        row["full_train_fit_duration_sec"] = round(float(opt_row["full_train_fit_duration_sec"]), 4)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("optimized_pr_auc", ascending=False).reset_index(drop=True)


def run_hyperparameter_optimization(project_root: Path | None = None) -> dict[str, Any]:
    """Run RandomizedSearchCV across configured models, re-evaluate via CV, and persist outputs."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    paths_cfg = cfg["paths"]
    modeling_cfg = model_cfg["modeling"]
    eval_cfg = model_cfg["evaluation"]
    tuning_cfg = model_cfg["tuning"]

    split = prepare_untransformed_split(cfg, model_cfg, root)
    feature_groups = identify_feature_types(
        split.X_train,
        excluded_columns=(data_cfg["id_column"], data_cfg["target_column"]),
    )

    tuning_specs = load_tuning_specs(model_cfg)
    cv_folds = int(modeling_cfg["cv_folds"])
    cv_shuffle = bool(modeling_cfg.get("cv_shuffle", True))
    random_state = int(tuning_cfg["random_state"])
    n_iter = int(tuning_cfg["n_iter"])
    scoring = str(tuning_cfg["scoring"])
    n_jobs = int(tuning_cfg["n_jobs"])

    models_dir = resolve_project_path(paths_cfg["models_dir"], root)
    eval_dir = resolve_project_path(paths_cfg["evaluation_dir"], root)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    search_rows: list[dict[str, Any]] = []
    optimized_summary_rows: list[dict[str, Any]] = []
    experiment_records: list[dict[str, Any]] = []
    saved_models: dict[str, Path] = {}

    for spec in tuning_specs:
        search, search_duration = run_single_randomized_search(
            tuning_spec=spec,
            feature_groups=feature_groups,
            preprocessing_cfg=prep_cfg,
            X_train=split.X_train,
            y_train=split.y_train,
            cv_folds=cv_folds,
            cv_shuffle=cv_shuffle,
            random_state=random_state,
            n_iter=n_iter,
            scoring=scoring,
            n_jobs=n_jobs,
        )

        cv_res_df = pd.DataFrame(search.cv_results_)
        cv_res_df.insert(0, "model_name", spec.name)
        search_rows.extend(cv_res_df.to_dict(orient="records"))

        best_clf_params = {
            **spec.fixed_params,
            **_extract_classifier_params(search.best_params_),
        }
        best_spec = ModelSpec(
            name=spec.name,
            class_name=spec.base_spec.class_name,
            category=spec.base_spec.category,
            scale_numerical=spec.base_spec.scale_numerical,
            params=best_clf_params,
        )

        # Fair apples-to-apples CV evaluation on the best configuration using identical CV helper
        best_unfitted_pipeline: Pipeline = build_model_pipeline(
            spec=best_spec,
            feature_groups=feature_groups,
            preprocessing_cfg=prep_cfg,
        )
        cv_eval = evaluate_pipeline_cv(
            pipeline=best_unfitted_pipeline,
            model_name=spec.name,
            X_train=split.X_train,
            y_train=split.y_train,
            cv_folds=cv_folds,
            random_state=int(modeling_cfg["random_state"]),
            shuffle=cv_shuffle,
        )

        # Persist refitted best pipeline on full X_train (never overwriting baseline_*.joblib)
        model_path = models_dir / f"optimized_{spec.name}.joblib"
        fit_start = perf_counter()
        best_pipeline = build_model_pipeline(
            spec=best_spec,
            feature_groups=feature_groups,
            preprocessing_cfg=prep_cfg,
        )
        best_pipeline.fit(split.X_train, split.y_train)
        full_fit_duration = round(float(perf_counter() - fit_start), 4)
        joblib.dump(best_pipeline, model_path)
        saved_models[spec.name] = model_path

        optimized_summary_rows.append(
            {
                "model_name": spec.name,
                "class_name": spec.base_spec.class_name,
                "category": spec.base_spec.category,
                "scale_numerical": spec.base_spec.scale_numerical,
                "random_seed": random_state,
                "search_best_pr_auc": float(search.best_score_),
                "search_duration_sec": search_duration,
                **cv_eval.summary_metrics,
                "total_cv_duration_sec": cv_eval.total_cv_duration_sec,
                "full_train_fit_duration_sec": full_fit_duration,
                "best_params_json": json.dumps(best_clf_params, sort_keys=True),
            }
        )

        experiment_records.append(
            {
                "model_name": spec.name,
                "class_name": spec.base_spec.class_name,
                "category": spec.base_spec.category,
                "search_method": tuning_cfg["method"],
                "n_iter": n_iter,
                "scoring": scoring,
                "random_seed": random_state,
                "param_distributions": spec.param_distributions,
                "best_pipeline_params": search.best_params_,
                "best_classifier_config": best_clf_params,
                "search_best_cv_score": float(search.best_score_),
                "search_duration_sec": search_duration,
                "cv_fold_metrics": cv_eval.fold_metrics,
                "mean_and_std_metrics": cv_eval.summary_metrics,
                "total_cv_duration_sec": cv_eval.total_cv_duration_sec,
                "full_train_fit_duration_sec": full_fit_duration,
                "saved_model_path": str(model_path.relative_to(root)),
            }
        )

    search_results_df = pd.DataFrame(search_rows)
    optimized_df = (
        pd.DataFrame(optimized_summary_rows)
        .sort_values(f"{eval_cfg['primary_ranking_metric']}_mean", ascending=False)
        .reset_index(drop=True)
    )

    baseline_csv_path = eval_dir / eval_cfg["summary_csv"]
    baseline_df = pd.read_csv(baseline_csv_path)
    comparison_df = build_baseline_comparison_table(optimized_df, baseline_df)

    search_results_path = eval_dir / tuning_cfg["search_results_csv"]
    optimized_summary_path = eval_dir / tuning_cfg["optimized_summary_csv"]
    comparison_csv_path = eval_dir / tuning_cfg["comparison_csv"]
    optimized_json_path = eval_dir / tuning_cfg["optimized_json"]

    search_results_df.to_csv(search_results_path, index=False)
    optimized_df.to_csv(optimized_summary_path, index=False)
    comparison_df.to_csv(comparison_csv_path, index=False)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_shape": list(split.X_train.shape),
        "held_out_test_shape": list(split.X_test.shape),
        "test_set_evaluated": False,
        "experiments": experiment_records,
    }
    with optimized_json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return {
        "search_results_df": search_results_df,
        "optimized_df": optimized_df,
        "comparison_df": comparison_df,
        "search_results_path": search_results_path,
        "optimized_summary_path": optimized_summary_path,
        "comparison_csv_path": comparison_csv_path,
        "optimized_json_path": optimized_json_path,
        "saved_models": saved_models,
        "train_shape": split.X_train.shape,
        "test_shape": split.X_test.shape,
    }
