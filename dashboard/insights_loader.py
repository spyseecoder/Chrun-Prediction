"""Read-only artifact loaders for Model Performance and Retention Intelligence pages."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd

from churn_prediction.utils.config import get_project_root, load_project_config, load_yaml_config, resolve_project_path


@dataclass(frozen=True)
class ModelPerformanceArtifacts:
    """Verified evaluation artifacts spanning Baseline CV, Optimized CV, Nested CV, OOF, and Holdout Test."""

    test_set_size: int
    test_positive_count: int
    test_negative_count: int
    selected_model: str
    calibration_method: str
    roc_auc: float
    pr_auc: float
    f1_at_primary: float
    recall_at_primary: float
    balanced_accuracy_at_primary: float
    brier_score: float
    log_loss: float
    ece: float
    mce: float
    primary_threshold: float
    calibration_bins: tuple[dict[str, Any], ...]
    metrics_by_threshold_df: pd.DataFrame
    confusion_matrices_df: pd.DataFrame
    confidence_intervals_df: pd.DataFrame | None
    baseline_cv_df: pd.DataFrame | None
    optimized_cv_df: pd.DataFrame | None
    baseline_vs_optimized_df: pd.DataFrame | None
    nested_cv_df: pd.DataFrame | None
    oof_calibration_df: pd.DataFrame | None
    test_calibration_df: pd.DataFrame | None
    generalization_df: pd.DataFrame | None
    missing_optional_files: tuple[str, ...]


@dataclass(frozen=True)
class RetentionIntelligenceArtifacts:
    """Verified explainability and retention artifacts strictly excluding raw customer IDs."""

    test_records_explained: int
    original_feature_count: int
    encoded_feature_count: int
    ensemble_base_log_odds: float
    max_shap_additivity_error: float
    decision_threshold: float
    calibration_note: str
    aggregated_shap_df: pd.DataFrame
    encoded_shap_df: pd.DataFrame | None
    segments_df: pd.DataFrame
    cohorts_df: pd.DataFrame
    missing_optional_files: tuple[str, ...]


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_model_performance_artifacts(
    *,
    evaluation_dir: Path | None = None,
    final_test_dir: Path | None = None,
    project_root: Path | None = None,
) -> ModelPerformanceArtifacts | None:
    """Load verified evaluation artifacts from disk without triggering model inference."""
    root = get_project_root(project_root)
    project_cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    eval_root = evaluation_dir or resolve_project_path(project_cfg["paths"]["evaluation_dir"], root)
    final_cfg = model_cfg["final_evaluation"]
    final_out = final_cfg["outputs"]
    final_root = final_test_dir or (eval_root / final_cfg["results_subdir"])
    primary_threshold = float(final_cfg["primary_threshold"])

    summary_json = _read_json_if_exists(final_root / final_out["summary_json"])
    metrics_df = _read_csv_if_exists(final_root / final_out["metrics_csv"])
    cm_df = _read_csv_if_exists(final_root / final_out["confusion_matrices_csv"])

    if summary_json is None or metrics_df is None or cm_df is None:
        return None

    prob_metrics = summary_json["probability_metrics"]
    primary_rows = metrics_df[metrics_df["threshold"].sub(primary_threshold).abs() < 1e-6]
    if primary_rows.empty:
        return None
    primary_row = primary_rows.iloc[0]

    eval_out = model_cfg["evaluation"]
    tuning_out = model_cfg["tuning"]
    thresh_out = model_cfg["threshold_optimization"]["outputs"]

    optional_specs = {
        "confidence_intervals_df": final_root / final_out["confidence_intervals_csv"],
        "baseline_cv_df": eval_root / eval_out["summary_csv"],
        "optimized_cv_df": eval_root / tuning_out["optimized_summary_csv"],
        "baseline_vs_optimized_df": eval_root / tuning_out["comparison_csv"],
        "nested_cv_df": eval_root / thresh_out["nested_cv_summary_csv"],
        "oof_calibration_df": eval_root / thresh_out["calibration_csv"],
        "test_calibration_df": final_root / final_out["calibration_csv"],
        "generalization_df": final_root / final_out["generalization_csv"],
    }

    loaded_opts: dict[str, pd.DataFrame | None] = {}
    missing_opt: list[str] = []
    for attr_name, file_path in optional_specs.items():
        df = _read_csv_if_exists(file_path)
        loaded_opts[attr_name] = df
        if df is None:
            missing_opt.append(file_path.name)

    return ModelPerformanceArtifacts(
        test_set_size=int(summary_json["test_set_size"]),
        test_positive_count=int(summary_json["test_positive_count"]),
        test_negative_count=int(summary_json["test_negative_count"]),
        selected_model=str(summary_json["selected_model"]),
        calibration_method=str(summary_json["calibration_method"]),
        roc_auc=round(float(primary_row["roc_auc"]), 4),
        pr_auc=round(float(primary_row["pr_auc"]), 4),
        f1_at_primary=round(float(primary_row["f1"]), 4),
        recall_at_primary=round(float(primary_row["recall"]), 4),
        balanced_accuracy_at_primary=round(float(primary_row["balanced_accuracy"]), 4),
        brier_score=round(float(prob_metrics["brier_score"]), 4),
        log_loss=round(float(prob_metrics["log_loss"]), 5),
        ece=round(float(prob_metrics["ece"]), 5),
        mce=round(float(prob_metrics["mce"]), 5),
        primary_threshold=primary_threshold,
        calibration_bins=tuple(summary_json.get("calibration_bin_stats", [])),
        metrics_by_threshold_df=metrics_df,
        confusion_matrices_df=cm_df,
        confidence_intervals_df=loaded_opts["confidence_intervals_df"],
        baseline_cv_df=loaded_opts["baseline_cv_df"],
        optimized_cv_df=loaded_opts["optimized_cv_df"],
        baseline_vs_optimized_df=loaded_opts["baseline_vs_optimized_df"],
        nested_cv_df=loaded_opts["nested_cv_df"],
        oof_calibration_df=loaded_opts["oof_calibration_df"],
        test_calibration_df=loaded_opts["test_calibration_df"],
        generalization_df=loaded_opts["generalization_df"],
        missing_optional_files=tuple(missing_opt),
    )


def load_retention_intelligence_artifacts(
    *,
    explainability_dir: Path | None = None,
    project_root: Path | None = None,
) -> RetentionIntelligenceArtifacts | None:
    """Load verified SHAP, segment, and cohort artifacts without loading any ML model."""
    root = get_project_root(project_root)
    project_cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    eval_root = resolve_project_path(project_cfg["paths"]["evaluation_dir"], root)
    exp_cfg = model_cfg["explainability"]
    exp_out = exp_cfg["outputs"]
    exp_root = explainability_dir or (eval_root / exp_cfg["results_subdir"])

    agg_df = _read_csv_if_exists(exp_root / exp_out["global_aggregated_csv"])
    seg_df = _read_csv_if_exists(exp_root / exp_out["retention_segments_csv"])
    cohort_df = _read_csv_if_exists(exp_root / exp_out["cohort_summary_csv"])

    if agg_df is None or seg_df is None or cohort_df is None:
        return None

    missing_opt: list[str] = []
    enc_path = exp_root / exp_out["global_encoded_csv"]
    enc_df = _read_csv_if_exists(enc_path)
    if enc_df is None:
        missing_opt.append(enc_path.name)

    sum_path = exp_root / exp_out["explainability_summary_json"]
    exp_summary = _read_json_if_exists(sum_path)
    if exp_summary is None:
        missing_opt.append(sum_path.name)
        exp_summary = {}

    return RetentionIntelligenceArtifacts(
        test_records_explained=int(exp_summary.get("test_records_explained", 0)),
        original_feature_count=int(exp_summary.get("original_feature_count", len(agg_df))),
        encoded_feature_count=int(exp_summary.get("encoded_feature_count", len(enc_df) if enc_df is not None else 0)),
        ensemble_base_log_odds=float(exp_summary.get("ensemble_base_log_odds", 0.0)),
        max_shap_additivity_error=float(exp_summary.get("max_shap_additivity_error", 0.0)),
        decision_threshold=float(exp_summary.get("decision_threshold", exp_cfg["decision_threshold"])),
        calibration_note=str(
            exp_summary.get(
                "calibration_note",
                "SHAP TreeExplainer explains raw log-odds of the 5-fold XGBClassifier ensemble, not isotonic-calibrated probabilities.",
            )
        ),
        aggregated_shap_df=agg_df,
        encoded_shap_df=enc_df,
        segments_df=seg_df,
        cohorts_df=cohort_df,
        missing_optional_files=tuple(missing_opt),
    )
