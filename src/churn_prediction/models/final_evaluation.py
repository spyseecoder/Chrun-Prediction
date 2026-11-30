"""Independent final evaluation of the selected model on the unseen test split."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from churn_prediction.models.calibration import (
    compute_calibration_errors,
    evaluate_probability_calibration,
)
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.models.threshold import compute_threshold_metrics
from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float],
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute stratified bootstrap percentile confidence intervals on test metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]

    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence_level) / 2.0
    low_q, high_q = alpha * 100.0, (1.0 - alpha) * 100.0

    prob_records: list[dict[str, float]] = []
    thresh_records: dict[float, list[dict[str, float]]] = {t: [] for t in thresholds}

    for _ in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        yt_b = y_t[b_idx]
        yp_b = y_p[b_idx]

        prob_records.append(evaluate_probability_calibration(yt_b, yp_b, n_bins=n_bins))
        for t in thresholds:
            m = compute_threshold_metrics(yt_b, yp_b, threshold=float(t))
            thresh_records[t].append(
                {
                    "accuracy": float(m["accuracy"]),
                    "precision": float(m["precision"]),
                    "recall": float(m["recall"]),
                    "f1": float(m["f1"]),
                    "specificity": float(m["specificity"]),
                    "balanced_accuracy": float(m["balanced_accuracy"]),
                }
            )

    rows: list[dict[str, Any]] = []
    prob_df = pd.DataFrame(prob_records)
    base_prob = evaluate_probability_calibration(y_t, y_p, n_bins=n_bins)
    for metric in ["roc_auc", "pr_auc", "brier_score", "log_loss", "ece"]:
        vals = prob_df[metric].to_numpy()
        rows.append(
            {
                "scope": "probability",
                "threshold": np.nan,
                "metric": metric,
                "estimate": round(float(base_prob[metric]), 5),
                "ci_lower": round(float(np.percentile(vals, low_q)), 5),
                "ci_upper": round(float(np.percentile(vals, high_q)), 5),
                "bootstrap_std": round(float(np.std(vals, ddof=1)), 5),
            }
        )

    for t in thresholds:
        t_df = pd.DataFrame(thresh_records[t])
        base_t = compute_threshold_metrics(y_t, y_p, threshold=float(t))
        for metric in ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy"]:
            vals = t_df[metric].to_numpy()
            rows.append(
                {
                    "scope": "threshold",
                    "threshold": float(t),
                    "metric": metric,
                    "estimate": round(float(base_t[metric]), 5),
                    "ci_lower": round(float(np.percentile(vals, low_q)), 5),
                    "ci_upper": round(float(np.percentile(vals, high_q)), 5),
                    "bootstrap_std": round(float(np.std(vals, ddof=1)), 5),
                }
            )

    return pd.DataFrame(rows)


def run_final_test_evaluation(project_root: Path | None = None) -> dict[str, Any]:
    """Run pre-evaluation checks, score the untouched test set once, and persist reports."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    thresh_cfg = model_cfg["threshold_optimization"]
    final_cfg = model_cfg["final_evaluation"]

    models_dir = resolve_project_path(paths_cfg["models_dir"], root)
    eval_dir = resolve_project_path(paths_cfg["evaluation_dir"], root)
    results_dir = eval_dir / final_cfg["results_subdir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_model_path = models_dir / thresh_cfg["outputs"]["selected_model_filename"]
    selected_config_path = models_dir / thresh_cfg["outputs"]["selected_config_filename"]
    raw_path = resolve_project_path(paths_cfg["data_raw"], root) / data_cfg["raw_filename"]

    if not selected_model_path.is_file() or not selected_config_path.is_file():
        raise FileNotFoundError("Selected model artifact or config is missing.")

    with selected_config_path.open("r", encoding="utf-8") as handle:
        selected_config = json.load(handle)

    if selected_config.get("test_set_evaluated") is not False:
        raise ValueError("Selected model config indicates test set was already evaluated prior to final validation.")

    model_sha256_before = compute_file_sha256(selected_model_path)
    raw_sha256_before = compute_file_sha256(raw_path)

    split = prepare_untransformed_split(cfg, model_cfg, root)
    model = joblib.load(selected_model_path)

    # Strict pre-evaluation schema and isolation checks
    if list(model.feature_names_in_) != list(split.X_test.columns):
        raise ValueError("Model input schema does not match X_test columns.")
    if data_cfg["id_column"] in list(model.feature_names_in_):
        raise ValueError("customerID leaked into model features.")
    if len(split.X_test) != 1409:
        raise ValueError(f"Expected 1,409 test records, found {len(split.X_test)}.")
    if set(split.train_ids).intersection(set(split.test_ids)):
        raise ValueError("Train and test customer IDs overlap.")

    # Generate test churn probabilities ONCE without modifying model or thresholds
    y_test = split.y_test.to_numpy(dtype=int)
    y_prob = np.asarray(model.predict_proba(split.X_test)[:, 1], dtype=float)
    if not np.isfinite(y_prob).all() or np.any(y_prob < 0.0) or np.any(y_prob > 1.0):
        raise ValueError("Predicted test probabilities must be finite and within [0, 1].")

    n_bins = int(thresh_cfg["calibration"]["n_bins"])
    prob_metrics = evaluate_probability_calibration(y_test, y_prob, n_bins=n_bins)
    cal_details = compute_calibration_errors(y_test, y_prob, n_bins=n_bins)

    thresholds = [float(t) for t in final_cfg["thresholds"]]
    threshold_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    pred_df = pd.DataFrame(
        {
            data_cfg["id_column"]: split.test_ids.to_numpy(),
            "actual_churn": y_test,
            "predicted_probability": y_prob,
        }
    )

    for t in thresholds:
        t_metrics = compute_threshold_metrics(y_test, y_prob, threshold=t)
        threshold_rows.append(
            {
                "threshold": float(t),
                "accuracy": round(float(t_metrics["accuracy"]), 4),
                "precision": round(float(t_metrics["precision"]), 4),
                "recall": round(float(t_metrics["recall"]), 4),
                "f1": round(float(t_metrics["f1"]), 4),
                "specificity": round(float(t_metrics["specificity"]), 4),
                "balanced_accuracy": round(float(t_metrics["balanced_accuracy"]), 4),
                "fpr": round(float(t_metrics["fpr"]), 4),
                "fnr": round(float(t_metrics["fnr"]), 4),
                "roc_auc": round(float(prob_metrics["roc_auc"]), 4),
                "pr_auc": round(float(prob_metrics["pr_auc"]), 4),
                "brier_score": round(float(prob_metrics["brier_score"]), 5),
                "log_loss": round(float(prob_metrics["log_loss"]), 5),
                "ece": round(float(prob_metrics["ece"]), 5),
                "tp": int(t_metrics["tp"]),
                "fp": int(t_metrics["fp"]),
                "tn": int(t_metrics["tn"]),
                "fn": int(t_metrics["fn"]),
            }
        )
        cm_rows.append(
            {
                "threshold": float(t),
                "tp": int(t_metrics["tp"]),
                "fp": int(t_metrics["fp"]),
                "tn": int(t_metrics["tn"]),
                "fn": int(t_metrics["fn"]),
            }
        )
        pred_df[f"pred_t_{t:.2f}"] = (y_prob >= t).astype(int)

    metrics_df = pd.DataFrame(threshold_rows)
    cm_df = pd.DataFrame(cm_rows)

    # Compare test calibration against OOF calibration for selected model
    oof_cal_df = pd.read_csv(eval_dir / thresh_cfg["outputs"]["calibration_csv"])
    sel_name = selected_config["selected_model"]
    sel_cal_method = selected_config["selected_calibration_method"]
    oof_sel_cal = oof_cal_df[
        (oof_cal_df["model_name"] == sel_name)
        & (oof_cal_df["calibration_method"] == sel_cal_method)
    ].iloc[0]

    calibration_comp_df = pd.DataFrame(
        [
            {
                "evaluation_split": "OOF (Nested CV, n=5,634)",
                "model_name": sel_name,
                "calibration_method": sel_cal_method,
                "brier_score": round(float(oof_sel_cal["brier_score"]), 5),
                "log_loss": round(float(oof_sel_cal["log_loss"]), 5),
                "ece": round(float(oof_sel_cal["ece"]), 5),
                "mce": round(float(oof_sel_cal["mce"]), 5),
                "roc_auc": round(float(oof_sel_cal["roc_auc"]), 5),
                "pr_auc": round(float(oof_sel_cal["pr_auc"]), 5),
            },
            {
                "evaluation_split": "Held-Out Test (n=1,409)",
                "model_name": sel_name,
                "calibration_method": sel_cal_method,
                "brier_score": round(float(prob_metrics["brier_score"]), 5),
                "log_loss": round(float(prob_metrics["log_loss"]), 5),
                "ece": round(float(prob_metrics["ece"]), 5),
                "mce": round(float(prob_metrics["mce"]), 5),
                "roc_auc": round(float(prob_metrics["roc_auc"]), 5),
                "pr_auc": round(float(prob_metrics["pr_auc"]), 5),
            },
        ]
    )

    # Build Generalization Analysis across Baseline CV -> Optimized CV -> Nested CV -> OOF -> Final Test
    base_cv = pd.read_csv(eval_dir / model_cfg["evaluation"]["summary_csv"])
    opt_cv = pd.read_csv(eval_dir / model_cfg["tuning"]["optimized_summary_csv"])
    nested_cv = pd.read_csv(eval_dir / thresh_cfg["outputs"]["nested_cv_summary_csv"])
    oof_opt_thresh = pd.read_csv(eval_dir / thresh_cfg["outputs"]["optimal_thresholds_csv"])

    base_row = base_cv[base_cv["model_name"] == sel_name].iloc[0]
    opt_row = opt_cv[opt_cv["model_name"] == sel_name].iloc[0]
    nest_row = nested_cv[nested_cv["model_name"] == sel_name].iloc[0]
    cal_prob_type = f"calibrated_{sel_cal_method}" if sel_cal_method != "uncalibrated" else "uncalibrated"
    oof_t31 = oof_opt_thresh[
        (oof_opt_thresh["model_name"] == sel_name)
        & (oof_opt_thresh["probability_type"] == cal_prob_type)
        & (oof_opt_thresh["criterion"] == "max_f1")
    ].iloc[0]
    oof_t50 = oof_opt_thresh[
        (oof_opt_thresh["model_name"] == sel_name)
        & (oof_opt_thresh["probability_type"] == cal_prob_type)
        & (oof_opt_thresh["criterion"] == "default_0.50")
    ].iloc[0]
    test_t31 = metrics_df[metrics_df["threshold"] == 0.31].iloc[0]
    test_t50 = metrics_df[metrics_df["threshold"] == 0.50].iloc[0]

    generalization_df = pd.DataFrame(
        [
            {
                "stage": "Baseline 5-Fold CV (t=0.50)",
                "n_samples": 5634,
                "roc_auc": round(float(base_row["roc_auc_mean"]), 4),
                "pr_auc": round(float(base_row["pr_auc_mean"]), 4),
                "accuracy": round(float(base_row["accuracy_mean"]), 4),
                "precision": round(float(base_row["precision_mean"]), 4),
                "recall": round(float(base_row["recall_mean"]), 4),
                "f1": round(float(base_row["f1_mean"]), 4),
                "balanced_accuracy": round(float(base_row["balanced_accuracy_mean"]), 4),
                "brier_score": np.nan,
            },
            {
                "stage": "Optimized 5-Fold CV (t=0.50)",
                "n_samples": 5634,
                "roc_auc": round(float(opt_row["roc_auc_mean"]), 4),
                "pr_auc": round(float(opt_row["pr_auc_mean"]), 4),
                "accuracy": round(float(opt_row["accuracy_mean"]), 4),
                "precision": round(float(opt_row["precision_mean"]), 4),
                "recall": round(float(opt_row["recall_mean"]), 4),
                "f1": round(float(opt_row["f1_mean"]), 4),
                "balanced_accuracy": round(float(opt_row["balanced_accuracy_mean"]), 4),
                "brier_score": np.nan,
            },
            {
                "stage": "Nested 5x5 CV Uncalibrated (t=0.50)",
                "n_samples": 5634,
                "roc_auc": round(float(nest_row["roc_auc_mean"]), 4),
                "pr_auc": round(float(nest_row["pr_auc_mean"]), 4),
                "accuracy": round(float(nest_row["accuracy_mean"]), 4),
                "precision": round(float(nest_row["precision_mean"]), 4),
                "recall": round(float(nest_row["recall_mean"]), 4),
                "f1": round(float(nest_row["f1_mean"]), 4),
                "balanced_accuracy": round(float(nest_row["balanced_accuracy_mean"]), 4),
                "brier_score": round(float(nest_row["brier_score_mean"]), 5),
            },
            {
                "stage": f"Nested OOF Calibrated ({sel_cal_method}, t=0.50)",
                "n_samples": 5634,
                "roc_auc": round(float(oof_sel_cal["roc_auc"]), 4),
                "pr_auc": round(float(oof_sel_cal["pr_auc"]), 4),
                "accuracy": round(float(oof_t50["accuracy"]), 4),
                "precision": round(float(oof_t50["precision"]), 4),
                "recall": round(float(oof_t50["recall"]), 4),
                "f1": round(float(oof_t50["f1"]), 4),
                "balanced_accuracy": round(float(oof_t50["balanced_accuracy"]), 4),
                "brier_score": round(float(oof_sel_cal["brier_score"]), 5),
            },
            {
                "stage": f"Nested OOF Calibrated ({sel_cal_method}, t=0.31)",
                "n_samples": 5634,
                "roc_auc": round(float(oof_sel_cal["roc_auc"]), 4),
                "pr_auc": round(float(oof_sel_cal["pr_auc"]), 4),
                "accuracy": round(float(oof_t31["accuracy"]), 4),
                "precision": round(float(oof_t31["precision"]), 4),
                "recall": round(float(oof_t31["recall"]), 4),
                "f1": round(float(oof_t31["f1"]), 4),
                "balanced_accuracy": round(float(oof_t31["balanced_accuracy"]), 4),
                "brier_score": round(float(oof_sel_cal["brier_score"]), 5),
            },
            {
                "stage": f"Final Unseen Test ({sel_cal_method}, t=0.50)",
                "n_samples": 1409,
                "roc_auc": round(float(test_t50["roc_auc"]), 4),
                "pr_auc": round(float(test_t50["pr_auc"]), 4),
                "accuracy": round(float(test_t50["accuracy"]), 4),
                "precision": round(float(test_t50["precision"]), 4),
                "recall": round(float(test_t50["recall"]), 4),
                "f1": round(float(test_t50["f1"]), 4),
                "balanced_accuracy": round(float(test_t50["balanced_accuracy"]), 4),
                "brier_score": round(float(test_t50["brier_score"]), 5),
            },
            {
                "stage": f"Final Unseen Test ({sel_cal_method}, t=0.31)",
                "n_samples": 1409,
                "roc_auc": round(float(test_t31["roc_auc"]), 4),
                "pr_auc": round(float(test_t31["pr_auc"]), 4),
                "accuracy": round(float(test_t31["accuracy"]), 4),
                "precision": round(float(test_t31["precision"]), 4),
                "recall": round(float(test_t31["recall"]), 4),
                "f1": round(float(test_t31["f1"]), 4),
                "balanced_accuracy": round(float(test_t31["balanced_accuracy"]), 4),
                "brier_score": round(float(test_t31["brier_score"]), 5),
            },
        ]
    )

    ci_df = stratified_bootstrap_ci(
        y_true=y_test,
        y_prob=y_prob,
        thresholds=thresholds,
        n_bootstrap=int(final_cfg["bootstrap_iterations"]),
        confidence_level=float(final_cfg["confidence_level"]),
        random_state=int(final_cfg["random_state"]),
        n_bins=n_bins,
    )

    outputs = final_cfg["outputs"]
    metrics_path = results_dir / outputs["metrics_csv"]
    pred_path = results_dir / outputs["predictions_csv"]
    cm_path = results_dir / outputs["confusion_matrices_csv"]
    cal_path = results_dir / outputs["calibration_csv"]
    gen_path = results_dir / outputs["generalization_csv"]
    ci_path = results_dir / outputs["confidence_intervals_csv"]
    summary_path = results_dir / outputs["summary_json"]

    metrics_df.to_csv(metrics_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    cm_df.to_csv(cm_path, index=False)
    calibration_comp_df.to_csv(cal_path, index=False)
    generalization_df.to_csv(gen_path, index=False)
    ci_df.to_csv(ci_path, index=False)

    model_sha256_after = compute_file_sha256(selected_model_path)
    raw_sha256_after = compute_file_sha256(raw_path)
    if model_sha256_before != model_sha256_after or raw_sha256_before != raw_sha256_after:
        raise RuntimeError("Model artifact or raw dataset checksum changed during evaluation!")

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": sel_name,
        "calibration_method": sel_cal_method,
        "selected_model_path": str(selected_model_path.relative_to(root)),
        "selected_model_sha256": model_sha256_after,
        "raw_dataset_sha256": raw_sha256_after,
        "test_set_size": int(len(split.X_test)),
        "test_positive_count": int(y_test.sum()),
        "test_negative_count": int((y_test == 0).sum()),
        "thresholds_evaluated": thresholds,
        "bootstrap_iterations": int(final_cfg["bootstrap_iterations"]),
        "confidence_level": float(final_cfg["confidence_level"]),
        "probability_metrics": {k: round(float(v), 5) for k, v in prob_metrics.items()},
        "calibration_bin_stats": cal_details["bin_stats"],
        "metrics_by_threshold": threshold_rows,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    return {
        "metrics_df": metrics_df,
        "pred_df": pred_df,
        "cm_df": cm_df,
        "calibration_comp_df": calibration_comp_df,
        "generalization_df": generalization_df,
        "ci_df": ci_df,
        "summary": summary_payload,
        "y_test": y_test,
        "y_prob": y_prob,
        "paths": {
            "metrics": metrics_path,
            "predictions": pred_path,
            "confusion_matrices": cm_path,
            "calibration": cal_path,
            "generalization": gen_path,
            "confidence_intervals": ci_path,
            "summary_json": summary_path,
        },
    }
