"""Nested cross-validation, OOF threshold optimization, cost sensitivity, and model selection."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from churn_prediction.data.preprocessing import FeatureGroups, identify_feature_types
from churn_prediction.models.baseline import ModelSpec, build_model_pipeline
from churn_prediction.models.calibration import (
    build_calibrated_estimator,
    compare_oof_calibration,
)
from churn_prediction.models.evaluate import (
    METRIC_NAMES,
    compute_classification_metrics,
    extract_positive_scores,
)
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.models.tuning import (
    TuningSpec,
    _extract_classifier_params,
    load_tuning_specs,
    run_single_randomized_search,
)
from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


def generate_threshold_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Generate rounded classification thresholds inclusive of start and stop."""
    count = int(round((stop - start) / step)) + 1
    return np.round(np.linspace(start, stop, count), 2)


def compute_threshold_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
) -> dict[str, float | int]:
    """Compute full confusion-matrix and classification metrics at a specific threshold."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_pred = (y_p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / (tp + tn + fp + fn))
    balanced_accuracy = float((recall + specificity) / 2.0)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "fpr": fpr,
        "fnr": fnr,
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Evaluate classification metrics across all candidate thresholds."""
    rows = [compute_threshold_metrics(y_true, y_prob, float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def evaluate_cost_scenarios(
    sweep_df: pd.DataFrame,
    cost_scenarios: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate normalized hypothetical business cost curves across thresholds."""
    rows: list[dict[str, Any]] = []
    for scenario_name, cfg in cost_scenarios.items():
        fp_cost = float(cfg["fp_cost"])
        fn_cost = float(cfg["fn_cost"])
        tp_cost = float(cfg.get("tp_cost", 0.0))
        desc = str(cfg.get("description", ""))

        for _, r in sweep_df.iterrows():
            total_n = int(r["tp"] + r["fp"] + r["tn"] + r["fn"])
            total_cost = r["fp"] * fp_cost + r["fn"] * fn_cost + r["tp"] * tp_cost
            rows.append(
                {
                    "model_name": r["model_name"],
                    "scenario": scenario_name,
                    "description": desc,
                    "fp_cost": fp_cost,
                    "fn_cost": fn_cost,
                    "tp_cost": tp_cost,
                    "threshold": float(r["threshold"]),
                    "normalized_cost_per_customer": round(float(total_cost / total_n), 5),
                    "precision": round(float(r["precision"]), 4),
                    "recall": round(float(r["recall"]), 4),
                    "f1": round(float(r["f1"]), 4),
                    "balanced_accuracy": round(float(r["balanced_accuracy"]), 4),
                }
            )
    return pd.DataFrame(rows)


def summarize_optimal_thresholds(
    sweep_df: pd.DataFrame,
    default_threshold: float = 0.50,
) -> pd.DataFrame:
    """Extract best-performing thresholds per model under each criterion vs default 0.50."""
    rows: list[dict[str, Any]] = []
    criteria = [
        ("default_0.50", None),
        ("max_f1", "f1"),
        ("max_balanced_accuracy", "balanced_accuracy"),
        ("max_youden_j", "youden_j"),
    ]

    for model_name, grp in sweep_df.groupby("model_name", sort=False):
        working = grp.copy()
        working["youden_j"] = working["recall"] - working["fpr"]

        for crit_name, col in criteria:
            if col is None:
                match = working[working["threshold"] == round(default_threshold, 2)]
                chosen = match.iloc[0]
            else:
                best_idx = working[col].idxmax()
                chosen = working.loc[best_idx]

            rows.append(
                {
                    "model_name": model_name,
                    "criterion": crit_name,
                    "threshold": float(chosen["threshold"]),
                    "accuracy": round(float(chosen["accuracy"]), 4),
                    "precision": round(float(chosen["precision"]), 4),
                    "recall": round(float(chosen["recall"]), 4),
                    "f1": round(float(chosen["f1"]), 4),
                    "specificity": round(float(chosen["specificity"]), 4),
                    "balanced_accuracy": round(float(chosen["balanced_accuracy"]), 4),
                    "fpr": round(float(chosen["fpr"]), 4),
                    "fnr": round(float(chosen["fnr"]), 4),
                    "tp": int(chosen["tp"]),
                    "fp": int(chosen["fp"]),
                    "tn": int(chosen["tn"]),
                    "fn": int(chosen["fn"]),
                }
            )

    return pd.DataFrame(rows)


def run_nested_cv_oof(
    tuning_specs: list[TuningSpec],
    feature_groups: FeatureGroups,
    preprocessing_cfg: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_ids: pd.Series,
    id_column: str,
    outer_cv_folds: int,
    inner_cv_folds: int,
    cv_shuffle: bool,
    random_state: int,
    n_iter: int,
    scoring: str,
    n_jobs: int,
    calibration_methods: list[str],
    calibration_cv_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run nested stratified CV and collect OOF probabilities (uncalibrated & calibrated)."""
    outer_cv = StratifiedKFold(
        n_splits=outer_cv_folds,
        shuffle=cv_shuffle,
        random_state=random_state if cv_shuffle else None,
    )

    outer_fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []

    for spec in tuning_specs:
        for outer_fold, (train_idx, val_idx) in enumerate(outer_cv.split(X_train, y_train), start=1):
            X_out_train = X_train.iloc[train_idx]
            y_out_train = y_train.iloc[train_idx]
            X_out_val = X_train.iloc[val_idx]
            y_out_val = y_train.iloc[val_idx]
            val_ids = train_ids.iloc[val_idx]

            search, search_duration = run_single_randomized_search(
                tuning_spec=spec,
                feature_groups=feature_groups,
                preprocessing_cfg=preprocessing_cfg,
                X_train=X_out_train,
                y_train=y_out_train,
                cv_folds=inner_cv_folds,
                cv_shuffle=cv_shuffle,
                random_state=random_state + outer_fold,
                n_iter=n_iter,
                scoring=scoring,
                n_jobs=n_jobs,
            )

            best_estimator = search.best_estimator_
            y_pred_default = best_estimator.predict(X_out_val)
            y_prob_uncal = extract_positive_scores(best_estimator, X_out_val)

            fold_metrics = compute_classification_metrics(y_out_val, y_pred_default, y_prob_uncal)
            brier_uncal = float(brier_score_loss(y_out_val, y_prob_uncal))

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

            calibrated_probs: dict[str, np.ndarray] = {}
            for method in calibration_methods:
                unfitted_best = build_model_pipeline(
                    spec=best_spec,
                    feature_groups=feature_groups,
                    preprocessing_cfg=preprocessing_cfg,
                )
                cal_clf = build_calibrated_estimator(
                    unfitted_pipeline=unfitted_best,
                    method=method,
                    cv_folds=calibration_cv_folds,
                    random_state=random_state,
                    n_jobs=n_jobs,
                )
                cal_clf.fit(X_out_train, y_out_train)
                calibrated_probs[method] = cal_clf.predict_proba(X_out_val)[:, 1]

            outer_fold_rows.append(
                {
                    "model_name": spec.name,
                    "outer_fold": outer_fold,
                    "train_size": int(len(train_idx)),
                    "val_size": int(len(val_idx)),
                    "inner_best_pr_auc": round(float(search.best_score_), 5),
                    "search_duration_sec": search_duration,
                    "brier_score": round(brier_uncal, 5),
                    "best_params_json": json.dumps(best_clf_params, sort_keys=True),
                    **fold_metrics,
                }
            )

            for idx_pos in range(len(val_idx)):
                rec: dict[str, Any] = {
                    id_column: val_ids.iloc[idx_pos],
                    "actual_churn": int(y_out_val.iloc[idx_pos]),
                    "model_name": spec.name,
                    "outer_fold": outer_fold,
                    "prob_uncalibrated": float(y_prob_uncal[idx_pos]),
                }
                for method in calibration_methods:
                    rec[f"prob_{method}"] = float(calibrated_probs[method][idx_pos])
                oof_rows.append(rec)

    outer_folds_df = pd.DataFrame(outer_fold_rows)
    oof_df = pd.DataFrame(oof_rows)

    summary_rows: list[dict[str, Any]] = []
    for model_name, grp in outer_folds_df.groupby("model_name", sort=False):
        row: dict[str, Any] = {"model_name": model_name}
        for metric in (*METRIC_NAMES, "brier_score"):
            row[f"{metric}_mean"] = round(float(grp[metric].mean()), 4)
            row[f"{metric}_std"] = round(float(grp[metric].std(ddof=1)), 4)
        row["total_nested_search_sec"] = round(float(grp["search_duration_sec"].sum()), 2)
        summary_rows.append(row)

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values("pr_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    return outer_folds_df, summary_df, oof_df


def run_threshold_and_selection_workflow(project_root: Path | None = None) -> dict[str, Any]:
    """Execute nested CV, OOF threshold sweep, cost sensitivity, calibration, and model selection."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    data_cfg = cfg["data"]
    prep_cfg = cfg["preprocessing"]
    paths_cfg = cfg["paths"]
    tuning_cfg = model_cfg["tuning"]
    thresh_cfg = model_cfg["threshold_optimization"]

    split = prepare_untransformed_split(cfg, model_cfg, root)
    feature_groups = identify_feature_types(
        split.X_train,
        excluded_columns=(data_cfg["id_column"], data_cfg["target_column"]),
    )

    candidate_names = set(thresh_cfg["candidate_models"])
    all_specs = load_tuning_specs(model_cfg)
    candidate_specs = [s for s in all_specs if s.name in candidate_names]

    outer_folds_df, nested_summary_df, oof_df = run_nested_cv_oof(
        tuning_specs=candidate_specs,
        feature_groups=feature_groups,
        preprocessing_cfg=prep_cfg,
        X_train=split.X_train,
        y_train=split.y_train,
        train_ids=split.train_ids,
        id_column=data_cfg["id_column"],
        outer_cv_folds=int(thresh_cfg["outer_cv_folds"]),
        inner_cv_folds=int(thresh_cfg["inner_cv_folds"]),
        cv_shuffle=bool(thresh_cfg["cv_shuffle"]),
        random_state=int(thresh_cfg["random_state"]),
        n_iter=int(tuning_cfg["n_iter"]),
        scoring=str(tuning_cfg["scoring"]),
        n_jobs=int(tuning_cfg["n_jobs"]),
        calibration_methods=list(thresh_cfg["calibration"]["methods"]),
        calibration_cv_folds=int(thresh_cfg["calibration"]["cv_folds"]),
    )

    grid_cfg = thresh_cfg["threshold_grid"]
    thresholds = generate_threshold_grid(
        start=float(grid_cfg["start"]),
        stop=float(grid_cfg["stop"]),
        step=float(grid_cfg["step"]),
    )

    cal_df = compare_oof_calibration(
        oof_df=oof_df,
        methods=list(thresh_cfg["calibration"]["methods"]),
        n_bins=int(thresh_cfg["calibration"]["n_bins"]),
    )

    sweep_frames: list[pd.DataFrame] = []
    for model_name, grp in oof_df.groupby("model_name", sort=False):
        df_sweep = evaluate_threshold_sweep(
            y_true=grp["actual_churn"],
            y_prob=grp["prob_uncalibrated"],
            thresholds=thresholds,
        )
        df_sweep.insert(0, "probability_type", "uncalibrated")
        df_sweep.insert(0, "model_name", model_name)
        sweep_frames.append(df_sweep)

    # Select winning model using Nested CV PR-AUC (primary) with multi-criteria recording
    selected_model_name = str(nested_summary_df.iloc[0]["model_name"])
    sel_cal = cal_df[cal_df["model_name"] == selected_model_name].set_index("calibration_method")
    uncal_brier = float(sel_cal.loc["uncalibrated", "brier_score"])
    sigmoid_brier = float(sel_cal.loc["sigmoid", "brier_score"])
    isotonic_brier = float(sel_cal.loc["isotonic", "brier_score"])
    best_cal_method = str(sel_cal["brier_score"].idxmin())

    if best_cal_method != "uncalibrated":
        sel_grp = oof_df[oof_df["model_name"] == selected_model_name]
        cal_sweep = evaluate_threshold_sweep(
            y_true=sel_grp["actual_churn"],
            y_prob=sel_grp[f"prob_{best_cal_method}"],
            thresholds=thresholds,
        )
        cal_sweep.insert(0, "probability_type", f"calibrated_{best_cal_method}")
        cal_sweep.insert(0, "model_name", selected_model_name)
        sweep_frames.append(cal_sweep)

    sweep_df = pd.concat(sweep_frames, ignore_index=True)

    opt_frames: list[pd.DataFrame] = []
    cost_frames: list[pd.DataFrame] = []
    for prob_type, pgrp in sweep_df.groupby("probability_type", sort=False):
        opt_part = summarize_optimal_thresholds(
            sweep_df=pgrp,
            default_threshold=float(thresh_cfg["default_threshold"]),
        )
        opt_part.insert(1, "probability_type", prob_type)
        opt_frames.append(opt_part)

        cost_part = evaluate_cost_scenarios(
            sweep_df=pgrp,
            cost_scenarios=thresh_cfg["hypothetical_cost_scenarios"],
        )
        cost_part.insert(1, "probability_type", prob_type)
        cost_frames.append(cost_part)

    optimal_thresh_df = pd.concat(opt_frames, ignore_index=True)
    cost_df = pd.concat(cost_frames, ignore_index=True)

    target_prob_type = (
        f"calibrated_{best_cal_method}" if best_cal_method != "uncalibrated" else "uncalibrated"
    )
    selected_opt_f1_row = optimal_thresh_df[
        (optimal_thresh_df["model_name"] == selected_model_name)
        & (optimal_thresh_df["probability_type"] == target_prob_type)
        & (optimal_thresh_df["criterion"] == "max_f1")
    ].iloc[0]

    # Persist selected model configuration and refitted pipeline on full X_train (never overwriting optimized_*)
    models_dir = resolve_project_path(paths_cfg["models_dir"], root)
    eval_dir = resolve_project_path(paths_cfg["evaluation_dir"], root)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    optimized_exp_path = eval_dir / tuning_cfg["optimized_json"]
    with optimized_exp_path.open("r", encoding="utf-8") as handle:
        opt_experiments = json.load(handle)["experiments"]
    selected_cfg = next(e for e in opt_experiments if e["model_name"] == selected_model_name)
    selected_spec = ModelSpec(
        name=selected_model_name,
        class_name=selected_cfg["class_name"],
        category=selected_cfg["category"],
        scale_numerical=bool(
            next(s for s in candidate_specs if s.name == selected_model_name).base_spec.scale_numerical
        ),
        params=selected_cfg["best_classifier_config"],
    )

    base_selected_pipeline = build_model_pipeline(
        spec=selected_spec,
        feature_groups=feature_groups,
        preprocessing_cfg=prep_cfg,
    )
    if best_cal_method in {"sigmoid", "isotonic"}:
        final_estimator = build_calibrated_estimator(
            unfitted_pipeline=base_selected_pipeline,
            method=best_cal_method,
            cv_folds=int(thresh_cfg["calibration"]["cv_folds"]),
            random_state=int(thresh_cfg["random_state"]),
            n_jobs=int(tuning_cfg["n_jobs"]),
        )
    else:
        final_estimator = base_selected_pipeline

    fit_start = perf_counter()
    final_estimator.fit(split.X_train, split.y_train)
    final_fit_duration = round(float(perf_counter() - fit_start), 4)

    outputs_cfg = thresh_cfg["outputs"]
    selected_model_path = models_dir / outputs_cfg["selected_model_filename"]
    selected_config_path = models_dir / outputs_cfg["selected_config_filename"]
    joblib.dump(final_estimator, selected_model_path)

    selection_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_set_evaluated": False,
        "train_shape": list(split.X_train.shape),
        "held_out_test_shape": list(split.X_test.shape),
        "selected_model": selected_model_name,
        "selected_calibration_method": best_cal_method,
        "brier_scores": {
            "uncalibrated": uncal_brier,
            "sigmoid": sigmoid_brier,
            "isotonic": isotonic_brier,
        },
        "recommended_f1_threshold": float(selected_opt_f1_row["threshold"]),
        "default_threshold": float(thresh_cfg["default_threshold"]),
        "classifier_config": selected_cfg["best_classifier_config"],
        "final_train_fit_duration_sec": final_fit_duration,
        "nested_cv_ranking": nested_summary_df.to_dict(orient="records"),
    }

    with selected_config_path.open("w", encoding="utf-8") as handle:
        json.dump(selection_summary, handle, indent=2)

    nested_folds_path = eval_dir / outputs_cfg["nested_cv_folds_csv"]
    nested_summary_path = eval_dir / outputs_cfg["nested_cv_summary_csv"]
    oof_path = eval_dir / outputs_cfg["oof_predictions_csv"]
    sweep_path = eval_dir / outputs_cfg["threshold_sweep_csv"]
    opt_thresh_path = eval_dir / outputs_cfg["optimal_thresholds_csv"]
    cost_path = eval_dir / outputs_cfg["cost_sensitivity_csv"]
    cal_path = eval_dir / outputs_cfg["calibration_csv"]
    selection_json_path = eval_dir / outputs_cfg["selection_json"]

    outer_folds_df.to_csv(nested_folds_path, index=False)
    nested_summary_df.to_csv(nested_summary_path, index=False)
    oof_df.to_csv(oof_path, index=False)
    sweep_df.to_csv(sweep_path, index=False)
    optimal_thresh_df.to_csv(opt_thresh_path, index=False)
    cost_df.to_csv(cost_path, index=False)
    cal_df.to_csv(cal_path, index=False)
    with selection_json_path.open("w", encoding="utf-8") as handle:
        json.dump(selection_summary, handle, indent=2)

    return {
        "outer_folds_df": outer_folds_df,
        "nested_summary_df": nested_summary_df,
        "oof_df": oof_df,
        "sweep_df": sweep_df,
        "optimal_thresh_df": optimal_thresh_df,
        "cost_df": cost_df,
        "cal_df": cal_df,
        "selection_summary": selection_summary,
        "paths": {
            "nested_folds": nested_folds_path,
            "nested_summary": nested_summary_path,
            "oof": oof_path,
            "sweep": sweep_path,
            "optimal_thresholds": opt_thresh_path,
            "cost_sensitivity": cost_path,
            "calibration": cal_path,
            "selection_json": selection_json_path,
            "selected_model": selected_model_path,
            "selected_config": selected_config_path,
        },
    }
