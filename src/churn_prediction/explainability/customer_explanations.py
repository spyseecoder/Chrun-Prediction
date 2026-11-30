"""Customer-level churn explanation and retention intelligence analysis."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from churn_prediction.explainability.shap_analysis import (
    EnsembleShapResult,
    compute_ensemble_tree_shap,
)
from churn_prediction.models.experiment import prepare_untransformed_split
from churn_prediction.models.final_evaluation import compute_file_sha256
from churn_prediction.utils.config import (
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


def build_anonymized_customer_frame(
    X_test: pd.DataFrame,
    test_ids: pd.Series,
    predictions_df: pd.DataFrame,
    id_column: str,
    threshold: float,
    risk_tiers: dict[str, float],
    id_prefix: str = "CUST_",
) -> pd.DataFrame:
    """Join test features with existing predictions and assign anonymized customer IDs."""
    if len(X_test) != len(predictions_df):
        raise ValueError("Row count mismatch between X_test and test_predictions.csv.")

    base = X_test.copy().reset_index(drop=True)
    base[id_column] = test_ids.to_numpy()
    merged = base.merge(predictions_df, on=id_column, how="inner", validate="one_to_one")
    if len(merged) != len(predictions_df):
        raise ValueError("One-to-one alignment failed between X_test and test_predictions.csv.")

    # Assign deterministic anonymized IDs and drop raw customerID from analytical outputs
    merged.insert(0, "anon_customer_id", [f"{id_prefix}{i:04d}" for i in range(1, len(merged) + 1)])
    merged = merged.drop(columns=[id_column])

    high_min = float(risk_tiers["high_min"])
    mod_min = float(risk_tiers["moderate_min"])

    def _tier(p: float) -> str:
        if p >= high_min:
            return "high_risk"
        if p >= mod_min:
            return "moderate_risk"
        return "low_risk"

    pred_col = f"pred_t_{threshold:.2f}"
    if pred_col not in merged.columns:
        raise KeyError(f"Expected prediction column '{pred_col}' in test_predictions.csv.")

    merged["risk_tier"] = merged["predicted_probability"].apply(_tier)
    conditions = [
        (merged["actual_churn"] == 1) & (merged[pred_col] == 1),
        (merged["actual_churn"] == 0) & (merged[pred_col] == 1),
        (merged["actual_churn"] == 0) & (merged[pred_col] == 0),
        (merged["actual_churn"] == 1) & (merged[pred_col] == 0),
    ]
    merged["outcome_group"] = np.select(conditions, ["TP", "FP", "TN", "FN"], default="UNKNOWN")
    return merged


def summarize_customer_cohorts(customer_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize counts, actual churn rate, and probability stats by risk tier and outcome."""
    rows: list[dict[str, Any]] = []
    n_total = len(customer_df)

    for group_col, order in [
        ("risk_tier", ["high_risk", "moderate_risk", "low_risk"]),
        ("outcome_group", ["TP", "FP", "TN", "FN"]),
    ]:
        for name in order:
            sub = customer_df[customer_df[group_col] == name]
            rows.append(
                {
                    "grouping": group_col,
                    "cohort": name,
                    "count": int(len(sub)),
                    "share_pct": round(len(sub) / n_total * 100.0, 2),
                    "actual_churn_count": int(sub["actual_churn"].sum()),
                    "actual_churn_rate_pct": round(float(sub["actual_churn"].mean() * 100.0), 2) if len(sub) else 0.0,
                    "mean_pred_prob": round(float(sub["predicted_probability"].mean()), 4) if len(sub) else 0.0,
                    "median_tenure": round(float(sub["tenure"].median()), 1) if len(sub) else 0.0,
                    "median_monthly_charges": round(float(sub["MonthlyCharges"].median()), 2) if len(sub) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def analyze_retention_segments(
    customer_df: pd.DataFrame,
    shap_result: EnsembleShapResult,
    threshold: float,
) -> pd.DataFrame:
    """Compute segment counts, predicted vs actual churn rates, and mean SHAP for retention patterns."""
    pred_col = f"pred_t_{threshold:.2f}"
    agg_df = pd.DataFrame(
        shap_result.aggregated_shap_values,
        columns=shap_result.original_feature_names,
    )
    working = customer_df.copy()
    working["tenure_band"] = pd.cut(
        working["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"],
    ).astype(str)
    working["monthly_charges_tier"] = pd.qcut(
        working["MonthlyCharges"],
        q=3,
        labels=["Low (<~45)", "Medium (~45-83)", "High (>~83)"],
    ).astype(str)

    segments: list[tuple[str, pd.Series, str]] = [
        ("Contract: Month-to-month", working["Contract"] == "Month-to-month", "Contract"),
        ("Contract: One year", working["Contract"] == "One year", "Contract"),
        ("Contract: Two year", working["Contract"] == "Two year", "Contract"),
        ("Tenure: 0-12 months", working["tenure"] <= 12, "tenure"),
        ("Tenure: 13-24 months", (working["tenure"] > 12) & (working["tenure"] <= 24), "tenure"),
        ("Tenure: 25-72 months", working["tenure"] > 24, "tenure"),
        ("Internet: Fiber optic", working["InternetService"] == "Fiber optic", "InternetService"),
        ("Internet: DSL", working["InternetService"] == "DSL", "InternetService"),
        ("OnlineSecurity: No", working["OnlineSecurity"] == "No", "OnlineSecurity"),
        ("OnlineSecurity: Yes", working["OnlineSecurity"] == "Yes", "OnlineSecurity"),
        ("TechSupport: No", working["TechSupport"] == "No", "TechSupport"),
        ("TechSupport: Yes", working["TechSupport"] == "Yes", "TechSupport"),
        ("Payment: Electronic check", working["PaymentMethod"] == "Electronic check", "PaymentMethod"),
        ("Payment: Automatic (Bank/Card)", working["PaymentMethod"].str.contains("automatic", case=False), "PaymentMethod"),
        ("MonthlyCharges: Top Tercile (>= 83.4)", working["MonthlyCharges"] >= working["MonthlyCharges"].quantile(2 / 3), "MonthlyCharges"),
        (
            "Composite: Month-to-month + Fiber optic",
            (working["Contract"] == "Month-to-month") & (working["InternetService"] == "Fiber optic"),
            "Contract",
        ),
        (
            "Composite: Month-to-month + Tenure <= 12 mo",
            (working["Contract"] == "Month-to-month") & (working["tenure"] <= 12),
            "tenure",
        ),
        (
            "Composite: Fiber optic + No OnlineSecurity + No TechSupport",
            (working["InternetService"] == "Fiber optic")
            & (working["OnlineSecurity"] == "No")
            & (working["TechSupport"] == "No"),
            "OnlineSecurity",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, mask, shap_col in segments:
        sub = working[mask]
        rows.append(
            {
                "segment": label,
                "customer_count": int(len(sub)),
                "predicted_churn_count": int(sub[pred_col].sum()),
                "predicted_churn_rate_pct": round(float(sub[pred_col].mean() * 100.0), 2),
                "actual_churn_count": int(sub["actual_churn"].sum()),
                "actual_churn_rate_pct": round(float(sub["actual_churn"].mean() * 100.0), 2),
                "mean_pred_prob": round(float(sub["predicted_probability"].mean()), 4),
                "key_shap_feature": shap_col,
                "mean_feature_shap_log_odds": round(float(agg_df.loc[mask.values, shap_col].mean()), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("predicted_churn_rate_pct", ascending=False).reset_index(drop=True)


def select_representative_customers(
    customer_df: pd.DataFrame,
    shap_result: EnsembleShapResult,
    top_k_drivers: int = 8,
) -> pd.DataFrame:
    """Select 6 representative anonymized test customers and extract top SHAP drivers."""
    picks: list[tuple[str, pd.DataFrame]] = [
        (
            "High-Confidence TP (Correct High Risk)",
            customer_df[(customer_df["outcome_group"] == "TP") & (customer_df["risk_tier"] == "high_risk")]
            .sort_values("predicted_probability", ascending=False),
        ),
        (
            "Moderate-Risk TP (Caught by t=0.31)",
            customer_df[(customer_df["outcome_group"] == "TP") & (customer_df["risk_tier"] == "moderate_risk")]
            .sort_values("predicted_probability", ascending=False),
        ),
        (
            "High-Risk FP (Incorrectly Flagged Retained)",
            customer_df[customer_df["outcome_group"] == "FP"]
            .sort_values("predicted_probability", ascending=False),
        ),
        (
            "Missed Churner FN (Below t=0.31)",
            customer_df[customer_df["outcome_group"] == "FN"]
            .sort_values("predicted_probability", ascending=True),
        ),
        (
            "Low-Risk TN (Confident Retained)",
            customer_df[(customer_df["outcome_group"] == "TN") & (customer_df["risk_tier"] == "low_risk")]
            .sort_values("predicted_probability", ascending=True),
        ),
        (
            "Borderline Low-Risk TN (Near t=0.31)",
            customer_df[customer_df["outcome_group"] == "TN"]
            .sort_values("predicted_probability", ascending=False),
        ),
    ]

    rows: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    for label, candidates in picks:
        chosen_idx = None
        for idx in candidates.index:
            if idx not in used_indices:
                chosen_idx = int(idx)
                used_indices.add(chosen_idx)
                break
        if chosen_idx is None:
            continue

        cust = customer_df.loc[chosen_idx]
        sv_agg = shap_result.aggregated_shap_values[chosen_idx]
        order = np.argsort(np.abs(sv_agg))[::-1][:top_k_drivers]
        drivers = [
            {
                "feature": shap_result.original_feature_names[j],
                "value": str(cust[shap_result.original_feature_names[j]]),
                "shap_log_odds": round(float(sv_agg[j]), 4),
            }
            for j in order
        ]

        rows.append(
            {
                "profile_label": label,
                "row_index": chosen_idx,
                "anon_customer_id": cust["anon_customer_id"],
                "actual_churn": int(cust["actual_churn"]),
                "predicted_probability": round(float(cust["predicted_probability"]), 4),
                "risk_tier": cust["risk_tier"],
                "outcome_group": cust["outcome_group"],
                "Contract": cust["Contract"],
                "tenure": int(cust["tenure"]),
                "InternetService": cust["InternetService"],
                "MonthlyCharges": round(float(cust["MonthlyCharges"]), 2),
                "OnlineSecurity": cust["OnlineSecurity"],
                "TechSupport": cust["TechSupport"],
                "PaymentMethod": cust["PaymentMethod"],
                "raw_xgb_base_log_odds": round(shap_result.expected_base_value, 4),
                "raw_xgb_total_log_odds": round(float(shap_result.expected_base_value + sv_agg.sum()), 4),
                "top_drivers_json": json.dumps(drivers),
            }
        )

    return pd.DataFrame(rows)


def run_explainability_workflow(project_root: Path | None = None) -> dict[str, Any]:
    """Run read-only SHAP explainability, customer analysis, and retention segmentation."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    thresh_cfg = model_cfg["threshold_optimization"]
    final_cfg = model_cfg["final_evaluation"]
    exp_cfg = model_cfg["explainability"]

    models_dir = resolve_project_path(paths_cfg["models_dir"], root)
    eval_dir = resolve_project_path(paths_cfg["evaluation_dir"], root)
    raw_path = resolve_project_path(paths_cfg["data_raw"], root) / data_cfg["raw_filename"]
    selected_model_path = models_dir / thresh_cfg["outputs"]["selected_model_filename"]
    pred_path = eval_dir / final_cfg["results_subdir"] / final_cfg["outputs"]["predictions_csv"]

    model_sha_before = compute_file_sha256(selected_model_path)
    raw_sha_before = compute_file_sha256(raw_path)

    split = prepare_untransformed_split(cfg, model_cfg, root)
    model = joblib.load(selected_model_path)
    predictions_df = pd.read_csv(pred_path)

    shap_result = compute_ensemble_tree_shap(
        calibrated_model=model,
        X_raw=split.X_test,
        id_column=data_cfg["id_column"],
    )

    customer_df = build_anonymized_customer_frame(
        X_test=split.X_test,
        test_ids=split.test_ids,
        predictions_df=predictions_df,
        id_column=data_cfg["id_column"],
        threshold=float(exp_cfg["decision_threshold"]),
        risk_tiers=exp_cfg["risk_tiers"],
        id_prefix=str(exp_cfg["anonymized_id_prefix"]),
    )
    cohort_df = summarize_customer_cohorts(customer_df)
    retention_df = analyze_retention_segments(
        customer_df=customer_df,
        shap_result=shap_result,
        threshold=float(exp_cfg["decision_threshold"]),
    )
    rep_df = select_representative_customers(
        customer_df=customer_df,
        shap_result=shap_result,
        top_k_drivers=int(exp_cfg["top_customer_drivers"]),
    )

    out_dir = eval_dir / exp_cfg["results_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = exp_cfg["outputs"]

    enc_imp_path = out_dir / outputs["global_encoded_csv"]
    agg_imp_path = out_dir / outputs["global_aggregated_csv"]
    cohort_path = out_dir / outputs["cohort_summary_csv"]
    retention_path = out_dir / outputs["retention_segments_csv"]
    rep_path = out_dir / outputs["representative_customers_csv"]
    summary_json_path = out_dir / outputs["explainability_summary_json"]

    shap_result.global_encoded_importance.to_csv(enc_imp_path, index=False)
    shap_result.global_aggregated_importance.to_csv(agg_imp_path, index=False)
    cohort_df.to_csv(cohort_path, index=False)
    retention_df.to_csv(retention_path, index=False)
    rep_df.to_csv(rep_path, index=False)

    model_sha_after = compute_file_sha256(selected_model_path)
    raw_sha_after = compute_file_sha256(raw_path)
    if model_sha_before != model_sha_after or raw_sha_before != raw_sha_after:
        raise RuntimeError("Selected model or raw dataset checksum changed during explainability.")

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_sha256": model_sha_after,
        "raw_dataset_sha256": raw_sha_after,
        "test_records_explained": int(len(customer_df)),
        "encoded_feature_count": len(shap_result.encoded_feature_names),
        "original_feature_count": len(shap_result.original_feature_names),
        "ensemble_base_log_odds": round(shap_result.expected_base_value, 6),
        "max_shap_additivity_error": float(shap_result.max_additivity_error),
        "decision_threshold": float(exp_cfg["decision_threshold"]),
        "calibration_note": (
            "SHAP TreeExplainer explains the raw log-odds output of the 5-fold XGBClassifier ensemble "
            "prior to isotonic probability calibration; values are not direct calibrated probability deltas."
        ),
        "top_10_aggregated_features": shap_result.global_aggregated_importance.head(10).to_dict(orient="records"),
    }
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    return {
        "shap_result": shap_result,
        "customer_df": customer_df,
        "cohort_df": cohort_df,
        "retention_df": retention_df,
        "rep_df": rep_df,
        "summary": summary_payload,
        "paths": {
            "global_encoded": enc_imp_path,
            "global_aggregated": agg_imp_path,
            "cohort_summary": cohort_path,
            "retention_segments": retention_path,
            "representative_customers": rep_path,
            "summary_json": summary_json_path,
        },
    }
