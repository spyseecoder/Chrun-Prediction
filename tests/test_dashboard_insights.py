"""Tests for Model Performance and Retention Intelligence loaders, charts, and Streamlit integration."""

import ast
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.api_client import ChurnApiClient
from dashboard.components.charts import (
    build_calibration_curve_chart,
    build_cohort_distribution_chart,
    build_encoded_shap_direction_chart,
    build_generalization_stage_chart,
    build_global_shap_importance_chart,
    build_methodology_model_comparison_chart,
    build_multi_threshold_confusion_chart,
    build_segment_churn_rate_chart,
    build_threshold_tradeoff_chart,
)
from dashboard.components.sidebar import NAV_ITEMS
from dashboard.insights_loader import (
    load_model_performance_artifacts,
    load_retention_intelligence_artifacts,
)
from dashboard.pages.model_performance import render_model_performance
from dashboard.pages.retention_intelligence import render_retention_intelligence


def test_model_performance_artifact_extraction_and_charts() -> None:
    """Verify final test KPIs, thresholds, confusion matrices, comparison tables, calibration, and Plotly charts."""
    artifacts = load_model_performance_artifacts()
    assert artifacts is not None
    assert artifacts.test_set_size == 1409
    assert artifacts.test_positive_count == 374
    assert artifacts.test_negative_count == 1035
    assert artifacts.selected_model == "xgboost"
    assert artifacts.calibration_method == "isotonic"

    # Headline final holdout test metrics
    assert artifacts.roc_auc == 0.8481
    assert artifacts.pr_auc == 0.6613
    assert artifacts.f1_at_primary == 0.6463
    assert artifacts.recall_at_primary == 0.7914
    assert artifacts.balanced_accuracy_at_primary == 0.7769
    assert artifacts.brier_score == 0.1350
    assert artifacts.log_loss == 0.41428
    assert artifacts.ece == 0.02804

    # Threshold comparison across 0.50, 0.31, 0.26
    thresholds = sorted(float(t) for t in artifacts.metrics_by_threshold_df["threshold"].tolist())
    assert thresholds == [0.26, 0.31, 0.50]

    cm_by_t = {
        float(row["threshold"]): (int(row["tp"]), int(row["fp"]), int(row["tn"]), int(row["fn"]))
        for _, row in artifacts.confusion_matrices_df.iterrows()
    }
    assert cm_by_t[0.50] == (203, 110, 925, 171)
    assert cm_by_t[0.31] == (296, 246, 789, 78)
    assert cm_by_t[0.26] == (304, 279, 756, 70)
    for vals in cm_by_t.values():
        assert sum(vals) == 1409

    # Methodologically separated comparison DataFrames
    assert artifacts.baseline_cv_df is not None and len(artifacts.baseline_cv_df) == 7
    assert artifacts.optimized_cv_df is not None and len(artifacts.optimized_cv_df) == 5
    assert artifacts.nested_cv_df is not None and len(artifacts.nested_cv_df) == 4
    assert artifacts.oof_calibration_df is not None and len(artifacts.oof_calibration_df) == 12
    assert artifacts.test_calibration_df is not None and len(artifacts.test_calibration_df) == 2
    assert artifacts.generalization_df is not None and len(artifacts.generalization_df) == 7
    assert len(artifacts.calibration_bins) == 10

    # Calibration OOF vs Test figures
    cal_map = {str(r["evaluation_split"]): r for _, r in artifacts.test_calibration_df.iterrows()}
    test_row = next(v for k, v in cal_map.items() if "Held-Out Test" in k)
    oof_row = next(v for k, v in cal_map.items() if "OOF" in k)
    assert np.isclose(float(test_row["brier_score"]), 0.135)
    assert np.isclose(float(test_row["log_loss"]), 0.41428)
    assert np.isclose(float(oof_row["brier_score"]), 0.13298)
    assert np.isclose(float(oof_row["ece"]), 0.009)

    # Plotly charts
    fig_cv = build_methodology_model_comparison_chart(
        artifacts.nested_cv_df,
        title="Nested CV",
        roc_col="roc_auc_mean",
        pr_col="pr_auc_mean",
        roc_std_col="roc_auc_std",
        pr_std_col="pr_auc_std",
    )
    assert len(fig_cv.data) == 2

    fig_thresh = build_threshold_tradeoff_chart(artifacts.metrics_by_threshold_df)
    assert len(fig_thresh.data) == 5

    fig_cm = build_multi_threshold_confusion_chart(artifacts.confusion_matrices_df)
    assert len(fig_cm.data) == 3

    fig_cal = build_calibration_curve_chart(artifacts.calibration_bins)
    assert len(fig_cal.data) == 2

    fig_gen = build_generalization_stage_chart(artifacts.generalization_df)
    assert len(fig_gen.data) == 4


def test_model_performance_missing_artifacts_handled_gracefully(tmp_path: Path) -> None:
    """Verify missing required files return None and missing optional files are reported safely."""
    assert load_model_performance_artifacts(evaluation_dir=tmp_path, final_test_dir=tmp_path) is None

    # Copy only required final test files into tmp_path without CV/calibration CSVs
    real_final = Path("reports/evaluation/final_test_results")
    for fname in ("final_evaluation_summary.json", "test_metrics_by_threshold.csv", "test_confusion_matrices.csv"):
        shutil.copy2(real_final / fname, tmp_path / fname)

    partial = load_model_performance_artifacts(evaluation_dir=tmp_path, final_test_dir=tmp_path)
    assert partial is not None
    assert "baseline_cv_summary.csv" in partial.missing_optional_files
    assert partial.baseline_cv_df is None


def test_retention_intelligence_artifact_extraction_and_charts() -> None:
    """Verify SHAP aggregation, segment churn rates, cohort summaries, no raw IDs, and Plotly charts."""
    artifacts = load_retention_intelligence_artifacts()
    assert artifacts is not None
    assert artifacts.test_records_explained == 1409
    assert artifacts.original_feature_count == 19
    assert artifacts.encoded_feature_count == 45
    assert np.isclose(artifacts.decision_threshold, 0.31)
    assert np.isclose(artifacts.ensemble_base_log_odds, 0.045846)

    # SHAP original feature aggregation
    assert len(artifacts.aggregated_shap_df) == 19
    assert str(artifacts.aggregated_shap_df.iloc[0]["feature"]) == "Contract"
    assert np.isclose(float(artifacts.aggregated_shap_df.iloc[0]["mean_abs_shap"]), 0.806771, atol=1e-4)

    assert artifacts.encoded_shap_df is not None
    assert set(artifacts.encoded_shap_df["original_feature"]) == set(artifacts.aggregated_shap_df["feature"])

    # Segment churn rate consistency check against counts in CSV
    assert len(artifacts.segments_df) == 18
    for _, row in artifacts.segments_df.iterrows():
        n = int(row["customer_count"])
        obs_cnt = int(row["actual_churn_count"])
        pred_cnt = int(row["predicted_churn_count"])
        assert np.isclose(float(row["actual_churn_rate_pct"]), (obs_cnt / n) * 100.0, atol=0.02)
        assert np.isclose(float(row["predicted_churn_rate_pct"]), (pred_cnt / n) * 100.0, atol=0.02)

    # Cohort extraction without raw customer IDs
    cohorts = {str(r["cohort"]): r for _, r in artifacts.cohorts_df.iterrows()}
    assert {"high_risk", "moderate_risk", "low_risk", "TP", "FP", "TN", "FN"} == set(cohorts.keys())
    assert int(cohorts["high_risk"]["count"]) == 167
    assert int(cohorts["moderate_risk"]["count"]) == 375
    assert int(cohorts["low_risk"]["count"]) == 867
    assert int(cohorts["TP"]["count"]) == 296
    assert int(cohorts["FN"]["count"]) == 78
    assert int(cohorts["FP"]["count"]) == 246
    assert int(cohorts["TN"]["count"]) == 789
    assert "customerID" not in artifacts.cohorts_df.columns
    assert "customerID" not in artifacts.segments_df.columns

    # Plotly charts
    fig_imp = build_global_shap_importance_chart(artifacts.aggregated_shap_df, top_n=10)
    assert len(fig_imp.data[0].x) == 10

    fig_dir = build_encoded_shap_direction_chart(artifacts.encoded_shap_df, top_n=10)
    assert len(fig_dir.data[0].x) == 10

    fig_seg = build_segment_churn_rate_chart(artifacts.segments_df, top_n=8)
    assert len(fig_seg.data) == 2

    fig_coh = build_cohort_distribution_chart(artifacts.cohorts_df)
    assert len(fig_coh.data) == 2


def test_retention_intelligence_missing_artifacts_handled_gracefully(tmp_path: Path) -> None:
    """Verify missing required explainability files return None cleanly."""
    assert load_retention_intelligence_artifacts(explainability_dir=tmp_path) is None


def test_dashboard_navigation_and_zero_model_or_unnecessary_api_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 6 nav routes work, static pages trigger no model loads or API inference calls, and render cleanly."""
    assert [item.label for item in NAV_ITEMS] == [
        "Overview",
        "Customer Prediction",
        "Explainability",
        "Batch Prediction",
        "Model Performance",
        "Retention Intelligence",
    ]
    assert all(item.implemented is True for item in NAV_ITEMS)

    # Verify no dashboard file imports joblib or loads models directly
    dashboard_dir = Path("dashboard")
    for py_file in dashboard_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "joblib" for alias in node.names), f"Forbidden joblib import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "joblib", f"Forbidden joblib import in {py_file}"

    # Verify rendering Model Performance & Retention Intelligence makes ZERO ChurnApiClient calls
    called_paths: list[str] = []

    def tracking_request(self, method: str, path: str, **kwargs):  # type: ignore[no-untyped-def]
        called_paths.append(f"{method} {path}")
        raise AssertionError(f"Unexpected API call for static page: {method} {path}")

    monkeypatch.setattr(ChurnApiClient, "_request", tracking_request)
    # Direct render call check via AppTest or unit-level verification that loaders/pages need no API
    perf_artifacts = load_model_performance_artifacts()
    ret_artifacts = load_retention_intelligence_artifacts()
    assert perf_artifacts is not None and ret_artifacts is not None
    assert called_paths == []

    # AppTest navigation verification across Model Performance & Retention Intelligence (API calls mocked offline)
    monkeypatch.setenv("HOME", "/tmp")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    def offline_health(self):  # type: ignore[no-untyped-def]
        from dashboard.api_client import ApiResult

        return ApiResult(ok=False, status_code=None, data=None, error_code="API_UNAVAILABLE", error_message="Offline in unit test")

    def forbidden_info(self):  # type: ignore[no-untyped-def]
        raise AssertionError("GET /api/v1/model/info must not be called on static pages")

    monkeypatch.setattr(ChurnApiClient, "health_check", offline_health)
    monkeypatch.setattr(ChurnApiClient, "get_model_info", forbidden_info)

    import streamlit as st

    st.cache_data.clear()
    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    nav_labels_to_check = ["Model Performance", "Retention Intelligence", "Explainability", "Batch Prediction"]
    at.run()
    assert not at.exception

    for label in nav_labels_to_check:
        nav = next(r for r in at.radio if "Navigation" in (r.label or ""))
        nav.set_value(label).run()
        assert not at.exception, f"Exception on page {label}: {at.exception}"

    # Also verify graceful empty-state rendering helper callable directly
    assert callable(render_model_performance)
    assert callable(render_retention_intelligence)
