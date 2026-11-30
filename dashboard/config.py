"""Dashboard configuration and read-only evaluation artifact loaders."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from churn_prediction.utils.config import (  # noqa: E402
    get_project_root,
    load_project_config,
    load_yaml_config,
    resolve_project_path,
)


@dataclass(frozen=True)
class DashboardConfig:
    """Typed dashboard runtime settings loaded from config and environment."""

    title: str
    layout: str
    api_base_url: str
    request_timeout_sec: float
    explain_timeout_sec: float
    health_cache_ttl_sec: int
    primary_threshold: float
    supported_thresholds: tuple[float, ...]
    max_batch_size: int
    max_request_body_bytes: int
    max_upload_bytes: int
    max_upload_rows: int
    evaluation_dir: Path
    final_eval_summary_path: Path
    final_test_dir: Path
    explainability_dir: Path


@dataclass(frozen=True)
class OverviewArtifacts:
    """Verified holdout test evaluation metrics and distributions for Overview."""

    test_set_size: int
    churned_count: int
    retained_count: int
    churn_percentage: float
    retained_percentage: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    f1_at_primary: float
    recall_at_primary: float
    precision_at_primary: float
    balanced_accuracy_at_primary: float
    accuracy_at_primary: float
    primary_threshold: float
    confusion_matrix_primary: dict[str, int]
    metrics_by_threshold: tuple[dict[str, Any], ...]


def load_dashboard_config(project_root: Path | None = None) -> DashboardConfig:
    """Load dashboard configuration from config/config.yaml, model_config.yaml, and env."""
    root = get_project_root(project_root)
    cfg = load_project_config(root)
    model_cfg = load_yaml_config(root / "config" / "model_config.yaml")

    dash_cfg = cfg["dashboard"]
    serving_cfg = model_cfg["serving"]
    final_cfg = model_cfg["final_evaluation"]
    eval_dir = resolve_project_path(cfg["paths"]["evaluation_dir"], root)
    final_test_dir = eval_dir / final_cfg["results_subdir"]
    explain_dir = eval_dir / model_cfg["explainability"]["results_subdir"]
    summary_path = final_test_dir / final_cfg["outputs"]["summary_json"]

    base_url = os.getenv("CHURN_API_BASE_URL", str(dash_cfg["api_base_url"])).rstrip("/")
    timeout_raw = os.getenv("CHURN_API_TIMEOUT_SEC")
    timeout_sec = float(timeout_raw) if timeout_raw is not None else float(dash_cfg["request_timeout_sec"])

    return DashboardConfig(
        title=str(dash_cfg["title"]),
        layout=str(dash_cfg["layout"]),
        api_base_url=base_url,
        request_timeout_sec=timeout_sec,
        explain_timeout_sec=float(dash_cfg["explain_timeout_sec"]),
        health_cache_ttl_sec=int(dash_cfg["health_cache_ttl_sec"]),
        primary_threshold=float(serving_cfg["default_threshold"]),
        supported_thresholds=tuple(float(t) for t in serving_cfg["allowed_thresholds"]),
        max_batch_size=int(serving_cfg["max_batch_size"]),
        max_request_body_bytes=int(serving_cfg["max_request_body_bytes"]),
        max_upload_bytes=int(dash_cfg["max_upload_bytes"]),
        max_upload_rows=int(dash_cfg["max_upload_rows"]),
        evaluation_dir=eval_dir,
        final_eval_summary_path=summary_path,
        final_test_dir=final_test_dir,
        explainability_dir=explain_dir,
    )


def load_overview_artifacts(summary_path: Path, primary_threshold: float = 0.31) -> OverviewArtifacts | None:
    """Load verified holdout test KPIs and churn distribution without fabricating values."""
    if not summary_path.is_file():
        return None

    with summary_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    total = int(raw["test_set_size"])
    churned = int(raw["test_positive_count"])
    retained = int(raw["test_negative_count"])
    if total <= 0 or churned + retained != total:
        raise ValueError("Invalid holdout test counts in final_evaluation_summary.json.")

    prob_metrics = raw["probability_metrics"]
    by_thresh = raw["metrics_by_threshold"]
    primary_row = next(
        (row for row in by_thresh if abs(float(row["threshold"]) - primary_threshold) < 1e-6),
        None,
    )
    if primary_row is None:
        raise ValueError(f"Primary threshold {primary_threshold} missing from evaluation summary.")

    return OverviewArtifacts(
        test_set_size=total,
        churned_count=churned,
        retained_count=retained,
        churn_percentage=round((churned / total) * 100.0, 2),
        retained_percentage=round((retained / total) * 100.0, 2),
        roc_auc=round(float(primary_row["roc_auc"]), 4),
        pr_auc=round(float(primary_row["pr_auc"]), 4),
        brier_score=round(float(prob_metrics["brier_score"]), 4),
        f1_at_primary=round(float(primary_row["f1"]), 4),
        recall_at_primary=round(float(primary_row["recall"]), 4),
        precision_at_primary=round(float(primary_row["precision"]), 4),
        balanced_accuracy_at_primary=round(float(primary_row["balanced_accuracy"]), 4),
        accuracy_at_primary=round(float(primary_row["accuracy"]), 4),
        primary_threshold=primary_threshold,
        confusion_matrix_primary={
            "tp": int(primary_row["tp"]),
            "fp": int(primary_row["fp"]),
            "tn": int(primary_row["tn"]),
            "fn": int(primary_row["fn"]),
        },
        metrics_by_threshold=tuple(by_thresh),
    )
