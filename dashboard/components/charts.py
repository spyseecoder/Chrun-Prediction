"""Plotly visualization builders grounded in verified evaluation and explainability artifacts."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.config import OverviewArtifacts


def build_churn_distribution_chart(artifacts: OverviewArtifacts) -> go.Figure:
    """Create a restrained Plotly donut chart of holdout test churn distribution."""
    labels = ["Retained (No)", "Churned (Yes)"]
    values = [artifacts.retained_count, artifacts.churned_count]
    colors = ["#1E3A8A", "#D97706"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="label+percent+value",
                hovertemplate="%{label}<br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=f"Holdout Test Churn Distribution (n = {artifacts.test_set_size:,})",
        margin={"l": 16, "r": 16, "t": 48, "b": 16},
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.12, "x": 0.2},
    )
    return fig


def build_performance_summary_chart(artifacts: OverviewArtifacts) -> go.Figure:
    """Create a horizontal bar chart of final holdout test metrics."""
    metric_names = [
        f"Precision (t={artifacts.primary_threshold:.2f})",
        f"F1-Score (t={artifacts.primary_threshold:.2f})",
        "Average Precision (PR-AUC)",
        f"Accuracy (t={artifacts.primary_threshold:.2f})",
        f"Balanced Accuracy (t={artifacts.primary_threshold:.2f})",
        f"Recall (t={artifacts.primary_threshold:.2f})",
        "ROC-AUC",
    ]
    metric_values = [
        artifacts.precision_at_primary,
        artifacts.f1_at_primary,
        artifacts.pr_auc,
        artifacts.accuracy_at_primary,
        artifacts.balanced_accuracy_at_primary,
        artifacts.recall_at_primary,
        artifacts.roc_auc,
    ]
    colors = ["#475569", "#2563EB", "#0284C7", "#475569", "#2563EB", "#D97706", "#1E3A8A"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=metric_values,
                y=metric_names,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.4f}" for v in metric_values],
                textposition="outside",
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Final Holdout Test Performance Summary",
        xaxis={"range": [0, 1.05], "title": "Score", "gridcolor": "#E2E8F0"},
        yaxis={"title": ""},
        margin={"l": 16, "r": 32, "t": 48, "b": 28},
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_confusion_matrix_chart(artifacts: OverviewArtifacts) -> go.Figure:
    """Create a Plotly heatmap for the holdout confusion matrix at primary threshold 0.31."""
    cm = artifacts.confusion_matrix_primary
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    total = artifacts.test_set_size
    annotations = [
        [f"TN: {cm['tn']:,}<br>({cm['tn']/total*100:.1f}%)", f"FP: {cm['fp']:,}<br>({cm['fp']/total*100:.1f}%)"],
        [f"FN: {cm['fn']:,}<br>({cm['fn']/total*100:.1f}%)", f"TP: {cm['tp']:,}<br>({cm['tp']/total*100:.1f}%)"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: No (0)", "Predicted: Yes (1)"],
            y=["Actual: No (0)", "Actual: Yes (1)"],
            colorscale=[[0, "#EFF6FF"], [1, "#1E3A8A"]],
            showscale=False,
            text=annotations,
            texttemplate="%{text}",
            textfont={"size": 13},
            hovertemplate="%{y} | %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Holdout Confusion Matrix (Threshold = {artifacts.primary_threshold:.2f}, n = {total:,})",
        yaxis={"autorange": "reversed"},
        margin={"l": 20, "r": 20, "t": 48, "b": 24},
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_probability_gauge_chart(
    probability: float,
    threshold: float,
    risk_category: str,
) -> go.Figure:
    """Create a Plotly gauge displaying predicted churn probability and active threshold."""
    prob_pct = round(float(probability) * 100.0, 2)
    thresh_pct = round(float(threshold) * 100.0, 2)
    bar_color = {"High": "#B91C1C", "Moderate": "#D97706", "Low": "#1E3A8A"}.get(risk_category, "#1E3A8A")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".2f"},
            title={"text": f"Calibrated Churn Probability ({risk_category} Risk)"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 31], "color": "#EFF6FF"},
                    {"range": [31, 60], "color": "#FEF3C7"},
                    {"range": [60, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=290,
        margin={"l": 24, "r": 24, "t": 54, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_shap_contribution_chart(top_features: list[dict]) -> go.Figure:
    """Create a horizontal Plotly bar chart of signed raw-margin SHAP contributions."""
    if not top_features:
        fig = go.Figure()
        fig.update_layout(
            title="Top Feature Contributions (Raw XGBoost Log-Odds Margin)",
            xaxis_title="SHAP Contribution (Raw XGBoost Log-Odds Margin)",
            height=300,
        )
        return fig

    ordered = list(reversed(top_features))
    features = [str(item["feature"]) for item in ordered]
    values = [float(item["contribution"]) for item in ordered]
    directions = [str(item["direction"]) for item in ordered]
    colors = ["#D97706" if v > 0 else "#1E3A8A" if v < 0 else "#64748B" for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=features,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.4f}" for v in values],
                textposition="outside",
                customdata=directions,
                hovertemplate="Feature: %{y}<br>SHAP (raw log-odds): %{x:+.4f}<br>Direction: %{customdata}<extra></extra>",
            )
        ]
    )
    max_abs = max((abs(v) for v in values), default=0.5)
    pad = max(max_abs * 0.28, 0.15)
    fig.add_vline(x=0.0, line_width=1.5, line_color="#0F172A")
    fig.update_layout(
        title="Top Feature Contributions (Raw XGBoost Log-Odds Margin)",
        xaxis={
            "title": "SHAP Contribution (Raw XGBoost Log-Odds Margin)",
            "range": [-(max_abs + pad), max_abs + pad],
            "gridcolor": "#E2E8F0",
        },
        yaxis={"title": ""},
        height=max(320, 40 * len(features) + 110),
        margin={"l": 16, "r": 32, "t": 48, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_batch_outcome_chart(
    predicted_churn_count: int,
    predicted_retention_count: int,
    threshold: float,
) -> go.Figure:
    """Create a Plotly bar chart of predicted churn vs predicted retention counts."""
    labels = ["Predicted Retention (0)", "Predicted Churn (1)"]
    values = [int(predicted_retention_count), int(predicted_churn_count)]
    colors = ["#1E3A8A", "#D97706"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:,}" for v in values],
                textposition="outside",
                hovertemplate="%{x}<br>Predicted Customers: %{y:,}<extra></extra>",
            )
        ]
    )
    max_y = max(values) if values else 1
    fig.update_layout(
        title=f"Model Predictions: Churn vs. Retention (t = {threshold:.2f}, Not Observed Churn)",
        xaxis={"title": ""},
        yaxis={"title": "Customer Count", "range": [0, max(int(max_y * 1.18), 1)], "gridcolor": "#E2E8F0"},
        height=330,
        margin={"l": 16, "r": 16, "t": 52, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_batch_risk_distribution_chart(
    high_count: int,
    moderate_count: int,
    low_count: int,
) -> go.Figure:
    """Create a Plotly bar chart of predicted risk category distribution."""
    categories = ["High (>= 0.60)", "Moderate (0.31-0.60)", "Low (< 0.31)"]
    counts = [int(high_count), int(moderate_count), int(low_count)]
    colors = ["#B91C1C", "#D97706", "#1E3A8A"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=counts,
                marker_color=colors,
                text=[f"{c:,}" for c in counts],
                textposition="outside",
                hovertemplate="%{x}<br>Customers: %{y:,}<extra></extra>",
            )
        ]
    )
    max_y = max(counts) if counts else 1
    fig.update_layout(
        title="Predicted Risk Category Distribution (Model Risk Tiers)",
        xaxis={"title": ""},
        yaxis={"title": "Customer Count", "range": [0, max(int(max_y * 1.18), 1)], "gridcolor": "#E2E8F0"},
        height=330,
        margin={"l": 16, "r": 16, "t": 52, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_batch_probability_histogram(
    probabilities: list[float],
    threshold: float,
) -> go.Figure:
    """Create a Plotly histogram of predicted churn probabilities with decision threshold marker."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=[float(p) for p in probabilities],
                xbins={"start": 0.0, "end": 1.0, "size": 0.05},
                marker_color="#2563EB",
                marker_line={"color": "#FFFFFF", "width": 1},
                hovertemplate="Probability Bin: %{x}<br>Customers: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.add_vline(
        x=float(threshold),
        line_width=2.5,
        line_dash="dash",
        line_color="#B91C1C",
        annotation_text=f"Threshold t={threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Distribution of Predicted Churn Probabilities (Calibrated Scores)",
        xaxis={"title": "Predicted Churn Probability", "range": [0.0, 1.0], "gridcolor": "#E2E8F0"},
        yaxis={"title": "Customer Count", "gridcolor": "#E2E8F0"},
        height=340,
        margin={"l": 16, "r": 16, "t": 52, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_methodology_model_comparison_chart(
    df: pd.DataFrame,
    *,
    title: str,
    roc_col: str,
    pr_col: str,
    roc_std_col: str | None = None,
    pr_std_col: str | None = None,
) -> go.Figure:
    """Create a grouped bar chart comparing model PR-AUC and ROC-AUC within one methodology."""
    models = df["model_name"].astype(str).tolist()
    pr_vals = [float(v) for v in df[pr_col].tolist()]
    roc_vals = [float(v) for v in df[roc_col].tolist()]
    pr_err = [float(v) for v in df[pr_std_col].tolist()] if pr_std_col and pr_std_col in df.columns else None
    roc_err = [float(v) for v in df[roc_std_col].tolist()] if roc_std_col and roc_std_col in df.columns else None

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Average Precision (PR-AUC)",
            x=models,
            y=pr_vals,
            error_y={"type": "data", "array": pr_err, "visible": True} if pr_err else None,
            marker_color="#D97706",
            text=[f"{v:.4f}" for v in pr_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="ROC-AUC",
            x=models,
            y=roc_vals,
            error_y={"type": "data", "array": roc_err, "visible": True} if roc_err else None,
            marker_color="#1E3A8A",
            text=[f"{v:.4f}" for v in roc_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        barmode="group",
        xaxis={"title": "Model"},
        yaxis={"title": "Score", "range": [0.0, 1.08], "gridcolor": "#E2E8F0"},
        height=370,
        margin={"l": 16, "r": 16, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_threshold_tradeoff_chart(metrics_df: pd.DataFrame) -> go.Figure:
    """Visualize holdout precision, recall, F1, balanced accuracy, and specificity across fixed thresholds."""
    ordered = metrics_df.sort_values("threshold").reset_index(drop=True)
    x_labels = [f"t = {float(t):.2f}" for t in ordered["threshold"].tolist()]

    fig = go.Figure()
    series = [
        ("Precision", "precision", "#1E3A8A"),
        ("Recall", "recall", "#D97706"),
        ("F1-Score", "f1", "#16A34A"),
        ("Balanced Accuracy", "balanced_accuracy", "#0284C7"),
        ("Specificity", "specificity", "#64748B"),
    ]
    for label, col, color in series:
        vals = [float(v) for v in ordered[col].tolist()]
        fig.add_trace(
            go.Bar(
                name=label,
                x=x_labels,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        title="Final Holdout Test Metrics Across Approved Thresholds (0.26, 0.31, 0.50)",
        barmode="group",
        xaxis={"title": "Operating Threshold"},
        yaxis={"title": "Score", "range": [0.0, 1.08], "gridcolor": "#E2E8F0"},
        height=380,
        margin={"l": 16, "r": 16, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    return fig


def build_multi_threshold_confusion_chart(cm_df: pd.DataFrame) -> go.Figure:
    """Create side-by-side Plotly confusion matrix heatmaps for all evaluated thresholds."""
    ordered = cm_df.sort_values("threshold", ascending=False).reset_index(drop=True)
    titles = [f"Threshold t = {float(r['threshold']):.2f}" for _, r in ordered.iterrows()]
    fig = make_subplots(rows=1, cols=len(ordered), subplot_titles=titles, horizontal_spacing=0.09)

    for col_idx, (_, row) in enumerate(ordered.iterrows(), start=1):
        tp, fp, tn, fn = int(row["tp"]), int(row["fp"]), int(row["tn"]), int(row["fn"])
        total = tp + fp + tn + fn
        z = [[tn, fp], [fn, tp]]
        annotations = [
            [f"TN: {tn}<br>({tn/total*100:.1f}%)", f"FP: {fp}<br>({fp/total*100:.1f}%)"],
            [f"FN: {fn}<br>({fn/total*100:.1f}%)", f"TP: {tp}<br>({tp/total*100:.1f}%)"],
        ]
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=["Pred: 0", "Pred: 1"],
                y=["Actual: 0", "Actual: 1"],
                colorscale=[[0, "#EFF6FF"], [1, "#1E3A8A"]],
                showscale=False,
                text=annotations,
                texttemplate="%{text}",
                textfont={"size": 12},
                hovertemplate="%{y} | %{x}<br>%{text}<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=col_idx)

    fig.update_layout(
        title="Final Holdout Confusion Matrices Across Approved Thresholds (n = 1,409)",
        height=340,
        margin={"l": 20, "r": 20, "t": 68, "b": 28},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_calibration_curve_chart(calibration_bins: tuple[dict, ...] | list[dict]) -> go.Figure:
    """Plot empirical 10-bin reliability curve against the ideal y = x reference line."""
    mean_pred = [float(b["mean_predicted_prob"]) for b in calibration_bins]
    frac_pos = [float(b["fraction_positives"]) for b in calibration_bins]
    counts = [int(b["count"]) for b in calibration_bins]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Perfect Calibration Reference (y = x)",
            line={"color": "#64748B", "dash": "dash", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mean_pred,
            y=frac_pos,
            mode="lines+markers",
            name="Isotonic XGBoost (Holdout Test, n = 1,409)",
            line={"color": "#1E3A8A", "width": 3},
            marker={"size": 9, "color": "#D97706", "line": {"color": "#1E3A8A", "width": 1.5}},
            customdata=counts,
            hovertemplate=(
                "Mean Predicted Prob: %{x:.3f}<br>"
                "Observed Churn Fraction: %{y:.3f}<br>"
                "Bin Samples: %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Final Holdout Test Reliability Curve (10 Probability Bins, ECE = 0.02804)",
        xaxis={"title": "Mean Predicted Churn Probability", "range": [0.0, 1.0], "gridcolor": "#E2E8F0"},
        yaxis={"title": "Observed Positive (Churn) Fraction", "range": [0.0, 1.0], "gridcolor": "#E2E8F0"},
        height=370,
        margin={"l": 16, "r": 24, "t": 52, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_generalization_stage_chart(gen_df: pd.DataFrame) -> go.Figure:
    """Visualize ROC-AUC, PR-AUC, F1, and Balanced Accuracy across chronological evaluation stages."""
    stages = gen_df["stage"].astype(str).tolist()
    fig = go.Figure()
    for label, col, color in [
        ("ROC-AUC", "roc_auc", "#1E3A8A"),
        ("PR-AUC", "pr_auc", "#D97706"),
        ("F1-Score", "f1", "#16A34A"),
        ("Balanced Accuracy", "balanced_accuracy", "#0284C7"),
    ]:
        fig.add_trace(
            go.Scatter(
                name=label,
                x=stages,
                y=[float(v) for v in gen_df[col].tolist()],
                mode="lines+markers",
                line={"color": color, "width": 2.5},
                marker={"size": 8},
            )
        )
    fig.update_layout(
        title="Model Generalization Trajectory Across Evaluation Methodologies",
        xaxis={"title": "Evaluation Stage (Note Different Protocols & Sample Sizes)", "tickangle": -15},
        yaxis={"title": "Score", "range": [0.50, 0.92], "gridcolor": "#E2E8F0"},
        height=400,
        margin={"l": 16, "r": 20, "t": 54, "b": 64},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_global_shap_importance_chart(agg_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Create horizontal bar chart of mean |SHAP| across top original model features."""
    sub = agg_df.sort_values("mean_abs_shap", ascending=False).head(top_n).iloc[::-1]
    feats = sub["feature"].astype(str).tolist()
    vals = [float(v) for v in sub["mean_abs_shap"].tolist()]
    stds = [float(v) for v in sub["std_abs_shap"].tolist()] if "std_abs_shap" in sub.columns else None

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=feats,
                orientation="h",
                error_x={"type": "data", "array": stds, "visible": True} if stds else None,
                marker_color="#1E3A8A",
                text=[f"{v:.4f}" for v in vals],
                textposition="outside",
                hovertemplate="Feature: %{y}<br>Mean |SHAP| (raw log-odds): %{x:.4f}<extra></extra>",
            )
        ]
    )
    max_x = max(vals) if vals else 0.5
    fig.update_layout(
        title=f"Top {len(feats)} Global Feature Importance (Mean |SHAP| in Raw XGBoost Log-Odds — Non-Causal)",
        xaxis={"title": "Mean |SHAP| (Raw Log-Odds Magnitude)", "range": [0.0, max_x * 1.28], "gridcolor": "#E2E8F0"},
        yaxis={"title": ""},
        height=max(360, 32 * len(feats) + 100),
        margin={"l": 16, "r": 32, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_encoded_shap_direction_chart(enc_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Show top encoded feature impacts signed by correlation between feature value and SHAP log-odds."""
    valid = enc_df.dropna(subset=["value_shap_corr"]).sort_values("mean_abs_shap", ascending=False).head(top_n).iloc[::-1]
    feats = valid["feature"].astype(str).tolist()
    signed_impacts = [
        float(row["mean_abs_shap"]) * (1.0 if float(row["value_shap_corr"]) >= 0 else -1.0)
        for _, row in valid.iterrows()
    ]
    colors = ["#D97706" if v >= 0 else "#1E3A8A" for v in signed_impacts]
    corrs = [float(v) for v in valid["value_shap_corr"].tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=signed_impacts,
                y=feats,
                orientation="h",
                marker_color=colors,
                customdata=corrs,
                text=[f"{v:+.4f}" for v in signed_impacts],
                textposition="outside",
                hovertemplate=(
                    "Encoded Feature: %{y}<br>"
                    "Directional Mean |SHAP| (raw log-odds): %{x:+.4f}<br>"
                    "Feature-Value vs SHAP Corr: %{customdata:+.4f}<extra></extra>"
                ),
            )
        ]
    )
    max_abs = max((abs(v) for v in signed_impacts), default=0.5)
    pad = max(max_abs * 0.25, 0.12)
    fig.add_vline(x=0.0, line_width=1.5, line_color="#0F172A")
    fig.update_layout(
        title="Directional Model Association (Signed Mean |SHAP| Log-Odds: + Higher Risk / - Lower Risk)",
        xaxis={
            "title": "Signed Mean |SHAP| (Raw XGBoost Log-Odds Direction)",
            "range": [-(max_abs + pad), max_abs + pad],
            "gridcolor": "#E2E8F0",
        },
        yaxis={"title": ""},
        height=max(360, 32 * len(feats) + 100),
        margin={"l": 16, "r": 32, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_segment_churn_rate_chart(seg_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Compare observed actual churn rate vs model predicted churn rate across customer segments."""
    sub = seg_df.sort_values("actual_churn_rate_pct", ascending=False).head(top_n).iloc[::-1]
    labels = sub["segment"].astype(str).tolist()
    actual_rates = [float(v) for v in sub["actual_churn_rate_pct"].tolist()]
    pred_rates = [float(v) for v in sub["predicted_churn_rate_pct"].tolist()]
    counts = [int(v) for v in sub["customer_count"].tolist()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Observed Actual Churn Rate (%)",
            x=actual_rates,
            y=labels,
            orientation="h",
            marker_color="#B91C1C",
            customdata=counts,
            text=[f"{v:.1f}%" for v in actual_rates],
            textposition="outside",
            hovertemplate="%{y}<br>Observed Churn: %{x:.2f}%<br>Customers: %{customdata:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Model Predicted Churn Rate @ t=0.31 (%)",
            x=pred_rates,
            y=labels,
            orientation="h",
            marker_color="#D97706",
            customdata=counts,
            text=[f"{v:.1f}%" for v in pred_rates],
            textposition="outside",
            hovertemplate="%{y}<br>Predicted Churn (t=0.31): %{x:.2f}%<br>Customers: %{customdata:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Segment Observed Churn Rate vs. Model Predicted Churn Rate (Holdout Test, n = 1,409)",
        barmode="group",
        xaxis={"title": "Rate (%)", "range": [0, 108], "gridcolor": "#E2E8F0"},
        yaxis={"title": ""},
        height=max(420, 42 * len(labels) + 110),
        margin={"l": 16, "r": 28, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_cohort_distribution_chart(cohort_df: pd.DataFrame) -> go.Figure:
    """Visualize predicted risk-tier counts alongside observed actual churn rate per tier."""
    risk_rows = cohort_df[cohort_df["grouping"] == "risk_tier"].copy()
    order_map = {"high_risk": 0, "moderate_risk": 1, "low_risk": 2}
    risk_rows["_ord"] = risk_rows["cohort"].map(order_map).fillna(99)
    risk_rows = risk_rows.sort_values("_ord")

    names = [str(c).replace("_", " ").title() for c in risk_rows["cohort"].tolist()]
    counts = [int(v) for v in risk_rows["count"].tolist()]
    actual_rates = [float(v) for v in risk_rows["actual_churn_rate_pct"].tolist()]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            name="Customer Count",
            x=names,
            y=counts,
            marker_color=["#B91C1C", "#D97706", "#1E3A8A"][: len(names)],
            text=[f"{c:,}" for c in counts],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            name="Observed Actual Churn Rate (%)",
            x=names,
            y=actual_rates,
            mode="lines+markers+text",
            line={"color": "#0F172A", "width": 2.5},
            marker={"size": 9},
            text=[f"{r:.1f}%" for r in actual_rates],
            textposition="top center",
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Risk Tier Cohort Distribution vs. Observed Actual Churn Rate (n = 1,409)",
        height=360,
        margin={"l": 16, "r": 24, "t": 54, "b": 36},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    fig.update_yaxes(title_text="Customer Count", range=[0, max(counts) * 1.18 if counts else 10], secondary_y=False, gridcolor="#E2E8F0")
    fig.update_yaxes(title_text="Observed Churn Rate (%)", range=[0, 100], secondary_y=True)
    return fig
