"""Batch Customer Churn Prediction page consuming POST /api/v1/predict/batch."""

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.api_client import ApiResult, ChurnApiClient
from dashboard.batch_utils import (
    BatchSubmissionResult,
    BatchValidationResult,
    build_download_dataframe,
    build_group_summary_dataframe,
    build_results_table_dataframe,
    dataframe_to_csv_bytes,
    filter_results_dataframe,
    parse_uploaded_csv,
    submit_batch_predictions,
    validate_batch_dataframe,
)
from dashboard.components.charts import (
    build_batch_outcome_chart,
    build_batch_probability_histogram,
    build_batch_risk_distribution_chart,
)
from dashboard.components.metric_cards import render_kpi_card, render_status_pill
from dashboard.config import DashboardConfig
from dashboard.state import (
    STATE_BATCH_DATASET_SIG,
    STATE_BATCH_FILE_SIZE,
    STATE_BATCH_FILENAME,
    STATE_BATCH_RAW_DF,
    STATE_BATCH_SUBMISSION,
    STATE_BATCH_THRESHOLD,
    STATE_BATCH_UPLOADER_KEY,
    STATE_BATCH_VALIDATION,
    initialize_batch_state,
    invalidate_stale_batch_results,
    reset_batch_state,
    store_batch_submission_result,
    store_uploaded_batch_dataset,
)


def _format_threshold_option(t: float, primary: float) -> str:
    if abs(t - primary) < 1e-9:
        return f"{t:.2f} — Primary (OOF Max F1)"
    if abs(t - 0.50) < 1e-9:
        return f"{t:.2f} — Alternative (Default Reference)"
    return f"{t:.2f} — Alternative (OOF Balanced Accuracy)"


def _format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _render_validation_report(
    validation: BatchValidationResult,
    expected_features: list[str],
    max_batch_size: int,
) -> None:
    """Display pre-flight CSV schema, missing/unexpected columns, and cell-level diagnostics."""
    st.markdown('<div class="section-heading">B. Pre-Flight Schema & Data Validation</div>', unsafe_allow_html=True)

    if validation.is_valid:
        st.markdown(render_status_pill("Schema Validated — Ready for Batch Inference", "ok"), unsafe_allow_html=True)
    else:
        st.markdown(render_status_pill("Validation Failed — Fix Source CSV Before Scoring", "err"), unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.write(f"**Detected Features:** `{len(validation.detected_features)} / {len(expected_features)}`")
    with c2:
        st.write(f"**Missing Columns:** `{len(validation.missing_columns)}`")
    with c3:
        st.write(f"**Unexpected Columns:** `{len(validation.unexpected_columns)}`")
    with c4:
        st.write(f"**Duplicate Rows:** `{validation.duplicate_row_count}`")

    with st.expander("Column Schema Inspection", expanded=not validation.is_valid):
        st.write("**Detected Model Feature Columns:**", ", ".join(validation.detected_features) or "None")
        st.write(
            "**Missing Required Columns:**",
            ", ".join(validation.missing_columns) if validation.missing_columns else "None",
        )
        st.write(
            "**Unexpected / Additional Columns:**",
            ", ".join(validation.unexpected_columns) if validation.unexpected_columns else "None",
        )
        if validation.has_customer_id:
            st.caption(
                "`customerID` column detected: preserved locally for results and download, "
                "and strictly excluded from FastAPI model payloads."
            )
        else:
            st.caption("No `customerID` column found: deterministic references (`ROW_0001`, ...) will be used.")

    if validation.oversized_reason:
        st.error(f"**Oversized Dataset:** {validation.oversized_reason}")

    if validation.missing_columns:
        st.error(
            f"**Missing Required Model Columns ({len(validation.missing_columns)}):** "
            + ", ".join(f"`{col}`" for col in validation.missing_columns)
        )

    if validation.unexpected_columns:
        st.error(
            f"**Unexpected Additional Columns ({len(validation.unexpected_columns)}):** "
            + ", ".join(f"`{col}`" for col in validation.unexpected_columns)
            + ". Remove extra columns in the source CSV and re-upload (columns are never silently dropped)."
        )

    if validation.missing_cell_issues:
        st.error(f"**Missing Cell Values Detected ({len(validation.missing_cell_issues)}):** Data is never silently imputed.")
        missing_df = pd.DataFrame(
            [
                {"Row": issue.row_number, "Column": issue.column, "Details": issue.message}
                for issue in validation.missing_cell_issues[:50]
            ]
        )
        st.dataframe(missing_df, hide_index=True, width="stretch")
        if len(validation.missing_cell_issues) > 50:
            st.caption(f"Showing first 50 of {len(validation.missing_cell_issues)} missing cell issues.")

    if validation.invalid_value_issues:
        st.error(
            f"**Invalid Data Types / Unsupported Categories ({len(validation.invalid_value_issues)}):** "
            "Correct invalid entries in the source CSV."
        )
        invalid_df = pd.DataFrame(
            [
                {"Row": issue.row_number, "Column": issue.column, "Issue Type": issue.issue_type, "Details": issue.message}
                for issue in validation.invalid_value_issues[:50]
            ]
        )
        st.dataframe(invalid_df, hide_index=True, width="stretch")
        if len(validation.invalid_value_issues) > 50:
            st.caption(f"Showing first 50 of {len(validation.invalid_value_issues)} invalid value issues.")

    if validation.duplicate_row_count > 0:
        sample_rows = ", ".join(str(r) for r in validation.duplicate_row_numbers[:15])
        suffix = "..." if validation.duplicate_row_count > 15 else ""
        st.warning(
            f"**Duplicate Rows Detected ({validation.duplicate_row_count}):** "
            f"Duplicate rows appear at 1-based row(s): {sample_rows}{suffix}. "
            "No rows are silently removed."
        )

    if validation.duplicate_id_row_numbers:
        sample_ids = ", ".join(str(r) for r in validation.duplicate_id_row_numbers[:15])
        st.warning(
            f"**Duplicate `customerID` Values Detected:** Repeated identifiers appear at 1-based row(s): {sample_ids}. "
            "Original row order and identifiers will be preserved."
        )

    if validation.is_valid and validation.row_count > max_batch_size:
        st.info(
            f"Dataset contains **{validation.row_count:,}** records (> API max batch size of "
            f"`{max_batch_size:,}` per request). Records will be submitted in **{validation.estimated_batches}** "
            "ordered API batches while preserving original row alignment."
        )


def render_batch_prediction(
    cfg: DashboardConfig,
    health_res: ApiResult,
    model_info_res: ApiResult,
) -> None:
    """Render Batch Customer Churn Prediction workflow via FastAPI /api/v1/predict/batch."""
    st.markdown(
        """
        <div class="dash-header">
            <h1 class="dash-title">Batch Customer Churn Prediction</h1>
            <p class="dash-subtitle">
                Upload a CSV cohort, validate against the authoritative 19-feature model schema, score via FastAPI batch inference, and export predictions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not health_res.ok or not model_info_res.ok or not model_info_res.data:
        msg = health_res.error_message or model_info_res.error_message or "FastAPI service unavailable."
        st.error(f"FastAPI backend is unavailable ({msg}). Batch schema inspection and scoring cannot proceed while offline.")
        return

    model_meta = model_info_res.data
    expected_features = list(model_meta.get("expected_features", []))
    vocabularies = dict(model_meta.get("categorical_vocabularies", {}))
    supported_thresholds = [float(t) for t in model_meta["supported_thresholds"]]
    primary_threshold = float(model_meta["primary_threshold"])

    if not expected_features or not vocabularies:
        st.error("API `/model/info` did not expose expected features or categorical vocabularies.")
        return

    initialize_batch_state(st.session_state, default_threshold=primary_threshold)

    # A. CSV Upload & Reset
    st.markdown('<div class="section-heading">A. CSV Dataset Upload</div>', unsafe_allow_html=True)
    up_col, rst_col = st.columns([3.5, 1])
    with up_col:
        st.caption(
            f"Upload a UTF-8 CSV containing the exact 19 model features (and optional `customerID` column for local traceability). "
            f"Maximum API batch chunk: `{cfg.max_batch_size:,}` records; max upload cap: `{cfg.max_upload_rows:,}` rows / `{_format_file_size(cfg.max_upload_bytes)}`."
        )
    with rst_col:
        if st.button("Reset Batch Workspace", use_container_width=True):
            reset_batch_state(st.session_state, default_threshold=primary_threshold)
            st.rerun()

    uploader_ver = int(st.session_state.get(STATE_BATCH_UPLOADER_KEY, 0))
    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"],
        accept_multiple_files=False,
        key=f"batch_csv_uploader_{uploader_ver}",
        help="Original CSV is inspected read-only and never modified.",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        raw_sig = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None
        if raw_sig is None or st.session_state.get(STATE_BATCH_DATASET_SIG) != raw_sig:
            parse_res = parse_uploaded_csv(raw_bytes, max_upload_bytes=cfg.max_upload_bytes)
            if not parse_res.ok or parse_res.dataframe is None or parse_res.dataset_signature is None:
                st.error(f"CSV Parse Failed ({parse_res.error_code}): {parse_res.error_message}")
                reset_batch_state(st.session_state, default_threshold=primary_threshold)
                return

            validation_res = validate_batch_dataframe(
                parse_res.dataframe,
                expected_features=expected_features,
                categorical_vocabularies=vocabularies,
                max_batch_size=cfg.max_batch_size,
                max_upload_rows=cfg.max_upload_rows,
            )
            store_uploaded_batch_dataset(
                st.session_state,
                dataset_signature=parse_res.dataset_signature,
                filename=uploaded_file.name,
                file_size_bytes=len(raw_bytes),
                raw_df=parse_res.dataframe,
                validation_result=validation_res,
            )

    raw_df: pd.DataFrame | None = st.session_state.get(STATE_BATCH_RAW_DF)
    validation: BatchValidationResult | None = st.session_state.get(STATE_BATCH_VALIDATION)
    current_sig: str | None = st.session_state.get(STATE_BATCH_DATASET_SIG)
    stored_filename: str | None = st.session_state.get(STATE_BATCH_FILENAME)
    stored_size: int | None = st.session_state.get(STATE_BATCH_FILE_SIZE)

    if raw_df is None or validation is None or current_sig is None:
        st.info("Upload a CSV file above to inspect schema compliance and run batch churn scoring.")
        return

    # Uploaded File Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Uploaded File", stored_filename or "dataset.csv", "Original read-only file", "#1E3A8A")
    with m2:
        render_kpi_card("Records", f"{validation.row_count:,}", f"{validation.estimated_batches} API batch(es)", "#0284C7")
    with m3:
        render_kpi_card("Columns", f"{validation.column_count}", "Includes customerID" if validation.has_customer_id else "Feature columns only", "#475569")
    with m4:
        render_kpi_card("File Size", _format_file_size(stored_size or 0), "UTF-8 CSV input", "#475569")

    # B. Schema Validation Output
    _render_validation_report(validation, expected_features=expected_features, max_batch_size=cfg.max_batch_size)

    # D. Threshold Selection
    st.markdown('<div class="section-heading">C. Operating Threshold & Batch Inference</div>', unsafe_allow_html=True)
    thresh_labels = {t: _format_threshold_option(t, primary_threshold) for t in supported_thresholds}
    current_t = float(st.session_state.get(STATE_BATCH_THRESHOLD, primary_threshold))
    if current_t not in supported_thresholds:
        current_t = primary_threshold

    chosen_t = st.selectbox(
        "Batch Classification Threshold",
        options=supported_thresholds,
        index=supported_thresholds.index(current_t),
        format_func=lambda t: thresh_labels[t],
        key=f"batch_threshold_{uploader_ver}",
    )
    st.session_state[STATE_BATCH_THRESHOLD] = float(chosen_t)
    st.caption(
        f"Selected classification threshold: **{float(chosen_t):.2f}**. "
        "Approved thresholds are `0.31` (Primary F1), `0.50` (Precision Reference), and `0.26` (Balanced Accuracy)."
    )

    # Clear stale results if threshold or dataset changed
    invalidate_stale_batch_results(
        st.session_state,
        current_signature=current_sig,
        current_threshold=float(chosen_t),
    )

    existing_sub: BatchSubmissionResult | None = st.session_state.get(STATE_BATCH_SUBMISSION)
    btn_label = "Re-run Batch Prediction" if existing_sub is not None else "Run Batch Prediction"

    if validation.is_valid:
        run_clicked = st.button(btn_label, type="primary", use_container_width=False)
        if run_clicked:
            client = ChurnApiClient(
                base_url=cfg.api_base_url,
                timeout_sec=cfg.request_timeout_sec,
                explain_timeout_sec=cfg.explain_timeout_sec,
            )
            with st.spinner(
                f"Submitting {validation.row_count:,} customer records in {validation.estimated_batches} batch(es) to FastAPI..."
            ):
                submission_res = submit_batch_predictions(
                    api_client=client,
                    records=validation.api_records,
                    threshold=float(chosen_t),
                    max_batch_size=cfg.max_batch_size,
                    max_request_body_bytes=cfg.max_request_body_bytes,
                )
            store_batch_submission_result(
                st.session_state,
                dataset_signature=current_sig,
                threshold=float(chosen_t),
                submission_result=submission_res,
            )
            existing_sub = submission_res
    else:
        st.warning("Resolve all schema and cell validation errors in the uploaded CSV before running batch inference.")

    if existing_sub is None:
        return

    # Handle failed batch submission
    if not existing_sub.ok or existing_sub.summary is None:
        st.markdown('<div class="section-heading">Batch Submission Failed</div>', unsafe_allow_html=True)
        range_text = (
            f" (1-based rows {existing_sub.failed_row_range[0]}–{existing_sub.failed_row_range[1]})"
            if existing_sub.failed_row_range
            else ""
        )
        batch_text = (
            f"Batch {existing_sub.failed_batch_number} of {existing_sub.total_batches}{range_text}"
            if existing_sub.failed_batch_number
            else "Batch request"
        )
        st.error(
            f"**{batch_text} failed ({existing_sub.error_code}):** {existing_sub.error_message} "
            "No partial predictions are exported; correct the source data or check API availability and retry."
        )
        if existing_sub.error_details:
            for det in existing_sub.error_details[:20]:
                st.warning(f"Field `{det.get('field')}`: {det.get('reason')}")

        f1, f2, f3 = st.columns(3)
        with f1:
            render_kpi_card("Total Submitted", f"{existing_sub.total_submitted:,}", "Input records", "#475569")
        with f2:
            render_kpi_card("Completed Prior Batches", f"{existing_sub.succeeded_count:,}", "Records before failure", "#0284C7")
        with f3:
            render_kpi_card("Failed / Unscored", f"{existing_sub.failed_count:,}", "Requires resolution", "#B91C1C")
        return

    # Successful Batch Results
    summary = existing_sub.summary
    results_df = build_results_table_dataframe(validation, existing_sub)
    probs = [float(p["churn_probability"]) for p in existing_sub.predictions]

    st.markdown('<div class="section-heading">D. Batch Prediction Summary (Model Outputs Only)</div>', unsafe_allow_html=True)
    st.info(
        f"**Prediction Interpretation Notice:** All figures below are **calibrated model predictions** evaluated at threshold "
        f"`{summary.applied_threshold:.2f}` (`{summary.total_submitted:,}` customers across `{existing_sub.total_batches}` batch call(s)). "
        "Predicted churn does **not** represent actual observed churn outcomes."
    )

    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        render_kpi_card("Total Submitted", f"{summary.total_submitted:,}", "Source CSV rows", "#1E3A8A")
    with s2:
        render_kpi_card("Successfully Predicted", f"{summary.succeeded_count:,}", f"Failed: {summary.failed_count}", "#16A34A")
    with s3:
        render_kpi_card("Predicted Churn (1)", f"{summary.predicted_churn_count:,}", f"Rate: {summary.predicted_churn_count / summary.total_submitted * 100:.1f}%", "#D97706")
    with s4:
        render_kpi_card("Predicted Retention (0)", f"{summary.predicted_retention_count:,}", f"Rate: {summary.predicted_retention_count / summary.total_submitted * 100:.1f}%", "#1E3A8A")
    with s5:
        render_kpi_card("Mean Churn Prob.", f"{summary.mean_churn_probability * 100:.2f}%", f"Raw: {summary.mean_churn_probability:.4f}", "#475569")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card("High-Risk Customers", f"{summary.high_risk_count:,}", "Probability >= 0.60", "#B91C1C")
    with r2:
        render_kpi_card("Moderate-Risk Customers", f"{summary.moderate_risk_count:,}", "Probability 0.31 – 0.60", "#D97706")
    with r3:
        render_kpi_card("Low-Risk Customers", f"{summary.low_risk_count:,}", "Probability < 0.31", "#1E3A8A")
    with r4:
        render_kpi_card("Applied Threshold", f"{summary.applied_threshold:.2f}", "Approved threshold", "#475569")

    # E. Batch Analytics Visualizations
    st.markdown('<div class="section-heading">E. Batch Analytics & Customer Group Summary</div>', unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(
            build_batch_outcome_chart(
                summary.predicted_churn_count,
                summary.predicted_retention_count,
                summary.applied_threshold,
            ),
            width="stretch",
        )
    with ch2:
        st.plotly_chart(
            build_batch_risk_distribution_chart(
                summary.high_risk_count,
                summary.moderate_risk_count,
                summary.low_risk_count,
            ),
            width="stretch",
        )

    st.plotly_chart(
        build_batch_probability_histogram(probs, summary.applied_threshold),
        width="stretch",
    )

    st.markdown("**Predicted Risk Group Breakdown**")
    st.dataframe(build_group_summary_dataframe(results_df), hide_index=True, width="stretch")

    # F. Filterable Results Table & CSV Download
    st.markdown('<div class="section-heading">F. Customer-Level Prediction Results & Export</div>', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        selected_risks = st.multiselect(
            "Filter by Risk Category",
            options=["High", "Moderate", "Low"],
            default=["High", "Moderate", "Low"],
        )
    with f_col2:
        outcome_filter = st.selectbox(
            "Filter by Predicted Outcome",
            options=["All", "Predicted Churn (1)", "Predicted Retention (0)"],
            index=0,
        )

    filtered_df = filter_results_dataframe(
        results_df,
        risk_filters=selected_risks,
        outcome_filter=outcome_filter,
    )
    st.caption(f"Displaying `{len(filtered_df):,}` of `{len(results_df):,}` ordered API prediction records.")
    st.dataframe(filtered_df, hide_index=True, width="stretch")

    export_df = build_download_dataframe(raw_df, validation, existing_sub)
    csv_bytes = dataframe_to_csv_bytes(export_df)
    stem = Path(stored_filename or "batch_customers.csv").stem
    st.download_button(
        label="Download Batch Predictions CSV",
        data=csv_bytes,
        file_name=f"{stem}_predictions_t{summary.applied_threshold:.2f}.csv",
        mime="text/csv",
        type="primary",
    )
