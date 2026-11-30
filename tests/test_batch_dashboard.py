"""Tests for Batch Customer Churn Prediction CSV validation, API integration, state, and charts."""

import io
import json
from typing import Any

import httpx
import pandas as pd
import pytest

from dashboard.api_client import ChurnApiClient
from dashboard.batch_utils import (
    BatchSubmissionResult,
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
from dashboard.config import load_dashboard_config
from dashboard.state import (
    STATE_BATCH_DATASET_SIG,
    STATE_BATCH_FILENAME,
    STATE_BATCH_RAW_DF,
    STATE_BATCH_SUBMISSION,
    STATE_BATCH_THRESHOLD,
    initialize_batch_state,
    invalidate_stale_batch_results,
    reset_batch_state,
    store_batch_submission_result,
    store_uploaded_batch_dataset,
)

EXPECTED_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

VOCABULARIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


def _sample_rows(include_id: bool = True) -> list[dict[str, Any]]:
    row1 = {
        "gender": "Female",
        "SeniorCitizen": "0",
        "Partner": "No",
        "Dependents": "No",
        "tenure": "2",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": "95.5",
        "TotalCharges": "191.0",
    }
    row2 = {
        "gender": "Male",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": "0",
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": "55.25",
        "TotalCharges": " ",  # Blank allowed strictly when tenure == 0
    }
    if include_id:
        row1 = {"customerID": "CUST-1001", **row1}
        row2 = {"customerID": "CUST-1002", **row2}
    return [row1, row2]


def _to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def test_dashboard_batch_config_loads_limits() -> None:
    """Verify max_batch_size and upload limits come cleanly from YAML configs."""
    cfg = load_dashboard_config()
    assert cfg.max_batch_size == 1000
    assert cfg.max_request_body_bytes == 1048576
    assert cfg.max_upload_bytes == 5242880
    assert cfg.max_upload_rows == 10000


def test_csv_valid_dataset_and_customer_id_exclusion() -> None:
    """Verify valid CSV preserves customerID locally and excludes it from API records."""
    raw = _to_csv_bytes(_sample_rows(include_id=True))
    parsed = parse_uploaded_csv(raw, max_upload_bytes=1024 * 1024)
    assert parsed.ok is True
    assert parsed.dataframe is not None

    val = validate_batch_dataframe(
        parsed.dataframe,
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=1000,
        max_upload_rows=10000,
    )
    assert val.is_valid is True
    assert val.has_customer_id is True
    assert val.customer_ids == ("CUST-1001", "CUST-1002")
    assert val.row_references == ("ROW_0001", "ROW_0002")
    assert len(val.api_records) == 2
    assert "customerID" not in val.api_records[0]
    assert set(val.api_records[0].keys()) == set(EXPECTED_FEATURES)
    assert val.api_records[0]["tenure"] == 2
    assert val.api_records[1]["TotalCharges"] is None  # tenure == 0 blank preserved for API contract


def test_csv_missing_and_additional_columns_distinguished() -> None:
    """Verify missing required columns and unexpected extra columns are rejected without silent mutation."""
    rows = _sample_rows(include_id=False)
    for row in rows:
        row.pop("Contract")
        row["Churn"] = "Yes"  # Unexpected column
        row["ExtraNote"] = "VIP"

    parsed = parse_uploaded_csv(_to_csv_bytes(rows), max_upload_bytes=1024 * 1024)
    assert parsed.ok is True and parsed.dataframe is not None
    val = validate_batch_dataframe(
        parsed.dataframe,
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=1000,
        max_upload_rows=10000,
    )
    assert val.is_valid is False
    assert val.missing_columns == ("Contract",)
    assert val.unexpected_columns == ("Churn", "ExtraNote")
    # Original DataFrame remains unmutated
    assert "ExtraNote" in parsed.dataframe.columns


def test_csv_invalid_numerical_categorical_missing_cells_and_duplicates() -> None:
    """Verify strict detection of bad numbers, bad categories, missing cells, and duplicate rows."""
    rows = _sample_rows(include_id=False)
    # Copy row1 verbatim to trigger duplicate row detection
    rows.append(dict(rows[0]))
    # Corrupt numerical, categorical, and missing cells on row 2
    rows[1]["tenure"] = "3.5"  # non-integer
    rows[1]["MonthlyCharges"] = "-10.0"  # non-positive
    rows[1]["SeniorCitizen"] = "True"  # boolean text
    rows[1]["InternetService"] = "Satellite"  # unsupported category
    rows[1]["Contract"] = ""  # missing cell
    rows[1]["TotalCharges"] = ""  # blank when tenure invalid/nonzero

    parsed = parse_uploaded_csv(_to_csv_bytes(rows), max_upload_bytes=1024 * 1024)
    assert parsed.ok is True and parsed.dataframe is not None
    val = validate_batch_dataframe(
        parsed.dataframe,
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=1000,
        max_upload_rows=10000,
    )
    assert val.is_valid is False
    assert val.duplicate_row_numbers == (3,)
    missing_cols = {issue.column for issue in val.missing_cell_issues}
    invalid_cols = {issue.column for issue in val.invalid_value_issues}
    assert {"Contract", "TotalCharges"}.issubset(missing_cols)
    assert {"tenure", "MonthlyCharges", "SeniorCitizen", "InternetService"}.issubset(invalid_cols)


def test_csv_empty_encoding_and_oversized_files() -> None:
    """Verify empty bytes, header-only CSV, bad encoding, and oversized checks."""
    empty_res = parse_uploaded_csv(b"", max_upload_bytes=1024)
    assert empty_res.ok is False and empty_res.error_code == "EMPTY_FILE"

    header_only = (",".join(EXPECTED_FEATURES) + "\n").encode("utf-8")
    header_res = parse_uploaded_csv(header_only, max_upload_bytes=1024 * 1024)
    assert header_res.ok is False and header_res.error_code == "EMPTY_DATASET"

    bad_enc = parse_uploaded_csv(b"\xff\xfe\x00\x00invalid", max_upload_bytes=1024 * 1024)
    assert bad_enc.ok is False and bad_enc.error_code == "UNSUPPORTED_ENCODING"

    oversized_file = parse_uploaded_csv(b"a,b\n1,2\n" * 500, max_upload_bytes=100)
    assert oversized_file.ok is False and oversized_file.error_code == "OVERSIZED_FILE"

    parsed = parse_uploaded_csv(_to_csv_bytes(_sample_rows(include_id=False)), max_upload_bytes=1024 * 1024)
    assert parsed.ok is True and parsed.dataframe is not None
    val = validate_batch_dataframe(
        parsed.dataframe,
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=1,
        max_upload_rows=1,
    )
    assert val.is_valid is False
    assert val.oversized_reason is not None


def test_batch_submission_chunking_ordering_and_payload_contract() -> None:
    """Verify chunking at max_batch_size, threshold query param, exclusion of customerID, and ordering."""
    rows = _sample_rows(include_id=True) + _sample_rows(include_id=True)[:1]  # 3 rows
    # Adjust IDs so each row is distinct and traceable
    rows[2]["customerID"] = "CUST-1003"
    parsed = parse_uploaded_csv(_to_csv_bytes(rows), max_upload_bytes=1024 * 1024)
    assert parsed.dataframe is not None
    val = validate_batch_dataframe(
        parsed.dataframe,
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=2,
        max_upload_rows=1000,
    )
    assert val.is_valid is True and val.estimated_batches == 2

    captured_requests: list[tuple[str, list[dict[str, Any]]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        records = body["records"]
        for rec in records:
            assert "customerID" not in rec
            assert set(rec.keys()) == set(EXPECTED_FEATURES)
        captured_requests.append((str(request.url), records))

        # Deliberately return indices out-of-order on batch 1 to verify alignment logic
        if len(records) == 2:
            items = [
                {"index": 1, "churn_probability": 0.12, "predicted_class": 0, "risk_category": "Low", "threshold": 0.50},
                {"index": 0, "churn_probability": 0.81, "predicted_class": 1, "risk_category": "High", "threshold": 0.50},
            ]
            summary = {"predicted_churn_count": 1, "risk_category_counts": {"High": 1, "Moderate": 0, "Low": 1}}
        else:
            items = [
                {"index": 0, "churn_probability": 0.55, "predicted_class": 1, "risk_category": "Moderate", "threshold": 0.50},
            ]
            summary = {"predicted_churn_count": 1, "risk_category_counts": {"High": 0, "Moderate": 1, "Low": 0}}
        return httpx.Response(
            200,
            json={
                "status_code": 200,
                "isSuccess": True,
                "data": {"count": len(records), "threshold": 0.50, "summary": summary, "predictions": items},
            },
        )

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler)) as mock_client:
        api = ChurnApiClient(base_url="http://testserver", client=mock_client)
        sub = submit_batch_predictions(
            api,
            records=val.api_records,
            threshold=0.50,
            max_batch_size=2,
            max_request_body_bytes=1048576,
        )

    assert len(captured_requests) == 2
    assert "threshold=0.5" in captured_requests[0][0]
    assert [len(req[1]) for req in captured_requests] == [2, 1]
    assert sub.ok is True and sub.summary is not None
    assert sub.total_batches == 2
    assert sub.summary.total_submitted == 3
    assert sub.summary.succeeded_count == 3
    assert sub.summary.failed_count == 0
    assert sub.summary.predicted_churn_count == 2
    assert sub.summary.predicted_retention_count == 1
    assert sub.summary.high_risk_count == 1
    assert sub.summary.moderate_risk_count == 1
    assert sub.summary.low_risk_count == 1
    assert sub.summary.mean_churn_probability == pytest.approx((0.81 + 0.12 + 0.55) / 3.0, abs=1e-5)

    # Verify results table ordering, filters, download CSV structure, and Plotly charts
    results_df = build_results_table_dataframe(val, sub)
    assert results_df["customer_reference"].tolist() == ["CUST-1001", "CUST-1002", "CUST-1003"]
    assert results_df["churn_probability"].tolist() == [0.81, 0.12, 0.55]

    high_only = filter_results_dataframe(results_df, risk_filters=["High"], outcome_filter="All")
    assert len(high_only) == 1 and high_only.iloc[0]["customer_reference"] == "CUST-1001"

    group_df = build_group_summary_dataframe(results_df)
    assert group_df["Customers"].tolist() == [1, 1, 1]

    export_df = build_download_dataframe(parsed.dataframe, val, sub)
    assert list(export_df.columns[:2]) == ["row_reference", "customerID"]
    assert list(export_df.columns[-4:]) == ["churn_probability", "predicted_class", "risk_category", "applied_threshold"]
    assert export_df["customerID"].tolist() == ["CUST-1001", "CUST-1002", "CUST-1003"]
    # Original unmutated TotalCharges preserved for tenure == 0 row
    assert export_df.loc[1, "TotalCharges"] == " "
    csv_text = dataframe_to_csv_bytes(export_df).decode("utf-8")
    reloaded = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    assert len(reloaded) == 3

    fig_out = build_batch_outcome_chart(sub.summary.predicted_churn_count, sub.summary.predicted_retention_count, 0.50)
    assert list(fig_out.data[0].y) == [1, 2]
    fig_risk = build_batch_risk_distribution_chart(1, 1, 1)
    assert list(fig_risk.data[0].y) == [1, 1, 1]
    fig_hist = build_batch_probability_histogram([0.81, 0.12, 0.55], 0.50)
    assert list(fig_hist.data[0].x) == [0.81, 0.12, 0.55]


def test_batch_submission_handles_failure_timeout_and_invalid_response() -> None:
    """Verify failed batch reporting, timeout handling, and malformed response detection."""
    records = validate_batch_dataframe(
        pd.DataFrame(_sample_rows(include_id=False)),
        expected_features=EXPECTED_FEATURES,
        categorical_vocabularies=VOCABULARIES,
        max_batch_size=1000,
        max_upload_rows=10000,
    ).api_records

    def fail_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "status_code": 422,
                "isSuccess": False,
                "error": {"code": "VALIDATION_ERROR", "message": "Invalid record.", "details": [{"field": "Contract", "reason": "bad"}]},
            },
        )

    def bad_count_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status_code": 200,
                "isSuccess": True,
                "data": {
                    "count": 1,  # mismatch vs 2 sent
                    "threshold": 0.31,
                    "summary": {"predicted_churn_count": 1, "risk_category_counts": {"High": 1, "Moderate": 0, "Low": 0}},
                    "predictions": [{"index": 0, "churn_probability": 0.8, "predicted_class": 1, "risk_category": "High", "threshold": 0.31}],
                },
            },
        )

    def timeout_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(fail_handler)) as c1:
        res1 = submit_batch_predictions(ChurnApiClient("http://testserver", client=c1), records, 0.31, 1000, 1048576)
    assert res1.ok is False
    assert res1.error_code == "VALIDATION_ERROR"
    assert res1.failed_batch_number == 1
    assert res1.failed_row_range == (1, 2)
    assert res1.failed_count == 2

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(bad_count_handler)) as c2:
        res2 = submit_batch_predictions(ChurnApiClient("http://testserver", client=c2), records, 0.31, 1000, 1048576)
    assert res2.ok is False and res2.error_code == "INVALID_ENVELOPE"

    with httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(timeout_handler)) as c3:
        res3 = submit_batch_predictions(ChurnApiClient("http://testserver", client=c3), records, 0.31, 1000, 1048576)
    assert res3.ok is False and res3.error_code == "REQUEST_TIMEOUT"


def test_batch_session_state_persistence_invalidation_and_reset() -> None:
    """Verify upload persistence, threshold/dataset invalidation, rerun safety, and reset."""
    state: dict[str, Any] = {}
    initialize_batch_state(state, default_threshold=0.31)
    df = pd.DataFrame(_sample_rows(include_id=True))

    store_uploaded_batch_dataset(
        state,
        dataset_signature="sig_1",
        filename="batch1.csv",
        file_size_bytes=512,
        raw_df=df,
        validation_result="val_1",
    )
    fake_sub = BatchSubmissionResult(
        ok=True,
        predictions=(),
        summary=None,
        total_submitted=2,
        succeeded_count=2,
        failed_count=0,
        total_batches=1,
    )
    store_batch_submission_result(state, dataset_signature="sig_1", threshold=0.31, submission_result=fake_sub)

    # Ordinary rerun with same dataset and threshold keeps dataset & results intact
    assert invalidate_stale_batch_results(state, current_signature="sig_1", current_threshold=0.31) is False
    assert state[STATE_BATCH_FILENAME] == "batch1.csv"
    assert state[STATE_BATCH_SUBMISSION] is fake_sub

    # Threshold change clears stale results while retaining uploaded dataset
    assert invalidate_stale_batch_results(state, current_signature="sig_1", current_threshold=0.50) is True
    assert state[STATE_BATCH_SUBMISSION] is None
    assert state[STATE_BATCH_RAW_DF] is not None

    # Restore result then change dataset signature -> clears stale results
    store_batch_submission_result(state, dataset_signature="sig_1", threshold=0.50, submission_result=fake_sub)
    changed = store_uploaded_batch_dataset(
        state,
        dataset_signature="sig_2",
        filename="batch2.csv",
        file_size_bytes=600,
        raw_df=df,
        validation_result="val_2",
    )
    assert changed is True
    assert state[STATE_BATCH_DATASET_SIG] == "sig_2"
    assert state[STATE_BATCH_SUBMISSION] is None

    # Reset clears everything cleanly
    reset_batch_state(state, default_threshold=0.31)
    assert state[STATE_BATCH_THRESHOLD] == 0.31
    assert state[STATE_BATCH_RAW_DF] is None
    assert state[STATE_BATCH_FILENAME] is None
    assert state[STATE_BATCH_SUBMISSION] is None
