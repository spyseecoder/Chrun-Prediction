"""Framework-independent CSV validation, batch submission, and export helpers."""

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from typing import Any, Mapping, Sequence

import pandas as pd

from dashboard.api_client import ChurnApiClient

ID_COLUMN = "customerID"
_NA_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
_NUMERICAL_COLUMNS = frozenset({"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"})


@dataclass(frozen=True)
class CsvParseResult:
    """Outcome of decoding and parsing uploaded CSV bytes without mutation."""

    ok: bool
    dataset_signature: str | None
    dataframe: pd.DataFrame | None
    raw_columns: tuple[str, ...]
    duplicate_headers: tuple[str, ...]
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class CellIssue:
    """Row- and column-scoped schema validation finding."""

    row_number: int
    column: str
    issue_type: str
    message: str


@dataclass(frozen=True)
class BatchValidationResult:
    """Structured pre-flight validation result distinguishing every error class."""

    is_valid: bool
    row_count: int
    column_count: int
    has_customer_id: bool
    row_references: tuple[str, ...]
    customer_ids: tuple[str | None, ...]
    detected_features: tuple[str, ...]
    missing_columns: tuple[str, ...]
    unexpected_columns: tuple[str, ...]
    missing_cell_issues: tuple[CellIssue, ...]
    invalid_value_issues: tuple[CellIssue, ...]
    duplicate_row_numbers: tuple[int, ...]
    duplicate_id_row_numbers: tuple[int, ...]
    oversized_reason: str | None
    estimated_batches: int
    api_records: tuple[dict[str, Any], ...]

    @property
    def duplicate_row_count(self) -> int:
        return len(self.duplicate_row_numbers)


@dataclass(frozen=True)
class BatchSummaryStats:
    """Verified aggregate prediction metrics derived directly from API outputs."""

    total_submitted: int
    succeeded_count: int
    failed_count: int
    predicted_churn_count: int
    predicted_retention_count: int
    high_risk_count: int
    moderate_risk_count: int
    low_risk_count: int
    mean_churn_probability: float
    applied_threshold: float


@dataclass(frozen=True)
class BatchSubmissionResult:
    """Result of executing one or more ordered POST /api/v1/predict/batch calls."""

    ok: bool
    predictions: tuple[dict[str, Any], ...]
    summary: BatchSummaryStats | None
    total_submitted: int
    succeeded_count: int
    failed_count: int
    total_batches: int
    failed_batch_number: int | None = None
    failed_row_range: tuple[int, int] | None = None
    error_code: str | None = None
    error_message: str | None = None
    error_details: list[dict[str, Any]] | None = None


def parse_uploaded_csv(
    raw_bytes: bytes,
    max_upload_bytes: int,
) -> CsvParseResult:
    """Decode UTF-8 CSV bytes and parse string-preserved table without mutating cells."""
    if not raw_bytes:
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="EMPTY_FILE",
            error_message="Uploaded CSV file is empty (0 bytes).",
        )

    if len(raw_bytes) > max_upload_bytes:
        limit_mb = max_upload_bytes / (1024 * 1024)
        actual_mb = len(raw_bytes) / (1024 * 1024)
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="OVERSIZED_FILE",
            error_message=(
                f"Uploaded file size ({actual_mb:.2f} MB) exceeds the configured limit "
                f"of {limit_mb:.2f} MB."
            ),
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="UNSUPPORTED_ENCODING",
            error_message="Unsupported file encoding. Please upload a UTF-8 encoded CSV file.",
        )

    if not decoded.strip():
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="EMPTY_FILE",
            error_message="Uploaded CSV file contains no content.",
        )

    try:
        header_rows = list(csv.reader(io.StringIO(decoded)))
    except csv.Error:
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="INVALID_CSV",
            error_message="Uploaded file is not a valid CSV (malformed quoting or delimiters).",
        )

    if not header_rows or not any(cell.strip() for cell in header_rows[0]):
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=(),
            duplicate_headers=(),
            error_code="EMPTY_FILE",
            error_message="Uploaded CSV file lacks a valid header row.",
        )

    raw_headers = tuple(header_rows[0])
    seen_headers: set[str] = set()
    dup_headers: list[str] = []
    for col in raw_headers:
        if col in seen_headers and col not in dup_headers:
            dup_headers.append(col)
        seen_headers.add(col)

    if dup_headers:
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=raw_headers,
            duplicate_headers=tuple(dup_headers),
            error_code="DUPLICATE_HEADERS",
            error_message=f"Duplicate CSV column header(s) detected: {', '.join(dup_headers)}.",
        )

    try:
        df = pd.read_csv(
            io.StringIO(decoded),
            dtype=str,
            keep_default_na=False,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=None,
            raw_columns=raw_headers,
            duplicate_headers=(),
            error_code="INVALID_CSV",
            error_message="Unable to parse CSV structure. Verify column counts match across rows.",
        )

    if len(df) == 0:
        return CsvParseResult(
            ok=False,
            dataset_signature=None,
            dataframe=df,
            raw_columns=raw_headers,
            duplicate_headers=(),
            error_code="EMPTY_DATASET",
            error_message="Uploaded CSV contains header columns but zero customer records.",
        )

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return CsvParseResult(
        ok=True,
        dataset_signature=digest,
        dataframe=df,
        raw_columns=tuple(str(c) for c in df.columns),
        duplicate_headers=(),
    )


def _is_missing_cell(raw_val: Any) -> bool:
    """Return True when a cell is missing, whitespace-only, or an NA token."""
    if raw_val is None:
        return True
    if isinstance(raw_val, float) and math.isnan(raw_val):
        return True
    text = str(raw_val).strip()
    return text.lower() in _NA_TOKENS


def _parse_strict_int(raw_val: str) -> int | None:
    """Parse strict base-10 integer string without accepting floats or booleans."""
    text = raw_val.strip()
    if text.lower() in {"true", "false"}:
        return None
    try:
        # Reject decimals like '1.5' or '1.0' unless pure integer literal
        if "." in text or "e" in text.lower():
            return None
        return int(text)
    except ValueError:
        return None


def _parse_finite_float(raw_val: str) -> float | None:
    """Parse finite floating-point string without accepting booleans or inf/nan."""
    text = raw_val.strip()
    if text.lower() in {"true", "false"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def validate_batch_dataframe(
    df: pd.DataFrame,
    expected_features: Sequence[str],
    categorical_vocabularies: Mapping[str, Sequence[str]],
    max_batch_size: int,
    max_upload_rows: int,
) -> BatchValidationResult:
    """Validate uploaded DataFrame against authoritative /model/info schema without mutation."""
    columns = [str(c) for c in df.columns]
    expected_list = list(expected_features)
    expected_set = set(expected_list)
    col_set = set(columns)

    has_customer_id = ID_COLUMN in col_set
    allowed_set = expected_set | {ID_COLUMN}
    detected_features = tuple(c for c in expected_list if c in col_set)
    missing_columns = tuple(c for c in expected_list if c not in col_set)
    unexpected_columns = tuple(c for c in columns if c not in allowed_set)

    row_count = len(df)
    oversized_reason: str | None = None
    if row_count == 0:
        oversized_reason = "Dataset contains 0 rows."
    elif row_count > max_upload_rows:
        oversized_reason = (
            f"Dataset contains {row_count:,} records, exceeding the dashboard upload cap "
            f"of {max_upload_rows:,} records per session."
        )

    # Generate row references & preserve optional customerID values without modifying df
    row_refs = tuple(f"ROW_{idx + 1:04d}" for idx in range(row_count))
    cust_ids: list[str | None] = []
    dup_id_rows: list[int] = []
    if has_customer_id:
        seen_ids: set[str] = set()
        for idx, raw_id in enumerate(df[ID_COLUMN].tolist()):
            if _is_missing_cell(raw_id):
                cust_ids.append(None)
            else:
                id_str = str(raw_id)
                cust_ids.append(id_str)
                if id_str in seen_ids:
                    dup_id_rows.append(idx + 1)
                seen_ids.add(id_str)
    else:
        cust_ids = [None] * row_count

    # Identify exact duplicate rows across uploaded columns (excluding nothing, reported only)
    dup_mask = df.duplicated(keep="first")
    duplicate_rows = tuple(int(i) + 1 for i in df.index[dup_mask].tolist())

    missing_issues: list[CellIssue] = []
    invalid_issues: list[CellIssue] = []
    records: list[dict[str, Any]] = []

    schema_columns_ok = (not missing_columns) and (not unexpected_columns) and (row_count > 0) and (oversized_reason is None)
    if schema_columns_ok:
        cat_sets = {col: set(cats) for col, cats in categorical_vocabularies.items()}
        for row_idx in range(row_count):
            row_num = row_idx + 1
            row = df.iloc[row_idx]
            payload: dict[str, Any] = {}
            row_valid = True

            # Validate tenure first so TotalCharges blank rule is checked accurately
            raw_tenure = str(row["tenure"])
            parsed_tenure: int | None = None
            if _is_missing_cell(raw_tenure):
                missing_issues.append(CellIssue(row_num, "tenure", "missing", "Missing tenure value."))
                row_valid = False
            else:
                parsed_tenure = _parse_strict_int(raw_tenure)
                if parsed_tenure is None or parsed_tenure < 0:
                    invalid_issues.append(
                        CellIssue(row_num, "tenure", "invalid_number", f"Invalid tenure '{raw_tenure}'; expected integer >= 0.")
                    )
                    row_valid = False
                else:
                    payload["tenure"] = parsed_tenure

            # SeniorCitizen
            raw_sc = str(row["SeniorCitizen"])
            if _is_missing_cell(raw_sc):
                missing_issues.append(CellIssue(row_num, "SeniorCitizen", "missing", "Missing SeniorCitizen value."))
                row_valid = False
            else:
                parsed_sc = _parse_strict_int(raw_sc)
                if parsed_sc not in (0, 1):
                    invalid_issues.append(
                        CellIssue(row_num, "SeniorCitizen", "invalid_number", f"Invalid SeniorCitizen '{raw_sc}'; expected 0 or 1.")
                    )
                    row_valid = False
                else:
                    payload["SeniorCitizen"] = parsed_sc

            # MonthlyCharges
            raw_mc = str(row["MonthlyCharges"])
            if _is_missing_cell(raw_mc):
                missing_issues.append(CellIssue(row_num, "MonthlyCharges", "missing", "Missing MonthlyCharges value."))
                row_valid = False
            else:
                parsed_mc = _parse_finite_float(raw_mc)
                if parsed_mc is None or parsed_mc <= 0.0:
                    invalid_issues.append(
                        CellIssue(row_num, "MonthlyCharges", "invalid_number", f"Invalid MonthlyCharges '{raw_mc}'; expected number > 0.")
                    )
                    row_valid = False
                else:
                    payload["MonthlyCharges"] = parsed_mc

            # TotalCharges (blank permitted ONLY when tenure == 0, matching CustomerFeaturesRequest)
            raw_tc = str(row["TotalCharges"])
            if _is_missing_cell(raw_tc):
                if parsed_tenure == 0:
                    payload["TotalCharges"] = None
                else:
                    missing_issues.append(
                        CellIssue(
                            row_num,
                            "TotalCharges",
                            "missing",
                            "Missing TotalCharges (blank allowed only when tenure == 0).",
                        )
                    )
                    row_valid = False
            else:
                parsed_tc = _parse_finite_float(raw_tc)
                if parsed_tc is None or parsed_tc < 0.0:
                    invalid_issues.append(
                        CellIssue(row_num, "TotalCharges", "invalid_number", f"Invalid TotalCharges '{raw_tc}'; expected number >= 0.")
                    )
                    row_valid = False
                else:
                    payload["TotalCharges"] = parsed_tc

            # Categorical columns validated strictly against authoritative /model/info vocabularies
            for col in expected_list:
                if col in _NUMERICAL_COLUMNS:
                    continue
                raw_cat = str(row[col])
                if _is_missing_cell(raw_cat):
                    missing_issues.append(CellIssue(row_num, col, "missing", f"Missing {col} value."))
                    row_valid = False
                elif raw_cat not in cat_sets.get(col, set()):
                    invalid_issues.append(
                        CellIssue(
                            row_num,
                            col,
                            "unexpected_category",
                            f"Unsupported value '{raw_cat}' for {col}; allowed: {list(categorical_vocabularies.get(col, []))}.",
                        )
                    )
                    row_valid = False
                else:
                    payload[col] = raw_cat

            if row_valid:
                records.append({col: payload[col] for col in expected_list})

    is_valid = (
        schema_columns_ok
        and not missing_issues
        and not invalid_issues
        and len(records) == row_count
    )
    estimated_batches = math.ceil(row_count / max_batch_size) if row_count > 0 and max_batch_size > 0 else 0

    return BatchValidationResult(
        is_valid=is_valid,
        row_count=row_count,
        column_count=len(columns),
        has_customer_id=has_customer_id,
        row_references=row_refs,
        customer_ids=tuple(cust_ids),
        detected_features=detected_features,
        missing_columns=missing_columns,
        unexpected_columns=unexpected_columns,
        missing_cell_issues=tuple(missing_issues),
        invalid_value_issues=tuple(invalid_issues),
        duplicate_row_numbers=duplicate_rows,
        duplicate_id_row_numbers=tuple(dup_id_rows),
        oversized_reason=oversized_reason,
        estimated_batches=estimated_batches,
        api_records=tuple(records),
    )


def partition_batches(
    records: Sequence[Mapping[str, Any]],
    max_batch_size: int,
    max_request_body_bytes: int,
) -> list[tuple[int, int, list[dict[str, Any]]]]:
    """Split ordered records into API chunks respecting max record count and byte limit."""
    if not records:
        return []
    safe_byte_cap = max(int(max_request_body_bytes * 0.92), 4096)
    chunks: list[tuple[int, int, list[dict[str, Any]]]] = []
    start_idx = 0
    total = len(records)

    while start_idx < total:
        end_idx = min(start_idx + max_batch_size, total)
        candidate = [dict(r) for r in records[start_idx:end_idx]]
        encoded_len = len(json.dumps({"records": candidate}, separators=(",", ":")).encode("utf-8"))
        while encoded_len > safe_byte_cap and len(candidate) > 1:
            half = max(1, len(candidate) // 2)
            candidate = candidate[:half]
            encoded_len = len(json.dumps({"records": candidate}, separators=(",", ":")).encode("utf-8"))
        actual_end = start_idx + len(candidate)
        chunks.append((start_idx, actual_end, candidate))
        start_idx = actual_end

    return chunks


def summarize_predictions(
    predictions: Sequence[Mapping[str, Any]],
    *,
    total_submitted: int,
    succeeded_count: int,
    failed_count: int,
    applied_threshold: float,
) -> BatchSummaryStats:
    """Compute and verify summary statistics strictly from returned API predictions."""
    churn_count = sum(1 for p in predictions if int(p["predicted_class"]) == 1)
    retention_count = len(predictions) - churn_count
    risk_counts = {"High": 0, "Moderate": 0, "Low": 0}
    for p in predictions:
        tier = str(p["risk_category"])
        if tier in risk_counts:
            risk_counts[tier] += 1

    mean_prob = (
        sum(float(p["churn_probability"]) for p in predictions) / len(predictions)
        if predictions
        else 0.0
    )

    return BatchSummaryStats(
        total_submitted=total_submitted,
        succeeded_count=succeeded_count,
        failed_count=failed_count,
        predicted_churn_count=churn_count,
        predicted_retention_count=retention_count,
        high_risk_count=risk_counts["High"],
        moderate_risk_count=risk_counts["Moderate"],
        low_risk_count=risk_counts["Low"],
        mean_churn_probability=round(mean_prob, 6),
        applied_threshold=float(applied_threshold),
    )


def submit_batch_predictions(
    api_client: ChurnApiClient,
    records: Sequence[Mapping[str, Any]],
    threshold: float,
    max_batch_size: int,
    max_request_body_bytes: int,
) -> BatchSubmissionResult:
    """Submit validated records in ordered chunks to POST /api/v1/predict/batch."""
    total_submitted = len(records)
    if total_submitted == 0:
        return BatchSubmissionResult(
            ok=False,
            predictions=(),
            summary=None,
            total_submitted=0,
            succeeded_count=0,
            failed_count=0,
            total_batches=0,
            error_code="EMPTY_BATCH",
            error_message="No valid customer records available to submit.",
        )

    chunks = partition_batches(records, max_batch_size=max_batch_size, max_request_body_bytes=max_request_body_bytes)
    total_batches = len(chunks)
    collected: list[dict[str, Any]] = []

    for batch_num, (start_idx, end_idx, chunk) in enumerate(chunks, start=1):
        res = api_client.predict_batch(chunk, threshold=float(threshold))
        if not res.ok or res.data is None:
            succeeded_so_far = len(collected)
            return BatchSubmissionResult(
                ok=False,
                predictions=(),
                summary=None,
                total_submitted=total_submitted,
                succeeded_count=succeeded_so_far,
                failed_count=total_submitted - succeeded_so_far,
                total_batches=total_batches,
                failed_batch_number=batch_num,
                failed_row_range=(start_idx + 1, end_idx),
                error_code=res.error_code or "BATCH_REQUEST_FAILED",
                error_message=res.error_message or "Batch prediction request failed.",
                error_details=res.error_details,
            )

        ordered_items = sorted(res.data["predictions"], key=lambda item: int(item["index"]))
        if len(ordered_items) != len(chunk):
            succeeded_so_far = len(collected)
            return BatchSubmissionResult(
                ok=False,
                predictions=(),
                summary=None,
                total_submitted=total_submitted,
                succeeded_count=succeeded_so_far,
                failed_count=total_submitted - succeeded_so_far,
                total_batches=total_batches,
                failed_batch_number=batch_num,
                failed_row_range=(start_idx + 1, end_idx),
                error_code="INVALID_RESPONSE",
                error_message="API returned a different number of predictions than submitted.",
            )

        for local_idx, item in enumerate(ordered_items):
            if int(item["index"]) != local_idx:
                succeeded_so_far = len(collected)
                return BatchSubmissionResult(
                    ok=False,
                    predictions=(),
                    summary=None,
                    total_submitted=total_submitted,
                    succeeded_count=succeeded_so_far,
                    failed_count=total_submitted - succeeded_so_far,
                    total_batches=total_batches,
                    failed_batch_number=batch_num,
                    failed_row_range=(start_idx + 1, end_idx),
                    error_code="INVALID_RESPONSE",
                    error_message="API prediction indices did not align cleanly with input order.",
                )
            collected.append(
                {
                    "index": start_idx + local_idx,
                    "churn_probability": float(item["churn_probability"]),
                    "predicted_class": int(item["predicted_class"]),
                    "risk_category": str(item["risk_category"]),
                    "threshold": float(item["threshold"]),
                }
            )

    summary = summarize_predictions(
        collected,
        total_submitted=total_submitted,
        succeeded_count=len(collected),
        failed_count=0,
        applied_threshold=float(threshold),
    )
    return BatchSubmissionResult(
        ok=True,
        predictions=tuple(collected),
        summary=summary,
        total_submitted=total_submitted,
        succeeded_count=len(collected),
        failed_count=0,
        total_batches=total_batches,
    )


def build_results_table_dataframe(
    validation: BatchValidationResult,
    submission: BatchSubmissionResult,
) -> pd.DataFrame:
    """Build exact API-aligned display results table preserving original row order."""
    rows: list[dict[str, Any]] = []
    for pred in submission.predictions:
        idx = int(pred["index"])
        cust_id = validation.customer_ids[idx]
        ref = cust_id if cust_id is not None else validation.row_references[idx]
        rows.append(
            {
                "row_reference": validation.row_references[idx],
                "customer_reference": ref,
                "churn_probability": round(float(pred["churn_probability"]), 6),
                "predicted_class": int(pred["predicted_class"]),
                "predicted_label": "Predicted Churn (1)" if int(pred["predicted_class"]) == 1 else "Predicted Retention (0)",
                "risk_category": str(pred["risk_category"]),
                "applied_threshold": float(pred["threshold"]),
            }
        )
    return pd.DataFrame(rows)


def filter_results_dataframe(
    results_df: pd.DataFrame,
    *,
    risk_filters: Sequence[str],
    outcome_filter: str,
) -> pd.DataFrame:
    """Filter batch prediction results table by risk category and predicted outcome."""
    filtered = results_df.copy()
    if risk_filters:
        filtered = filtered[filtered["risk_category"].isin(list(risk_filters))]
    if outcome_filter == "Predicted Churn (1)":
        filtered = filtered[filtered["predicted_class"] == 1]
    elif outcome_filter == "Predicted Retention (0)":
        filtered = filtered[filtered["predicted_class"] == 0]
    return filtered.reset_index(drop=True)


def build_group_summary_dataframe(results_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize predicted customer groups by risk tier without fabricating outcomes."""
    total = len(results_df)
    rows: list[dict[str, Any]] = []
    for tier in ("High", "Moderate", "Low"):
        sub = results_df[results_df["risk_category"] == tier]
        count = len(sub)
        share_pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        mean_prob = round(float(sub["churn_probability"].mean()), 4) if count > 0 else 0.0
        churn_flagged = int((sub["predicted_class"] == 1).sum()) if count > 0 else 0
        rows.append(
            {
                "Risk Category": tier,
                "Customers": count,
                "Share (%)": share_pct,
                "Predicted Churn Count": churn_flagged,
                "Mean Predicted Probability": mean_prob,
            }
        )
    return pd.DataFrame(rows)


def build_download_dataframe(
    raw_df: pd.DataFrame,
    validation: BatchValidationResult,
    submission: BatchSubmissionResult,
) -> pd.DataFrame:
    """Assemble downloadable CSV preserving original inputs, order, and API predictions."""
    out = pd.DataFrame({"row_reference": list(validation.row_references)})
    for col in raw_df.columns:
        out[str(col)] = raw_df[col].tolist()

    ordered_preds = sorted(submission.predictions, key=lambda item: int(item["index"]))
    out["churn_probability"] = [round(float(p["churn_probability"]), 6) for p in ordered_preds]
    out["predicted_class"] = [int(p["predicted_class"]) for p in ordered_preds]
    out["risk_category"] = [str(p["risk_category"]) for p in ordered_preds]
    out["applied_threshold"] = [float(p["threshold"]) for p in ordered_preds]
    return out


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize export DataFrame to UTF-8 CSV bytes without index column."""
    return df.to_csv(index=False).encode("utf-8")
