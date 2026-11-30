"""Session-state helpers for Customer Prediction and Explainability persistence."""

from typing import Any, MutableMapping

STATE_FORM_VALUES = "customer_form_values"
STATE_THRESHOLD = "selected_threshold"
STATE_SUBMITTED_PAYLOAD = "last_submitted_payload"
STATE_SUBMITTED_THRESHOLD = "last_submitted_threshold"
STATE_PREDICTION_RESULT = "prediction_result"
STATE_EXPLANATION_RESULT = "explanation_result"
STATE_EXPLANATION_TOP_K = "explanation_top_k"
STATE_FORM_RESET_COUNTER = "customer_form_reset_counter"


def initialize_prediction_state(
    state: MutableMapping[str, Any],
    feature_names: tuple[str, ...] | list[str],
    default_threshold: float,
    default_top_k: int = 8,
) -> None:
    """Initialize missing session-state keys without overwriting persisted selections."""
    if STATE_FORM_VALUES not in state or not isinstance(state[STATE_FORM_VALUES], dict):
        state[STATE_FORM_VALUES] = {col: None for col in feature_names}
    if STATE_THRESHOLD not in state:
        state[STATE_THRESHOLD] = float(default_threshold)
    if STATE_SUBMITTED_PAYLOAD not in state:
        state[STATE_SUBMITTED_PAYLOAD] = None
    if STATE_SUBMITTED_THRESHOLD not in state:
        state[STATE_SUBMITTED_THRESHOLD] = None
    if STATE_PREDICTION_RESULT not in state:
        state[STATE_PREDICTION_RESULT] = None
    if STATE_EXPLANATION_RESULT not in state:
        state[STATE_EXPLANATION_RESULT] = None
    if STATE_EXPLANATION_TOP_K not in state:
        state[STATE_EXPLANATION_TOP_K] = int(default_top_k)
    if STATE_FORM_RESET_COUNTER not in state:
        state[STATE_FORM_RESET_COUNTER] = 0


def invalidate_stale_results(
    state: MutableMapping[str, Any],
    current_payload: dict[str, Any] | None,
    current_threshold: float,
) -> bool:
    """Clear cached prediction/explanation if inputs or threshold changed.

    Returns True when any stale result was cleared.
    """
    last_payload = state.get(STATE_SUBMITTED_PAYLOAD)
    last_thresh = state.get(STATE_SUBMITTED_THRESHOLD)

    if last_payload is None:
        return False

    inputs_changed = current_payload != last_payload
    thresh_changed = last_thresh is None or abs(float(current_threshold) - float(last_thresh)) > 1e-9

    if inputs_changed or thresh_changed:
        state[STATE_PREDICTION_RESULT] = None
        state[STATE_EXPLANATION_RESULT] = None
        state[STATE_SUBMITTED_PAYLOAD] = None
        state[STATE_SUBMITTED_THRESHOLD] = None
        return True
    return False


def store_prediction_result(
    state: MutableMapping[str, Any],
    payload: dict[str, Any],
    threshold: float,
    prediction_data: dict[str, Any],
) -> None:
    """Persist prediction output and invalidate any previous explanation for another input."""
    prev_payload = state.get(STATE_SUBMITTED_PAYLOAD)
    prev_thresh = state.get(STATE_SUBMITTED_THRESHOLD)
    if prev_payload != payload or prev_thresh != float(threshold):
        state[STATE_EXPLANATION_RESULT] = None

    state[STATE_SUBMITTED_PAYLOAD] = dict(payload)
    state[STATE_SUBMITTED_THRESHOLD] = float(threshold)
    state[STATE_PREDICTION_RESULT] = dict(prediction_data)


def store_explanation_result(
    state: MutableMapping[str, Any],
    explanation_data: dict[str, Any],
    top_k: int,
) -> None:
    """Persist explanation output and update synchronized prediction data."""
    state[STATE_EXPLANATION_RESULT] = dict(explanation_data)
    state[STATE_EXPLANATION_TOP_K] = int(top_k)
    if isinstance(explanation_data.get("prediction"), dict):
        state[STATE_PREDICTION_RESULT] = dict(explanation_data["prediction"])


def reset_prediction_state(
    state: MutableMapping[str, Any],
    feature_names: tuple[str, ...] | list[str],
    default_threshold: float,
    default_top_k: int = 8,
) -> None:
    """Reset form inputs, threshold, and cached prediction/explanation state."""
    state[STATE_FORM_VALUES] = {col: None for col in feature_names}
    state[STATE_THRESHOLD] = float(default_threshold)
    state[STATE_SUBMITTED_PAYLOAD] = None
    state[STATE_SUBMITTED_THRESHOLD] = None
    state[STATE_PREDICTION_RESULT] = None
    state[STATE_EXPLANATION_RESULT] = None
    state[STATE_EXPLANATION_TOP_K] = int(default_top_k)
    state[STATE_FORM_RESET_COUNTER] = int(state.get(STATE_FORM_RESET_COUNTER, 0)) + 1


STATE_BATCH_THRESHOLD = "batch_selected_threshold"
STATE_BATCH_DATASET_SIG = "batch_dataset_signature"
STATE_BATCH_FILENAME = "batch_filename"
STATE_BATCH_FILE_SIZE = "batch_file_size"
STATE_BATCH_RAW_DF = "batch_raw_df"
STATE_BATCH_VALIDATION = "batch_validation_result"
STATE_BATCH_SUBMISSION = "batch_submission_result"
STATE_BATCH_RESULT_THRESHOLD = "batch_result_threshold"
STATE_BATCH_RESULT_SIG = "batch_result_signature"
STATE_BATCH_UPLOADER_KEY = "batch_uploader_key"


def initialize_batch_state(
    state: MutableMapping[str, Any],
    default_threshold: float,
) -> None:
    """Initialize batch dashboard session-state keys without overwriting active data."""
    if STATE_BATCH_THRESHOLD not in state:
        state[STATE_BATCH_THRESHOLD] = float(default_threshold)
    if STATE_BATCH_UPLOADER_KEY not in state:
        state[STATE_BATCH_UPLOADER_KEY] = 0
    for key in (
        STATE_BATCH_DATASET_SIG,
        STATE_BATCH_FILENAME,
        STATE_BATCH_FILE_SIZE,
        STATE_BATCH_RAW_DF,
        STATE_BATCH_VALIDATION,
        STATE_BATCH_SUBMISSION,
        STATE_BATCH_RESULT_THRESHOLD,
        STATE_BATCH_RESULT_SIG,
    ):
        if key not in state:
            state[key] = None


def store_uploaded_batch_dataset(
    state: MutableMapping[str, Any],
    *,
    dataset_signature: str,
    filename: str,
    file_size_bytes: int,
    raw_df: Any,
    validation_result: Any,
) -> bool:
    """Persist uploaded dataset and clear stale results if dataset content changed."""
    changed = state.get(STATE_BATCH_DATASET_SIG) != dataset_signature
    state[STATE_BATCH_DATASET_SIG] = dataset_signature
    state[STATE_BATCH_FILENAME] = filename
    state[STATE_BATCH_FILE_SIZE] = int(file_size_bytes)
    state[STATE_BATCH_RAW_DF] = raw_df
    state[STATE_BATCH_VALIDATION] = validation_result
    if changed:
        state[STATE_BATCH_SUBMISSION] = None
        state[STATE_BATCH_RESULT_THRESHOLD] = None
        state[STATE_BATCH_RESULT_SIG] = None
    return changed


def invalidate_stale_batch_results(
    state: MutableMapping[str, Any],
    *,
    current_signature: str | None,
    current_threshold: float,
) -> bool:
    """Clear batch prediction results when uploaded dataset or threshold changes."""
    if state.get(STATE_BATCH_SUBMISSION) is None:
        return False

    res_sig = state.get(STATE_BATCH_RESULT_SIG)
    res_thresh = state.get(STATE_BATCH_RESULT_THRESHOLD)
    sig_changed = current_signature is None or res_sig != current_signature
    thresh_changed = res_thresh is None or abs(float(current_threshold) - float(res_thresh)) > 1e-9

    if sig_changed or thresh_changed:
        state[STATE_BATCH_SUBMISSION] = None
        state[STATE_BATCH_RESULT_THRESHOLD] = None
        state[STATE_BATCH_RESULT_SIG] = None
        return True
    return False


def store_batch_submission_result(
    state: MutableMapping[str, Any],
    *,
    dataset_signature: str,
    threshold: float,
    submission_result: Any,
) -> None:
    """Persist completed or failed batch submission output in session state."""
    state[STATE_BATCH_SUBMISSION] = submission_result
    state[STATE_BATCH_RESULT_THRESHOLD] = float(threshold)
    state[STATE_BATCH_RESULT_SIG] = dataset_signature


def reset_batch_state(
    state: MutableMapping[str, Any],
    default_threshold: float,
) -> None:
    """Clear uploaded batch dataset, validation metadata, and prediction results."""
    state[STATE_BATCH_THRESHOLD] = float(default_threshold)
    state[STATE_BATCH_DATASET_SIG] = None
    state[STATE_BATCH_FILENAME] = None
    state[STATE_BATCH_FILE_SIZE] = None
    state[STATE_BATCH_RAW_DF] = None
    state[STATE_BATCH_VALIDATION] = None
    state[STATE_BATCH_SUBMISSION] = None
    state[STATE_BATCH_RESULT_THRESHOLD] = None
    state[STATE_BATCH_RESULT_SIG] = None
    state[STATE_BATCH_UPLOADER_KEY] = int(state.get(STATE_BATCH_UPLOADER_KEY, 0)) + 1
