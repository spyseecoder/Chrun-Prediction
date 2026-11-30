"""Reusable HTTPX client for communicating exclusively with the FastAPI service."""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import httpx


@dataclass(frozen=True)
class ApiResult:
    """Normalized client result handling valid envelopes, API errors, and transport faults."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] | None
    error_code: str | None = None
    error_message: str | None = None
    error_details: list[dict[str, Any]] | None = None


class ChurnApiClient:
    """Synchronous HTTPX client enforcing FastAPI response envelope validation."""

    def __init__(
        self,
        base_url: str,
        timeout_sec: float = 15.0,
        explain_timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = float(timeout_sec)
        self._explain_timeout_sec = float(explain_timeout_sec)
        self._external_client = client

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> ApiResult:
        req_timeout = self._timeout_sec if timeout is None else float(timeout)
        try:
            if self._external_client is not None:
                response = self._external_client.request(
                    method=method,
                    url=path,
                    json=json_body,
                    params=params,
                    timeout=req_timeout,
                )
            else:
                with httpx.Client(base_url=self._base_url, timeout=req_timeout) as client:
                    response = client.request(
                        method=method,
                        url=path,
                        json=json_body,
                        params=params,
                    )
        except httpx.TimeoutException:
            return ApiResult(
                ok=False,
                status_code=None,
                data=None,
                error_code="REQUEST_TIMEOUT",
                error_message=f"API request timed out after {req_timeout:.1f}s.",
            )
        except httpx.ConnectError:
            return ApiResult(
                ok=False,
                status_code=None,
                data=None,
                error_code="API_UNAVAILABLE",
                error_message="Unable to connect to the prediction API service.",
            )
        except httpx.HTTPError:
            return ApiResult(
                ok=False,
                status_code=None,
                data=None,
                error_code="HTTP_TRANSPORT_ERROR",
                error_message="An HTTP transport error occurred while contacting the API.",
            )

        return self._parse_envelope(response)

    @staticmethod
    def _parse_envelope(response: httpx.Response) -> ApiResult:
        """Validate standard FastAPI response envelope {status_code, isSuccess, data|error}."""
        try:
            payload = response.json()
        except ValueError:
            return ApiResult(
                ok=False,
                status_code=response.status_code,
                data=None,
                error_code="INVALID_RESPONSE",
                error_message="API returned non-JSON response content.",
            )

        if not isinstance(payload, dict) or "isSuccess" not in payload or "status_code" not in payload:
            return ApiResult(
                ok=False,
                status_code=response.status_code,
                data=None,
                error_code="INVALID_ENVELOPE",
                error_message="API response did not match the expected contract envelope.",
            )

        is_success = payload.get("isSuccess")
        if is_success is True and isinstance(payload.get("data"), dict):
            return ApiResult(
                ok=True,
                status_code=int(payload["status_code"]),
                data=payload["data"],
            )

        if is_success is False and isinstance(payload.get("error"), dict):
            err = payload["error"]
            return ApiResult(
                ok=False,
                status_code=int(payload["status_code"]),
                data=None,
                error_code=str(err.get("code", "API_ERROR")),
                error_message=str(err.get("message", "API returned an error.")),
                error_details=err.get("details"),
            )

        return ApiResult(
            ok=False,
            status_code=response.status_code,
            data=None,
            error_code="INVALID_ENVELOPE",
            error_message="API response envelope fields were malformed.",
        )

    def health_check(self) -> ApiResult:
        """Query GET /api/v1/health."""
        return self._request("GET", "/api/v1/health")

    def get_model_info(self) -> ApiResult:
        """Query GET /api/v1/model/info."""
        return self._request("GET", "/api/v1/model/info")

    def predict_single(
        self,
        record: Mapping[str, Any],
        threshold: float | None = None,
    ) -> ApiResult:
        """Query POST /api/v1/predict and verify expected prediction keys."""
        params = {"threshold": threshold} if threshold is not None else None
        res = self._request("POST", "/api/v1/predict", json_body=dict(record), params=params)
        if res.ok and res.data is not None:
            required = {"churn_probability", "predicted_class", "risk_category", "threshold"}
            if not required.issubset(res.data.keys()):
                return ApiResult(
                    ok=False,
                    status_code=res.status_code,
                    data=None,
                    error_code="INVALID_ENVELOPE",
                    error_message="Prediction response omitted required prediction fields.",
                )
        return res

    def predict_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        threshold: float | None = None,
    ) -> ApiResult:
        """Query POST /api/v1/predict/batch and validate ordered response contract."""
        params = {"threshold": threshold} if threshold is not None else None
        res = self._request(
            "POST",
            "/api/v1/predict/batch",
            json_body={"records": [dict(r) for r in records]},
            params=params,
        )
        if res.ok and res.data is not None:
            required_top = {"count", "threshold", "summary", "predictions"}
            preds = res.data.get("predictions")
            summary = res.data.get("summary")
            if (
                not required_top.issubset(res.data.keys())
                or not isinstance(preds, list)
                or not isinstance(summary, dict)
            ):
                return ApiResult(
                    ok=False,
                    status_code=res.status_code,
                    data=None,
                    error_code="INVALID_ENVELOPE",
                    error_message="Batch prediction response omitted required batch fields.",
                )

            expected_count = len(records)
            if int(res.data["count"]) != expected_count or len(preds) != expected_count:
                return ApiResult(
                    ok=False,
                    status_code=res.status_code,
                    data=None,
                    error_code="INVALID_ENVELOPE",
                    error_message=(
                        f"Batch prediction count mismatch: expected {expected_count}, "
                        f"received {len(preds)} items (count={res.data.get('count')})."
                    ),
                )

            item_required = {"index", "churn_probability", "predicted_class", "risk_category", "threshold"}
            seen_indices: set[int] = set()
            for item in preds:
                if not isinstance(item, dict) or not item_required.issubset(item.keys()):
                    return ApiResult(
                        ok=False,
                        status_code=res.status_code,
                        data=None,
                        error_code="INVALID_ENVELOPE",
                        error_message="A batch prediction item omitted required prediction fields.",
                    )
                idx = int(item["index"])
                if idx < 0 or idx >= expected_count or idx in seen_indices:
                    return ApiResult(
                        ok=False,
                        status_code=res.status_code,
                        data=None,
                        error_code="INVALID_ENVELOPE",
                        error_message="Batch prediction response contained invalid or duplicate item indices.",
                    )
                seen_indices.add(idx)

            if "predicted_churn_count" not in summary or not isinstance(summary.get("risk_category_counts"), dict):
                return ApiResult(
                    ok=False,
                    status_code=res.status_code,
                    data=None,
                    error_code="INVALID_ENVELOPE",
                    error_message="Batch prediction summary omitted required aggregate counts.",
                )
        return res

    def explain_single(
        self,
        record: Mapping[str, Any],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> ApiResult:
        """Query POST /api/v1/explain and verify expected prediction + explanation keys."""
        params: dict[str, Any] = {}
        if threshold is not None:
            params["threshold"] = threshold
        if top_k is not None:
            params["top_k"] = top_k
        res = self._request(
            "POST",
            "/api/v1/explain",
            json_body=dict(record),
            params=params or None,
            timeout=self._explain_timeout_sec,
        )
        if res.ok and res.data is not None:
            pred = res.data.get("prediction")
            expl = res.data.get("explanation")
            if not isinstance(pred, dict) or not isinstance(expl, dict) or not isinstance(expl.get("top_features"), list):
                return ApiResult(
                    ok=False,
                    status_code=res.status_code,
                    data=None,
                    error_code="INVALID_ENVELOPE",
                    error_message="Explanation response omitted required prediction or explanation fields.",
                )
        return res
