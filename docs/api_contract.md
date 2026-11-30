# Model Serving API Contract

**Project:** Customer Churn Prediction & Retention Intelligence<br>
**API Version:** `v1` (Base Prefix: `/api/v1`)<br>
**Model Artifact:** `models/selected_model.joblib` (`CalibratedClassifierCV` + `xgboost` + `isotonic` calibration)<br>
**Primary Threshold:** `0.31` | **Documented Alternatives:** `0.50`, `0.26`<br>

> **Contract Note:** Reflects the implemented FastAPI schemas in `api/schemas/request.py` and `api/schemas/response.py`. Input schemas mirror the exact 19 untransformed features in `selected_model.joblib.feature_names_in_`; `customerID` is excluded and no synthetic input fields are added.

---

## 1. Response Envelope Conventions

### Success Response
Every `2xx` response uses the standard envelope:
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {}
}
```

### Error Response
Every `4xx`/`5xx` response uses a consistent structure without stack traces or internal system details:
```json
{
  "status_code": 422,
  "isSuccess": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed.",
    "details": [
      {
        "field": "Contract",
        "reason": "Input should be 'Month-to-month', 'One year' or 'Two year'"
      }
    ]
  }
}
```

Standard Error Codes:
- `400 BAD_REQUEST`: Malformed JSON or unsupported threshold value.
- `413 PAYLOAD_TOO_LARGE`: Request body exceeds configured limit (`1 MB`) or batch exceeds `1,000` records.
- `422 VALIDATION_ERROR`: Missing required fields, invalid types/ranges, invalid category value, or `TotalCharges` missing when `tenure > 0`.
- `500 INTERNAL_ERROR`: Unexpected server error (generic message only; full detail logged internally).
- `503 MODEL_UNAVAILABLE`: Selected model failed startup load or SHA-256 integrity check.

---

## 2. Canonical Customer Feature Schema (`CustomerFeatures`, 19 Fields)

| Field | JSON Type | Constraints / Allowed Values | Notes |
|---|---|---|---|
| `gender` | `string` | `"Female"`, `"Male"` | Required |
| `SeniorCitizen` | `integer` | `0`, `1` | Required binary indicator |
| `Partner` | `string` | `"No"`, `"Yes"` | Required |
| `Dependents` | `string` | `"No"`, `"Yes"` | Required |
| `tenure` | `integer` | `>= 0` | Months with provider |
| `PhoneService` | `string` | `"No"`, `"Yes"` | Required |
| `MultipleLines` | `string` | `"No"`, `"No phone service"`, `"Yes"` | Required |
| `InternetService` | `string` | `"DSL"`, `"Fiber optic"`, `"No"` | Required |
| `OnlineSecurity` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `OnlineBackup` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `DeviceProtection` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `TechSupport` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `StreamingTV` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `StreamingMovies` | `string` | `"No"`, `"No internet service"`, `"Yes"` | Required |
| `Contract` | `string` | `"Month-to-month"`, `"One year"`, `"Two year"` | Required |
| `PaperlessBilling` | `string` | `"No"`, `"Yes"` | Required |
| `PaymentMethod` | `string` | `"Bank transfer (automatic)"`, `"Credit card (automatic)"`, `"Electronic check"`, `"Mailed check"` | Required |
| `MonthlyCharges` | `number` | `> 0` | Required |
| `TotalCharges` | `number \| null` | `>= 0`; `null` allowed **only** when `tenure == 0` (normalized to `0.0`) | Required unless `tenure == 0` |

---

## 3. Endpoint Specifications

### 3.1 Health Check
- **Method & Path:** `GET /api/v1/health`
- **Request:** None.
- **Response (`200 OK`):**
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "api_status": "ok",
    "model_loaded": true,
    "service_status": "healthy"
  }
}
```
- **Error Responses:** `503 MODEL_UNAVAILABLE` when the model is not loaded or startup validation fails.

---

### 3.2 Model Information
- **Method & Path:** `GET /api/v1/model/info`
- **Request:** None.
- **Response (`200 OK`):**
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "model_name": "xgboost",
    "model_type": "CalibratedClassifierCV",
    "calibration_method": "isotonic",
    "artifact_id": "89eb05361fa18c5f",
    "expected_feature_count": 19,
    "expected_features": [
      "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
      "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
      "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
      "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
      "MonthlyCharges", "TotalCharges"
    ],
    "categorical_vocabularies": {
      "gender": ["Female", "Male"]
    },
    "primary_threshold": 0.31,
    "supported_thresholds": [0.31, 0.5, 0.26]
  }
}
```
*(In practice `categorical_vocabularies` includes all 15 categorical predictor vocabularies extracted from `OneHotEncoder.categories_`.)*
- **Error Responses:** `503 MODEL_UNAVAILABLE`.

---

### 3.3 Single-Customer Prediction
- **Method & Path:** `POST /api/v1/predict`
- **Optional Query Parameter:** `threshold` (`float`, optional, default `0.31`, allowed values `{0.31, 0.50, 0.26}`)
- **Request Body:** Single `CustomerFeatures` object (exact 19 fields).
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "Yes",
  "MultipleLines": "Yes",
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
  "MonthlyCharges": 95.1,
  "TotalCharges": 95.1
}
```
- **Response (`200 OK`):**
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "churn_probability": 1.0,
    "predicted_class": 1,
    "risk_category": "High",
    "threshold": 0.31
  }
}
```
- **Validation Rules & Errors:**
  - `422 VALIDATION_ERROR`: Extra unknown fields rejected (`extra="forbid"`), invalid categorical enum, negative `tenure`/`MonthlyCharges`/`TotalCharges`, `TotalCharges` null when `tenure > 0`, or `threshold` outside `{0.31, 0.50, 0.26}`.
  - `500 INTERNAL_ERROR` / `503 MODEL_UNAVAILABLE`.

---

### 3.4 Batch Customer Prediction
- **Method & Path:** `POST /api/v1/predict/batch`
- **Optional Query Parameter:** `threshold` (`float`, optional, default `0.31`, allowed values `{0.31, 0.50, 0.26}`)
- **Request Body:**
```json
{
  "records": [
    {
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "No",
      "Dependents": "No",
      "tenure": 1,
      "PhoneService": "Yes",
      "MultipleLines": "Yes",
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
      "MonthlyCharges": 95.1,
      "TotalCharges": 95.1
    },
    {
      "gender": "Male",
      "SeniorCitizen": 0,
      "Partner": "Yes",
      "Dependents": "Yes",
      "tenure": 72,
      "PhoneService": "No",
      "MultipleLines": "No phone service",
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
      "MonthlyCharges": 45.2,
      "TotalCharges": 3254.4
    }
  ]
}
```
- **Response (`200 OK`):** Predictions returned in exact input order (`index: 0..N-1`) from one vectorized `predict_proba` call.
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "count": 2,
    "threshold": 0.31,
    "summary": {
      "predicted_churn_count": 1,
      "risk_category_counts": {
        "High": 1,
        "Moderate": 0,
        "Low": 1
      }
    },
    "predictions": [
      {
        "index": 0,
        "churn_probability": 1.0,
        "predicted_class": 1,
        "risk_category": "High",
        "threshold": 0.31
      },
      {
        "index": 1,
        "churn_probability": 0.0089,
        "predicted_class": 0,
        "risk_category": "Low",
        "threshold": 0.31
      }
    ]
  }
}
```
- **Validation Rules & Errors:**
  - `records` length must be `1 <= len(records) <= 1000`.
  - `422 VALIDATION_ERROR`: Empty `records` list or invalid element schema.
  - `413 PAYLOAD_TOO_LARGE`: More than `1,000` records or body > `1 MB`.

---

### 3.5 Single-Customer Prediction Explanation
- **Method & Path:** `POST /api/v1/explain`
- **Optional Query Parameters:**
  - `threshold` (`float`, optional, default `0.31`, allowed values `{0.31, 0.50, 0.26}`)
  - `top_k` (`integer`, optional, default `8`, range `1..19`)
- **Request Body:** Single `CustomerFeatures` object (same 19-field schema as `POST /api/v1/predict`).
- **Response (`200 OK`):**
```json
{
  "status_code": 200,
  "isSuccess": true,
  "data": {
    "prediction": {
      "churn_probability": 1.0,
      "predicted_class": 1,
      "risk_category": "High",
      "threshold": 0.31
    },
    "explanation": {
      "method": "TreeSHAP",
      "output_space": "raw_log_odds",
      "calibrated_probability_explanation": false,
      "explanation_scope": "Underlying XGBoost raw-margin feature contributions; not direct explanations of isotonic-calibrated probabilities.",
      "base_log_odds": 0.045846,
      "total_raw_log_odds": 2.626521,
      "top_features": [
        {
          "feature": "Contract",
          "contribution": 0.713421,
          "direction": "increases_churn_score"
        },
        {
          "feature": "tenure",
          "contribution": 0.538754,
          "direction": "increases_churn_score"
        }
      ]
    }
  }
}
```
- **Sign Convention & Direction Rules:**
  - `contribution > 0` → `direction: "increases_churn_score"` (pushes raw XGBoost ensemble log-odds higher)
  - `contribution < 0` → `direction: "decreases_churn_score"` (pushes raw XGBoost ensemble log-odds lower)
  - `contribution == 0` → `direction: "neutral"`
- **Validation Rules & Errors:** `422 VALIDATION_ERROR` for invalid feature schema, `threshold` outside `{0.31, 0.50, 0.26}`, or `top_k` outside `1..19`; `413 PAYLOAD_TOO_LARGE` for oversized payloads; `500 PREDICTION_ERROR` / `503 MODEL_UNAVAILABLE`.
