"""Pydantic request schemas aligned with the 19 frozen model input features."""

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _reject_bool_for_number(value: Any) -> Any:
    """Reject boolean values before numeric Pydantic coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not permitted for numeric fields.")
    return value


def _validate_finite_float(value: Any) -> Any:
    """Reject booleans and non-finite floating-point values."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not permitted for numeric fields.")
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        raise ValueError("Numeric values must be finite.")
    return value


StrictNonBoolInt = Annotated[int, BeforeValidator(_reject_bool_for_number)]
FiniteFloat = Annotated[float, BeforeValidator(_validate_finite_float)]
YesNo = Literal["No", "Yes"]
InternetAddon = Literal["No", "No internet service", "Yes"]


class CustomerFeaturesRequest(BaseModel):
    """Exact 19-feature customer payload required by the frozen churn model."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
                "TotalCharges": 95.1,
            }
        },
    )

    gender: Literal["Female", "Male"] = Field(description="Customer gender category.")
    SeniorCitizen: Annotated[Literal[0, 1], BeforeValidator(_reject_bool_for_number)] = Field(
        description="Binary senior citizen indicator (0 or 1)."
    )
    Partner: YesNo = Field(description="Whether the customer has a partner.")
    Dependents: YesNo = Field(description="Whether the customer has dependents.")
    tenure: StrictNonBoolInt = Field(ge=0, description="Number of months with the provider (>= 0).")
    PhoneService: YesNo = Field(description="Whether the customer has phone service.")
    MultipleLines: Literal["No", "No phone service", "Yes"] = Field(
        description="Whether the customer has multiple phone lines."
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        description="Customer internet service tier."
    )
    OnlineSecurity: InternetAddon = Field(description="Online security add-on subscription.")
    OnlineBackup: InternetAddon = Field(description="Online backup add-on subscription.")
    DeviceProtection: InternetAddon = Field(description="Device protection add-on subscription.")
    TechSupport: InternetAddon = Field(description="Technical support add-on subscription.")
    StreamingTV: InternetAddon = Field(description="Streaming TV add-on subscription.")
    StreamingMovies: InternetAddon = Field(description="Streaming movies add-on subscription.")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        description="Contract term length."
    )
    PaperlessBilling: YesNo = Field(description="Whether paperless billing is enabled.")
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(description="Customer payment method.")
    MonthlyCharges: FiniteFloat = Field(gt=0.0, description="Monthly charge amount (> 0).")
    TotalCharges: Annotated[float | str | None, BeforeValidator(_validate_finite_float)] = Field(
        description="Cumulative charges (>= 0); blank/null allowed only when tenure == 0."
    )

    @model_validator(mode="after")
    def validate_total_charges(self) -> "CustomerFeaturesRequest":
        """Enforce TotalCharges cleaning parity: blank/null allowed only when tenure == 0."""
        val = self.TotalCharges
        if val is None or (isinstance(val, str) and val.strip() == ""):
            if self.tenure != 0:
                raise ValueError("TotalCharges cannot be blank or null when tenure > 0.")
            self.TotalCharges = 0.0
            return self

        if isinstance(val, str):
            raise ValueError("TotalCharges must be a non-negative number (blank allowed only when tenure == 0).")

        numeric_val = float(val)
        if not math.isfinite(numeric_val) or numeric_val < 0.0:
            raise ValueError("TotalCharges must be a finite non-negative number.")
        self.TotalCharges = numeric_val
        return self


class BatchPredictionRequest(BaseModel):
    """Batch request wrapping an ordered list of customer records."""

    model_config = ConfigDict(extra="forbid")

    records: list[CustomerFeaturesRequest] = Field(
        min_length=1,
        description="Non-empty ordered list of customer feature records.",
    )
