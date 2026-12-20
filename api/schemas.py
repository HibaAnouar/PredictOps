"""Request and response shapes. Pydantic rejects anything that does not match."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Observation(BaseModel):
    """One machine observation. Field names equal the training feature names.

    The ranges are wide plausibility limits. They catch unit mistakes (for example
    Celsius instead of Kelvin), not unusual but possible values.
    """

    model_config = ConfigDict(
        extra="forbid",  # reject unknown fields, including failure-mode labels
        json_schema_extra={
            "example": {
                "product_type": "M",
                "air_temperature": 300.5,
                "process_temperature": 310.2,
                "rotational_speed": 1450,
                "torque": 48.5,
                "tool_wear": 185,
            }
        },
    )

    product_type: Literal["L", "M", "H"]
    air_temperature: float = Field(ge=250, le=350, description="Kelvin")
    process_temperature: float = Field(ge=250, le=400, description="Kelvin")
    rotational_speed: float = Field(ge=0, le=5000, description="rpm")
    torque: float = Field(ge=0, le=200, description="Nm")
    tool_wear: float = Field(ge=0, le=500, description="minutes")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observations: list[Observation] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow the name "model_version"

    risk_score: float = Field(description="Uncalibrated score in [0, 1], not a probability")
    decision_threshold: float
    failure_prediction: bool
    recommendation: str
    model_version: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    count: int
    flagged: int
