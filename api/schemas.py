"""Pydantic request/response models for the inference API."""

from typing import Dict, List

from pydantic import BaseModel, field_validator

from src.config import config


class SensorWindow(BaseModel):
    """A sliding window of WINDOW_SIZE sensor readings sent to /predict."""

    readings: List[Dict[str, float]]
    timestamp: str  # ISO 8601

    @field_validator("readings")
    @classmethod
    def check_length(cls, v: List[Dict[str, float]]) -> List[Dict[str, float]]:
        if len(v) != config.WINDOW_SIZE:
            raise ValueError(
                f"readings must contain exactly {config.WINDOW_SIZE} timesteps, got {len(v)}"
            )
        return v


class AnomalyResponse(BaseModel):
    """Inference result returned by /predict."""

    is_anomaly: bool
    score: float         # reconstruction MSE
    threshold: float
    confidence: float    # score / threshold, capped at 1.0 for normal; >1 for anomaly
    sensors_used: List[str]
    timestamp: str
