from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class RunCreateRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    dataset_id: str
    datetime_col: str
    target_col: str
    frequency: Optional[str] = None
    horizon: Optional[int] = None
    model_override: Optional[str] = None


class ModelMetrics(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    mae: float
    rmse: float
    mape: float


class SeriesPoint(BaseModel):
    timestamp: str
    value: float


class ForecastPoint(BaseModel):
    timestamp: str
    value: float
    lower: Optional[float] = None
    upper: Optional[float] = None


class RunResult(BaseModel):
    best_model: str
    selected_model: str
    metrics: List[ModelMetrics]
    history: List[SeriesPoint]
    test_predictions: Dict[str, List[SeriesPoint]]
    forecast: List[ForecastPoint]


class RunErrorDetail(BaseModel):
    error_code: Optional[str] = None
    detail: Optional[str] = None


class RunError(BaseModel):
    error: str | RunErrorDetail


class RunCreateResponse(BaseModel):
    run_id: str
    status: str


class RunResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str
    dataset_id: str
    status: str
    datetime_col: Optional[str] = None
    target_col: Optional[str] = None
    model_name: Optional[str] = None
    frequency: Optional[str] = None
    horizon: Optional[int] = None
    metrics: Optional[List[ModelMetrics]] = None
    result: Optional[RunResult | RunError] = None
    created_at: datetime
