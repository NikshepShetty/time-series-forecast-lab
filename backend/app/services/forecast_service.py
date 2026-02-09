from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.dataset import Dataset
from app.models.run import Run
from app.utils.data_utils import detect_csv_header_start, detect_frequency, resample_series
from app.utils.errors import AppError
from app.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class ForecastOutput:
    history: List[Dict]
    test_predictions: Dict[str, List[Dict]]
    forecast: List[Dict]
    metrics: List[Dict]
    best_model: str
    selected_model: str


class BaseModel:
    name = "base"

    def fit(self, series: pd.Series, seasonal_periods: int):
        raise NotImplementedError

    def predict(self, steps: int) -> np.ndarray:
        raise NotImplementedError

    def predict_in_sample(self, start: int, end: int) -> np.ndarray:
        raise NotImplementedError


class SarimaModel(BaseModel):
    name = "sarima"

    def fit(self, series: pd.Series, seasonal_periods: int):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        order = (1, 1, 1)
        seasonal_order = (1, 1, 1, seasonal_periods)
        self.model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False)
        self.result = self.model.fit(disp=False)
        self._series = series
        return self

    def predict(self, steps: int) -> np.ndarray:
        forecast = self.result.get_forecast(steps=steps)
        return forecast.predicted_mean.values

    def predict_in_sample(self, start: int, end: int) -> np.ndarray:
        return self.result.predict(start=start, end=end).values

    def forecast_with_interval(self, steps: int):
        forecast = self.result.get_forecast(steps=steps)
        mean = forecast.predicted_mean.values
        conf = forecast.conf_int()
        lower = conf.iloc[:, 0].values
        upper = conf.iloc[:, 1].values
        return mean, lower, upper


class ETSModel(BaseModel):
    name = "ets"

    def fit(self, series: pd.Series, seasonal_periods: int):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        seasonal = "add" if seasonal_periods > 1 and len(series) > seasonal_periods * 2 else None
        trend = "add" if len(series) > 10 else None
        self.model = ExponentialSmoothing(series, seasonal=seasonal, trend=trend, seasonal_periods=seasonal_periods)
        self.result = self.model.fit()
        self._series = series
        return self

    def predict(self, steps: int) -> np.ndarray:
        return self.result.forecast(steps)

    def predict_in_sample(self, start: int, end: int) -> np.ndarray:
        return self.result.fittedvalues[start:end + 1]


class GradientBoostingModel(BaseModel):
    name = "gbrt"

    def __init__(self):
        self.lags = 0

    def fit(self, series: pd.Series, seasonal_periods: int):
        from sklearn.ensemble import GradientBoostingRegressor

        self._series = series
        self.lags = max(3, min(12, seasonal_periods * 2))
        values = series.values.astype(float)
        X = []
        y = []
        for i in range(self.lags, len(values)):
            X.append(values[i - self.lags:i])
            y.append(values[i])
        if len(X) < 5:
            raise AppError(400, "too_few_rows", "Need more data to train GBRT model")
        self.model = GradientBoostingRegressor(random_state=42)
        self.model.fit(np.array(X), np.array(y))
        self._last_window = values[-self.lags:]
        return self

    def predict(self, steps: int) -> np.ndarray:
        preds = []
        window = self._last_window.copy()
        for _ in range(steps):
            pred = float(self.model.predict(window.reshape(1, -1))[0])
            preds.append(pred)
            window = np.roll(window, -1)
            window[-1] = pred
        return np.array(preds)

    def predict_in_sample(self, start: int, end: int) -> np.ndarray:
        values = self._series.values.astype(float)
        preds = np.empty(end - start + 1)
        for idx, i in enumerate(range(start, end + 1)):
            if i < self.lags:
                preds[idx] = values[i - 1] if i > 0 else values[0]
            else:
                window = values[i - self.lags:i]
                preds[idx] = float(self.model.predict(window.reshape(1, -1))[0])
        return preds


MODEL_CLASSES = [SarimaModel, ETSModel, GradientBoostingModel]


def get_seasonal_periods(freq: str) -> int:
    if freq == "daily":
        return 7
    if freq == "weekly":
        return 52
    if freq == "yearly":
        return 1
    return 12


def load_series(dataset_id: str, datetime_col: str, target_col: str) -> pd.Series:
    settings = get_settings()
    file_path = _find_dataset_file(settings.data_dir / "uploads", dataset_id)
    if file_path is None:
        raise AppError(404, "dataset_missing", "Dataset file not found")
    df = _read_dataset_file(file_path)
    if datetime_col not in df.columns or target_col not in df.columns:
        raise AppError(400, "invalid_columns", "Selected columns not found in dataset")

    df[datetime_col] = _parse_datetime_column(df[datetime_col])
    if df[datetime_col].isna().mean() > 0.2:
        raise AppError(400, "datetime_parse", "Too many unparseable datetime values")

    df = df.sort_values(datetime_col)
    df = df.dropna(subset=[datetime_col])
    series = pd.to_numeric(df[target_col], errors="coerce")
    if series.isna().mean() > 0.2:
        raise AppError(400, "missing_target", "Target column has more than 20% missing values")

    series = series.ffill()
    series.index = pd.DatetimeIndex(df[datetime_col])

    min_rows = get_settings().min_training_rows
    if len(series) < min_rows:
        raise AppError(400, "too_few_rows", f"Need at least {min_rows} rows for training")

    if not series.index.is_monotonic_increasing:
        series = series.sort_index()

    return series


def _parse_datetime_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            rounded = numeric.round()
            looks_integer = (numeric - rounded).abs() < 1e-6
            year_like = (rounded >= 1000) & (rounded <= 3000)
            if (looks_integer & year_like).mean() >= 0.8:
                return pd.to_datetime(rounded.astype("Int64").astype(str), format="%Y", errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def _read_dataset_file(file_path: Path) -> pd.DataFrame:
    ext = file_path.suffix.lower()
    if ext == ".csv":
        try:
            return pd.read_csv(file_path)
        except Exception as exc:
            detected_skip = detect_csv_header_start(file_path)
            if detected_skip > 0:
                try:
                    return pd.read_csv(file_path, skiprows=detected_skip)
                except Exception:
                    raise AppError(
                        400,
                        "invalid_csv",
                        (
                            f"Failed to parse CSV: {exc}. Also tried skipping the first "
                            f"{detected_skip} line(s) (title/header detection) without success. "
                            "If your file has title lines or a non-comma delimiter, try removing "
                            "the title lines or converting it to a standard comma-separated CSV."
                        ),
                    )
            raise AppError(
                400,
                "invalid_csv",
                (
                    f"Failed to parse CSV: {exc}. If your file has title lines at the top, "
                    "remove them or convert it to a standard comma-separated CSV."
                ),
            )
    if ext in {".xlsx", ".xls"}:
        try:
            engine = "openpyxl" if ext == ".xlsx" else "xlrd"
            return pd.read_excel(file_path, engine=engine)
        except ImportError as exc:
            hint = "openpyxl" if ext == ".xlsx" else "xlrd"
            raise AppError(400, "excel_engine_missing", f"Missing {hint} dependency: {exc}")
        except Exception as exc:
            # Some "Excel" files are actually CSVs saved with .xls/.xlsx extension.
            # If the file content looks like CSV, fall back to CSV parsing.
            try:
                sample = file_path.read_bytes()[:4096]
                if b"," in sample and b"\n" in sample:
                    return pd.read_csv(file_path)
            except Exception:
                pass
            raise AppError(400, "invalid_excel", f"Failed to parse Excel file: {exc}")
    raise AppError(400, "invalid_file_type", "Unsupported file type")


def _find_dataset_file(upload_dir: Path, dataset_id: str) -> Optional[Path]:
    for ext in (".csv", ".xlsx", ".xls"):
        candidate = upload_dir / f"{dataset_id}{ext}"
        if candidate.exists():
            return candidate
    return None




def prepare_series(series: pd.Series, frequency: Optional[str]) -> Tuple[pd.Series, str]:
    freq = frequency or detect_frequency(series.index)
    resampled = resample_series(series, freq)
    resampled = resampled.ffill().bfill()
    if resampled.dropna().empty:
        raise AppError(400, "missing_target", "Target column has no usable values after resampling")
    return resampled, freq


def get_default_horizon(freq: str) -> int:
    if freq == "monthly":
        return 12
    if freq == "weekly":
        return 12
    if freq == "yearly":
        return 5
    return 30


def get_default_test_size(freq: str) -> int:
    if freq == "monthly":
        return 12
    if freq == "weekly":
        return 12
    if freq == "yearly":
        return 5
    return 30


def train_models(series: pd.Series, freq: str, horizon: int, model_override: Optional[str]) -> ForecastOutput:
    if len(series) < 3:
        raise AppError(400, "too_few_rows", "Need at least 3 rows for training after resampling")
    seasonal_periods = get_seasonal_periods(freq)
    test_size = min(get_default_test_size(freq), max(1, len(series) // 3))
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    if train.empty:
        raise AppError(400, "too_few_rows", "Need more data after resampling to train models")

    metrics = []
    test_predictions: Dict[str, List[Dict]] = {}
    best_model = None
    best_rmse = float("inf")
    models: List[BaseModel] = []

    for cls in MODEL_CLASSES:
        models.append(cls())

    for model in models:
        try:
            model.fit(train, seasonal_periods)
            preds = model.predict(len(test))
            model_metrics = compute_metrics(test.values, preds)
            metrics.append({"model_name": model.name, **model_metrics})
            test_predictions[model.name] = [
                {"timestamp": ts.isoformat(), "value": float(val)}
                for ts, val in zip(test.index, preds)
            ]
            if model_metrics["rmse"] < best_rmse:
                best_rmse = model_metrics["rmse"]
                best_model = model.name
        except Exception as exc:
            logger.warning("Model %s failed: %s", model.name, exc)

    if not metrics:
        raise AppError(500, "model_failure", "All models failed to train")

    selected_model = model_override or best_model

    history = [{"timestamp": ts.isoformat(), "value": float(val)} for ts, val in series.items()]

    forecast = []
    selected_instance = next((m for m in models if m.name == selected_model), None)
    if selected_instance is None:
        raise AppError(400, "invalid_model", "Selected model not available")

    if selected_model == "sarima" and hasattr(selected_instance, "forecast_with_interval"):
        mean, lower, upper = selected_instance.forecast_with_interval(horizon)
        future_index = pd.date_range(series.index[-1], periods=horizon + 1, freq=resample_rule(freq))[1:]
        for ts, val, lo, hi in zip(future_index, mean, lower, upper):
            forecast.append({
                "timestamp": ts.isoformat(),
                "value": float(val),
                "lower": float(lo),
                "upper": float(hi),
            })
    else:
        preds = selected_instance.predict(horizon)
        future_index = pd.date_range(series.index[-1], periods=horizon + 1, freq=resample_rule(freq))[1:]
        for ts, val in zip(future_index, preds):
            forecast.append({"timestamp": ts.isoformat(), "value": float(val)})

    return ForecastOutput(
        history=history,
        test_predictions=test_predictions,
        forecast=forecast,
        metrics=metrics,
        best_model=best_model or selected_model,
        selected_model=selected_model,
    )


def resample_rule(freq: str) -> str:
    if freq == "daily":
        return "D"
    if freq == "weekly":
        return "W"
    if freq == "yearly":
        return "YS"
    return "MS"


def create_run(db: Session, dataset: Dataset, datetime_col: str, target_col: str) -> Run:
    run = Run(
        id=str(uuid.uuid4()),
        dataset_id=dataset.id,
        datetime_col=datetime_col,
        target_col=target_col,
        status="pending",
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def execute_run(db: Session, run: Run, datetime_col: str, target_col: str, frequency: Optional[str], horizon: Optional[int], model_override: Optional[str]):
    series = load_series(run.dataset_id, datetime_col, target_col)
    series, freq = prepare_series(series, frequency)
    horizon = horizon or get_default_horizon(freq)
    output = train_models(series, freq, horizon, model_override)

    run.model_name = output.selected_model
    run.frequency = freq
    run.horizon = horizon
    run.metrics_json = json.dumps(output.metrics)
    run.result_json = json.dumps({
        "best_model": output.best_model,
        "selected_model": output.selected_model,
        "metrics": output.metrics,
        "history": output.history,
        "test_predictions": output.test_predictions,
        "forecast": output.forecast,
    })
    run.status = "completed"
    db.add(run)
    db.commit()
    db.refresh(run)
