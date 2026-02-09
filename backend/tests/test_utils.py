from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core import config
from app.services.forecast_service import load_series, prepare_series
from app.utils.data_utils import detect_frequency, infer_datetime_column, infer_target_column
from app.utils.metrics import compute_metrics


def test_infer_columns():
    df = pd.DataFrame({"ds": ["2020-01-01"], "y": [1.0]})
    assert infer_datetime_column(df) == "ds"
    assert infer_target_column(df) == "y"


def test_detect_frequency_daily():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    assert detect_frequency(idx) == "daily"


def test_compute_metrics():
    metrics = compute_metrics([1, 2, 3], [1, 2, 4])
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0


def test_load_series_validation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TSF_DATA_DIR", str(tmp_path / "data"))
    config.get_settings.cache_clear()
    data_dir = config.get_settings().data_dir / "uploads"
    data_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=35, freq="D"), "value": [1] * 35})
    (data_dir / "abc.csv").write_text(df.to_csv(index=False))

    series = load_series("abc", "date", "value")
    assert len(series) == 35


def test_prepare_series_resample():
    series = pd.Series(
        [1, 2, 3],
        index=pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-05"]),
    )
    resampled, freq = prepare_series(series, "daily")
    assert freq == "daily"
    assert len(resampled) >= 5
