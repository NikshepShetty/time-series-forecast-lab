from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

PREFERRED_DATETIME = ["date", "ds", "timestamp", "datetime", "time"]
PREFERRED_TARGET = ["y", "target", "value"]


def infer_datetime_column(df: pd.DataFrame) -> Optional[str]:
    lower_cols = {c.lower(): c for c in df.columns}
    for name in PREFERRED_DATETIME:
        if name in lower_cols:
            return lower_cols[name]
    candidates = []
    for col in df.columns:
        series = df[col]
        try:
            parsed = pd.to_datetime(series, errors="coerce")
        except Exception:
            continue
        non_null = parsed.notna().mean()
        if non_null >= 0.8:
            candidates.append((non_null, col))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return None


def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    lower_cols = {c.lower(): c for c in df.columns}
    for name in PREFERRED_TARGET:
        if name in lower_cols:
            col = lower_cols[name]
            if pd.api.types.is_numeric_dtype(df[col]):
                return col
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return None
    variances = [(df[c].var(skipna=True), c) for c in numeric_cols]
    variances.sort(reverse=True)
    return variances[0][1]


def detect_frequency(index: pd.DatetimeIndex) -> str:
    if len(index) < 2:
        return "daily"
    sorted_index = pd.DatetimeIndex(index).sort_values()
    inferred = pd.infer_freq(sorted_index)
    if inferred:
        freq = inferred.upper()
        if freq.startswith(("A", "Y")):
            return "yearly"
        if freq.startswith("Q"):
            return "monthly"
        if freq.startswith("M"):
            return "monthly"
        if freq.startswith("W"):
            return "weekly"
        if freq.startswith("D"):
            return "daily"
        if freq.startswith(("H", "T", "MIN", "S")):
            return "daily"

    deltas = np.diff(sorted_index.astype("int64") // 10**9)
    median_seconds = np.median(deltas)
    median_days = median_seconds / (24 * 3600)
    candidates = {
        "daily": 1.0,
        "weekly": 7.0,
        "monthly": 30.4375,
        "yearly": 365.25,
    }
    return min(candidates, key=lambda key: abs(median_days - candidates[key]))


def resample_series(series: pd.Series, frequency: str) -> pd.Series:
    if frequency == "daily":
        rule = "D"
    elif frequency == "weekly":
        rule = "W"
    elif frequency == "yearly":
        rule = "YS"
    else:
        rule = "MS"
    return series.resample(rule).mean()


def to_preview_json(df: pd.DataFrame) -> str:
    preview = df.head(20).to_dict(orient="records")
    return json.dumps(preview)


def from_preview_json(data: str):
    return json.loads(data)


def detect_csv_header_start(file_path: Path, max_lines: int = 20) -> int:
    best_index = 0
    best_commas = 0
    try:
        with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for idx in range(max_lines):
                line = handle.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                comma_count = stripped.count(",")
                if comma_count > best_commas:
                    best_commas = comma_count
                    best_index = idx
    except OSError:
        return 0

    if best_commas == 0:
        return 0

    return best_index
