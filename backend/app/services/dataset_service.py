from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Tuple

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.dataset import Dataset
from app.utils.data_utils import detect_csv_header_start, infer_datetime_column, infer_target_column, to_preview_json
from app.utils.errors import AppError

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

def save_upload(db: Session, filename: str, content: bytes) -> Tuple[Dataset, pd.DataFrame]:
    settings = get_settings()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise AppError(413, "file_too_large", f"File exceeds {settings.max_upload_mb}MB limit")

    data_dir = settings.data_dir / "uploads"
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_id = str(uuid.uuid4())
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AppError(
            400,
            "invalid_file_type",
            "Only CSV or Excel files (.csv, .xlsx, .xls) are supported",
        )
    file_path = data_dir / f"{dataset_id}{ext}"
    file_path.write_bytes(content)

    try:
        df = _read_dataset_file(file_path)
    except AppError:
        raise
    except Exception as exc:
        raise AppError(400, "invalid_file", f"Failed to parse file: {exc}")

    if df.empty:
        raise AppError(400, "empty_file", "Uploaded file is empty")

    preview_json = to_preview_json(df)

    dataset = Dataset(
        id=dataset_id,
        filename=filename,
        datetime_col=None,
        target_col=None,
        preview_json=preview_json,
    )
    db.add(dataset)
    db.commit()

    return dataset, df


def update_dataset_columns(db: Session, dataset: Dataset, datetime_col: str, target_col: str) -> Dataset:
    dataset.datetime_col = datetime_col
    dataset.target_col = target_col
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def infer_columns(df: pd.DataFrame):
    return infer_datetime_column(df), infer_target_column(df)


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
