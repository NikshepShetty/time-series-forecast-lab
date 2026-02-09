from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.core.config import ErrorResponse
from app.db.session import get_db
from app.models.dataset import Dataset
from app.schemas.dataset import DatasetCreateResponse, DatasetPreviewResponse
from app.services.dataset_service import infer_columns, save_upload
from app.utils.data_utils import from_preview_json
from app.utils.errors import AppError
from app.utils.rate_limit import rate_limit_stub

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("/upload", response_model=DatasetCreateResponse, responses={400: {"model": ErrorResponse}})
async def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    rate_limit_stub()
    content = await file.read()
    dataset, df = save_upload(db, file.filename, content)
    datetime_col, target_col = infer_columns(df)
    preview = from_preview_json(dataset.preview_json)
    return DatasetCreateResponse(
        id=dataset.id,
        filename=dataset.filename,
        preview=preview,
        inferred_datetime_col=datetime_col,
        inferred_target_col=target_col,
    )


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse, responses={404: {"model": ErrorResponse}})
def get_preview(dataset_id: str, db: Session = Depends(get_db)):
    rate_limit_stub()
    dataset = db.get(Dataset, dataset_id)
    if not dataset:
        raise AppError(404, "not_found", "Dataset not found")
    preview = from_preview_json(dataset.preview_json)
    return DatasetPreviewResponse(
        id=dataset.id,
        filename=dataset.filename,
        preview=preview,
        datetime_col=dataset.datetime_col,
        target_col=dataset.target_col,
        created_at=dataset.created_at,
    )
