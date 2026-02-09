from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DatasetCreateResponse(BaseModel):
    id: str
    filename: str
    preview: List[Dict[str, Any]]
    inferred_datetime_col: Optional[str] = None
    inferred_target_col: Optional[str] = None


class DatasetPreviewResponse(BaseModel):
    id: str
    filename: str
    preview: List[Dict[str, Any]]
    datetime_col: Optional[str] = None
    target_col: Optional[str] = None
    created_at: datetime


class DatasetConfigRequest(BaseModel):
    datetime_col: str
    target_col: str
    frequency: Optional[str] = None
