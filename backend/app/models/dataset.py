from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, String, Text

from app.models.base import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    datetime_col = Column(String, nullable=True)
    target_col = Column(String, nullable=True)
    preview_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
