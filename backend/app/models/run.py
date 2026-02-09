from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, String, Text

from app.models.base import Base


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True)
    dataset_id = Column(String, nullable=False)
    datetime_col = Column(String, nullable=True)
    target_col = Column(String, nullable=True)
    model_name = Column(String, nullable=True)
    frequency = Column(String, nullable=True)
    horizon = Column(Integer, nullable=True)
    metrics_json = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="pending")
    created_at = Column(DateTime, default=datetime.utcnow)
