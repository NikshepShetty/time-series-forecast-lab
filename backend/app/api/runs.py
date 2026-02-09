from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends
from sqlalchemy.orm import Session

from app.core.config import ErrorResponse
from app.db.session import get_db
from app.models.dataset import Dataset
from app.models.run import Run
from app.schemas.run import RunCreateRequest, RunCreateResponse, RunResponse
from app.services.dataset_service import update_dataset_columns
from app.services.forecast_service import create_run, execute_run
from app.utils.errors import AppError
from app.utils.rate_limit import rate_limit_stub

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunCreateResponse, responses={400: {"model": ErrorResponse}})
def create_training_run(payload: RunCreateRequest, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    rate_limit_stub()
    dataset = db.get(Dataset, payload.dataset_id)
    if not dataset:
        raise AppError(404, "not_found", "Dataset not found")

    update_dataset_columns(db, dataset, payload.datetime_col, payload.target_col)
    run = create_run(db, dataset, payload.datetime_col, payload.target_col)

    background_tasks.add_task(
        _execute_run_task,
        run.id,
        payload.datetime_col,
        payload.target_col,
        payload.frequency,
        payload.horizon,
        payload.model_override,
    )

    return RunCreateResponse(run_id=run.id, status=run.status)


def _execute_run_task(run_id: str, datetime_col: str, target_col: str, frequency: Optional[str], horizon: Optional[int], model_override: Optional[str]):
    db = next(get_db())
    try:
        run = db.get(Run, run_id)
        if not run:
            return
        execute_run(db, run, datetime_col, target_col, frequency, horizon, model_override)
    except AppError as exc:
        run = db.get(Run, run_id)
        if run:
            run.status = "failed"
            run.result_json = json.dumps({"error": exc.detail})
            db.add(run)
            db.commit()
    except Exception as exc:
        run = db.get(Run, run_id)
        if run:
            run.status = "failed"
            run.result_json = json.dumps({"error": f"Unexpected error: {exc}"})
            db.add(run)
            db.commit()
    finally:
        db.close()


@router.get("/{run_id}", response_model=RunResponse, responses={404: {"model": ErrorResponse}})
def get_run(run_id: str, db: Session = Depends(get_db)):
    rate_limit_stub()
    run = db.get(Run, run_id)
    if not run:
        raise AppError(404, "not_found", "Run not found")

    metrics = json.loads(run.metrics_json) if run.metrics_json else None
    result = json.loads(run.result_json) if run.result_json else None

    return RunResponse(
        id=run.id,
        dataset_id=run.dataset_id,
        status=run.status,
        datetime_col=run.datetime_col,
        target_col=run.target_col,
        model_name=run.model_name,
        frequency=run.frequency,
        horizon=run.horizon,
        metrics=metrics,
        result=result,
        created_at=run.created_at,
    )
