from __future__ import annotations

import io
import json
from typing import List

import pandas as pd

from app.services import forecast_service


def _make_csv(rows: int = 120) -> bytes:
    dates = pd.date_range("2020-01-01", periods=rows, freq="D")
    df = pd.DataFrame({"date": dates, "value": range(rows)})
    return df.to_csv(index=False).encode()


def test_health(test_client):
    resp = test_client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_upload_and_preview(test_client):
    csv_bytes = _make_csv()
    resp = test_client.post(
        "/api/datasets/upload",
        files={"file": ("data.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["inferred_datetime_col"] == "date"
    assert payload["inferred_target_col"] == "value"

    preview = test_client.get(f"/api/datasets/{payload['id']}/preview")
    assert preview.status_code == 200
    assert preview.json()["id"] == payload["id"]


def test_upload_empty_csv(test_client):
    resp = test_client.post(
        "/api/datasets/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert resp.status_code == 400
    assert resp.json()["error_code"] in {"invalid_csv", "empty_csv"}


def test_create_run_and_get(test_client, monkeypatch):
    monkeypatch.setattr(forecast_service, "MODEL_CLASSES", [forecast_service.ETSModel])

    csv_bytes = _make_csv()
    upload = test_client.post(
        "/api/datasets/upload",
        files={"file": ("data.csv", csv_bytes, "text/csv")},
    )
    dataset_id = upload.json()["id"]

    create = test_client.post(
        "/api/runs",
        json={
            "dataset_id": dataset_id,
            "datetime_col": "date",
            "target_col": "value",
            "frequency": "daily",
            "horizon": 5,
            "model_override": "ets",
        },
    )
    assert create.status_code == 200
    run_id = create.json()["run_id"]

    run = test_client.get(f"/api/runs/{run_id}")
    assert run.status_code == 200
    payload = run.json()
    assert payload["status"] in {"completed", "pending"}

    # background tasks should execute by the time we re-fetch
    run = test_client.get(f"/api/runs/{run_id}")
    payload = run.json()
    assert payload["status"] == "completed"
    assert payload["result"]["selected_model"] == "ets"
