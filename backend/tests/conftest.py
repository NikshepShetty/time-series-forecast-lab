from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import config


@pytest.fixture()
def test_client(tmp_path: Path):
    os.environ["TSF_DATA_DIR"] = str(tmp_path / "data")
    config.get_settings.cache_clear()

    from app.main import app

    with TestClient(app) as client:
        yield client
