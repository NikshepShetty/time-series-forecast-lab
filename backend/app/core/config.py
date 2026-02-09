from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TSF_", env_file=".env", extra="ignore")

    data_dir: Path = Path("./data")
    db_filename: str = "app.db"
    max_upload_mb: int = 10
    min_training_rows: int = 100
    log_level: str = "INFO"

    @property
    def db_url(self) -> str:
        return f"sqlite:///{self.data_dir / self.db_filename}"


@lru_cache
def get_settings() -> Settings:
    return Settings()


class ErrorResponse(BaseModel):
    error_code: str
    message: str
