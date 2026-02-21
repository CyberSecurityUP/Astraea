from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://astraea:astraea_dev@localhost:5432/astraea"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # S3 / MinIO
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket_submissions: str = "astraea-submissions"
    s3_bucket_quarantine: str = "astraea-quarantine"
    s3_bucket_evidence: str = "astraea-evidence"

    # JWT
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7

    # Model paths
    model_dir: Path = Path("/app/models")

    # Upload limits
    max_upload_size_mb: int = 500

    # App
    app_name: str = "Astraea"
    debug: bool = False


settings = Settings()
