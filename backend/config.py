"""Typed settings, loaded from environment / .env (see .env.example)."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_dir: str = "models"
    data_dir: str = "data"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 25_000_000
    cors_origins: str = "http://localhost:5173"
    db_path: str = "data/app.db"
    keep_model_versions: int = 5
    admin_token: str = ""  # when set, admin endpoints require X-Admin-Token instead of localhost-only
    google_client_id: str = ""  # enables "Sign in with Google" when set

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
