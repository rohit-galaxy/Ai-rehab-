from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


WEAK_SECRETS = {"dev-secret-change-me", "change-me-in-production", "secret", "changeme"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./rehab.db"
    env: str = "dev"  # dev | prod; anything but dev enforces the secret guard
    seed_demo: bool = False  # demo logins are seeded when env == dev or this is true
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24
    cors_origins: str = "http://localhost:5173"
    timezone: str = "Asia/Kolkata"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b-instruct"
    llm_timeout_s: float = 60.0

    @model_validator(mode="after")
    def _guard_secret(self) -> "Settings":
        weak = self.jwt_secret in WEAK_SECRETS or len(self.jwt_secret) < 32
        if self.env != "dev" and weak:
            raise ValueError("JWT_SECRET must be set to a random value of at least 32 characters when ENV is not 'dev'")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
