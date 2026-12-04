"""Configuration for the Gateway service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed runtime settings for rag-gateway."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gateway_api_key: str = Field(default="change-me-gateway-token", alias="GATEWAY_API_KEY")
    inference_base_url: str = Field(
        default="http://host.docker.internal:8000/v1",
        alias="INFERENCE_BASE_URL",
    )
    inference_api_key: str = Field(default="local-no-key-required", alias="INFERENCE_API_KEY")
    embedding_model: str = Field(default="Qwen3-Embedding-0.6B", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM")
    reranker_model: str = Field(default="Qwen3-Reranker-0.6B", alias="RERANKER_MODEL")
    rerank_mode: str = Field(default="auto", alias="RERANK_MODE")
    inference_timeout_seconds: float = Field(default=120.0, alias="INFERENCE_TIMEOUT_SECONDS")

    database_url: str = Field(
        default="postgresql://swarm_gateway:change-me-postgres-password@mind-db:5432/agent_mind",
        alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://event-bus:6379/0", alias="REDIS_URL")
    qdrant_url: str = Field(default="http://qdrant:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="codebase_chunks", alias="QDRANT_COLLECTION")

    prompts_dir: Path = Field(default=Path("/app/prompts"), alias="PROMPTS_DIR")
    repo_path: Path = Field(default=Path("/workspace/repo"), alias="REPO_PATH")
    worktrees_dir: Path = Field(default=Path("/workspace/worktrees"), alias="WORKTREES_DIR")
    target_main_branch: str = Field(default="main", alias="TARGET_MAIN_BRANCH")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Gateway settings instance."""
    return Settings()
