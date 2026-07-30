from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central app configuration, loaded from environment / .env.

    No secrets or filesystem paths should be hardcoded anywhere else in the
    codebase — import `settings` from this module instead.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    api_shared_secret: str = ""

    chroma_dir: str = "./chroma_db"
    upload_dir: str = "./data/uploads"

    max_file_mb: int = 20
    rate_limit_per_min: int = 10

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_model: str = "gpt-4o-mini"

    top_k: int = 5
    similarity_threshold: float = 0.3

    chunk_size: int = 800
    chunk_overlap: int = 150

    collection_name: str = "documents"

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_dir)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)


settings = Settings()

settings.chroma_path.mkdir(parents=True, exist_ok=True)
settings.upload_path.mkdir(parents=True, exist_ok=True)
