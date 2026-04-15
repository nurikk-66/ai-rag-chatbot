"""Configuration settings for the RAG chatbot application."""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    openai_api_key: str
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documents"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_results: int = 5

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
