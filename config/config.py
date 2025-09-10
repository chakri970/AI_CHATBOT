from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass
class Settings:
    # Provider keys
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")

    # Embeddings
    USE_OPENAI_EMBEDDINGS: bool = os.getenv("USE_OPENAI_EMBEDDINGS", "0") == "1"
    OPENAI_EMBEDDINGS_MODEL: str = os.getenv("OPENAI_EMBEDDINGS_MODEL", "text-embedding-3-small")
    SBERT_MODEL: str = os.getenv("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # App / retrieval
    MAX_CHUNK_TOKENS: int = int(os.getenv("MAX_CHUNK_TOKENS", "400"))
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.2"))

settings = Settings()
