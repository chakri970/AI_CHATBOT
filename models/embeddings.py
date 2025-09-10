from __future__ import annotations
from typing import Iterable
import numpy as np
from loguru import logger
from config.config import settings

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import openai
except Exception:
    openai = None


class Embedder:
    def __init__(self):
        self.use_openai = settings.USE_OPENAI_EMBEDDINGS and settings.OPENAI_API_KEY
        if self.use_openai:
            if openai is None:
                raise RuntimeError(
                    "openai package not installed but USE_OPENAI_EMBEDDINGS=1")
            openai.api_key = settings.OPENAI_API_KEY
            self.model = settings.OPENAI_EMBEDDINGS_MODEL
            logger.info(f"Using OpenAI embeddings: {self.model}")
        else:
            if SentenceTransformer is None:
                raise RuntimeError("sentence-transformers not installed")
            self.model = SentenceTransformer(settings.SBERT_MODEL)
            logger.info(f"Using SBERT embeddings: {settings.SBERT_MODEL}")

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        texts = [t if t is not None else "" for t in texts]
        if self.use_openai:
            resp = openai.Embedding.create(model=self.model, input=texts)
            return np.array([d["embedding"] for d in resp["data"]], dtype=np.float32)
        return np.array(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
