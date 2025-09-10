from __future__ import annotations
import pickle
from pathlib import Path
from typing import List, Tuple
import numpy as np
from loguru import logger
from models.embeddings import Embedder

try:
    import faiss
except Exception:
    faiss = None

INDEX_DIR = Path(".cache/index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)


class RAGStore:
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self.index_path = INDEX_DIR / f"{namespace}.faiss"
        self.meta_path = INDEX_DIR / f"{namespace}.meta.pkl"
        self.embedder = Embedder()
        self.index = None
        self.meta: List[dict] = []
        if self.index_path.exists():
            self._load()

    def _load(self):
        if faiss is None:
            raise RuntimeError("faiss is not installed")
        logger.info(f"Loading FAISS index: {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))
        with open(self.meta_path, "rb") as f:
            self.meta = pickle.load(f)

    def _save(self):
        if faiss is None:
            raise RuntimeError("faiss is not installed")
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.meta, f)

    def add_texts(self, docs: List[dict]):
        texts = [d["content"] for d in docs]
        embs = self.embedder.embed(texts)
        if self.index is None:
            self.index = faiss.IndexFlatIP(embs.shape[1])
        self.index.add(embs.astype(np.float32))
        self.meta.extend(docs)
        self._save()

    def search(self, query: str, top_k: int = 4) -> List[Tuple[dict, float]]:
        if self.index is None:
            return []
        q = self.embedder.embed([query]).astype(np.float32)
        scores, idxs = self.index.search(q, top_k)
        results: List[Tuple[dict, float]] = []
        for i, score in zip(idxs[0], scores[0]):
            if i == -1:
                continue
            results.append((self.meta[i], float(score)))
        return results
