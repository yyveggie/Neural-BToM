from __future__ import annotations

import hashlib
import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("neural_btom.strategy_library")


class Embedder:
    name = "embedder"

    def encode(self, texts, cache=True):
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name, device=None):
        self.name = model_name
        self.device = device
        self._model = None
        self._cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("loading embedding model %s", self.name)
            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    def encode(self, texts, cache=True):
        with self._lock:
            missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
            fresh: Dict[str, np.ndarray] = {}
            if missing:
                vectors = self._load().encode(list(missing), normalize_embeddings=True,
                                              convert_to_numpy=True, show_progress_bar=False)
                fresh = {text: np.asarray(vec, dtype=np.float32) for text, vec in zip(missing, vectors)}
                if cache:
                    self._cache.update(fresh)
            return np.stack([self._cache[t] if t in self._cache else fresh[t] for t in texts])


class HashingEmbedder(Embedder):
    name = "hashing-bow"

    def __init__(self, dim=256):
        self.dim = dim

    def encode(self, texts, cache=True):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+|[一-鿿]", text.lower()):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


@dataclass
class Strategy:
    id: str
    content: str
    context: str
    version: int = 1
    created_by: Optional[str] = None
    updated_by: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)


class StrategyLibrary:
    def __init__(self, embedder, top_k=1, min_similarity=None):
        self.embedder = embedder
        self.top_k = top_k
        self.min_similarity = min_similarity
        self._strategies: Dict[str, Strategy] = {}
        self._next_id = 1
        self._lock = threading.RLock()

    def __len__(self):
        return len(self._strategies)

    def strategies(self):
        with self._lock:
            return list(self._strategies.values())

    def get(self, strategy_id):
        return self._strategies.get(strategy_id)

    def retrieve(self, query, top_k=None):
        snapshot = self.strategies()
        if not snapshot or not query.strip():
            return []
        k = self.top_k if top_k is None else top_k
        q = self.embedder.encode([query], cache=False)[0]
        m = self.embedder.encode([s.context for s in snapshot])
        sims = m @ q
        order = sorted(range(len(snapshot)), key=lambda i: (-float(sims[i]), i))
        results = []
        for i in order:
            if self.min_similarity is not None and float(sims[i]) < self.min_similarity:
                continue
            results.append((snapshot[i], float(sims[i])))
            if len(results) >= k:
                break
        return results

    def add(self, content, provenance=None):
        with self._lock:
            strategy = Strategy(id="S%04d" % self._next_id, content=content.strip(),
                                context=content.strip(), created_by=provenance)
            self._next_id += 1
            self._strategies[strategy.id] = strategy
            return strategy

    def update(self, strategy_id, new_content, provenance=None):
        with self._lock:
            strategy = self._strategies[strategy_id]
            strategy.history.append({"version": strategy.version, "content": strategy.content,
                                     "updated_by": strategy.updated_by})
            strategy.content = new_content.strip()
            strategy.context = new_content.strip()
            strategy.version += 1
            strategy.updated_by = provenance
            return strategy

    def to_dict(self):
        with self._lock:
            return {"next_id": self._next_id, "embedder": self.embedder.name,
                    "strategies": [asdict(s) for s in self._strategies.values()]}

    @classmethod
    def from_dict(cls, data, embedder, top_k=1, min_similarity=None):
        library = cls(embedder, top_k=top_k, min_similarity=min_similarity)
        for item in data.get("strategies", []):
            strategy = Strategy(**item)
            library._strategies[strategy.id] = strategy
        library._next_id = int(data.get("next_id", len(library._strategies) + 1))
        return library
