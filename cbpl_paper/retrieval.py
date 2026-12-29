"""Exact top-k cosine search. The dense path requires local encoder weights."""

from __future__ import annotations

import json
import numpy as np
from .memory import RetrievalHit


class SentenceEncoder:
    """No implicit download. Use a local 1,024-dimensional text encoder."""

    def __init__(self, directory):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(directory), local_files_only=True, trust_remote_code=False)
        if self.model.get_sentence_embedding_dimension() != 1024:
            raise ValueError("The paper protocol requires a 1,024-dimensional encoder")

    def __call__(self, texts):
        return self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=16,
        )


class NumericEncoder:
    """Small deterministic offline comparator, not a semantic model."""

    def __call__(self, texts):
        def vector(text):
            state = json.loads(text)
            for k in ("inlet", "ph", "flow", "load"):
                if isinstance(state.get(k), dict):
                    state[k] = state[k].get("now")
            if "outlet_now" not in state and isinstance(state.get("outlet"), list) and state["outlet"]:
                state["outlet_now"] = state["outlet"][-1]
                state["trend"] = (state["outlet"][-1] - state["outlet"][0]) / max(
                    1, len(state["outlet"]) - 1
                )
            pairs = [
                ("pumps", 6),
                ("inlet", 2000),
                ("load", 500),
                ("ph", 6),
                ("flow", 100),
                ("outlet_now", 35),
                ("trend", 10),
            ]
            values = [(state.get(k) or 0) / scale for k, scale in pairs]
            seq = state.get("outlet", [])
            if not isinstance(seq, list):
                seq = []
            x = np.array([v or 0 for v in seq] or [0], dtype=np.float32)
            series = np.interp(np.linspace(0, len(x) - 1, 18), np.arange(len(x)), x) / 35
            return [1, *values, *series]

        return np.array([vector(t) for t in texts], dtype=np.float32)


class CosineIndex:
    def __init__(self, encoder, *, use_faiss=False, dimension=None):
        self.encoder = encoder
        self.use_faiss = use_faiss
        self.dimension = dimension
        self.cases = []
        self.index = None

    def encode(self, texts):
        matrix = np.array(self.encoder(texts), dtype=np.float32, order="C", copy=True)
        if matrix.ndim != 2 or len(matrix) != len(texts) or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite embedding per state")
        if self.dimension and matrix.shape[1] != self.dimension:
            raise ValueError("Unexpected embedding dimension")
        self.dimension = matrix.shape[1]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Cannot normalize a zero embedding")
        return matrix / norms

    def fit(self, cases, *, vectors=None):
        self.cases = list(cases)
        if not self.cases:
            raise ValueError("Empty case memory")
        self.vectors = self.encode([c.state_summary for c in self.cases]) if vectors is None else vectors
        if len(self.vectors) != len(self.cases):
            raise ValueError("Every retained case needs a vector")
        if self.use_faiss:
            import faiss

            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(self.vectors)
        return self

    def search(self, texts, top_k=5):
        if not self.cases or top_k < 1:
            raise ValueError("Fit an index and choose positive k")
        k = min(len(self.cases), top_k)
        if not texts:
            return []
        q = self.encode(texts)
        if self.index is not None:
            # Exact FAISS inner product on unit vectors equals cosine similarity.
            scores, ids = self.index.search(q, k)
        else:
            similarities = q @ self.vectors.T
            ids = np.argsort(-similarities, axis=1, kind="stable")[:, :k]
            scores = np.take_along_axis(similarities, ids, axis=1)
        return [
            [RetrievalHit(self.cases[i], float(score)) for i, score in zip(indices, weights)]
            for indices, weights in zip(ids, scores)
        ]

    def retrieve(self, query, *, top_k=5):
        return self.search([query], top_k)[0]
