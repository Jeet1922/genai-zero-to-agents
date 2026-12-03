"""Local sentence-transformers embeddings (default embedder from Module 05 on)."""

from collections.abc import Sequence
from typing import Any

from common.config import get_settings
from common.errors import require


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str | None = None, *, encoder: Any = None) -> None:
        self.model = model or get_settings().embedding_model
        if encoder is None:
            st = require("sentence_transformers", "nlp")
            encoder = st.SentenceTransformer(self.model)
        self._encoder = encoder
        dim = getattr(self._encoder, "get_embedding_dimension", None)
        dim = dim or self._encoder.get_sentence_embedding_dimension
        self.dimension = int(dim())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # normalize_embeddings=True makes dot product equal cosine similarity.
        vectors = self._encoder.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]
