"""Provider-agnostic embedding service."""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

from sentence_transformers import SentenceTransformer
from sentence_transformers import util


class EmbeddingService:
    """Generates embeddings for chunks using pluggable backends."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        embedder: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
        use_multiprocess: bool = False,
        mp_processes: int | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self._embedder = embedder
        self._model = None
        self.use_multiprocess = use_multiprocess
        self.mp_processes = mp_processes

    def _load_model(self) -> None:
        if self._embedder:
            return
        if self.provider == "sentence-transformers":
            self._model = SentenceTransformer(self.model)
            self._embedder = self._model.encode
        else:  # pragma: no cover - placeholder for other providers
            raise RuntimeError(f"Unsupported provider: {self.provider}")

    def embed(
        self,
        chunks: Iterable[Mapping[str, object]],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> Sequence[Mapping[str, object]]:
        """Return chunks augmented with embeddings."""
        self._load_model()
        texts = [c.get("chunk") or "" for c in chunks]
        if self.provider == "sentence-transformers" and self._model is not None:
            if self.use_multiprocess:
                pool = self._model.start_multi_process_pool(self.mp_processes)
                try:
                    embeddings = util.encode_multi_process(
                        texts,
                        self._model,
                        pool,
                        batch_size=batch_size or 32,
                        progress_bar=show_progress,
                    )
                finally:
                    self._model.stop_multi_process_pool(pool)
            else:
                embeddings = self._model.encode(
                    texts,
                    batch_size=batch_size or 32,
                    show_progress_bar=show_progress,
                )
        else:
            embed_fn = self._embedder
            assert embed_fn is not None
            embeddings = embed_fn(texts)
        output = []
        for rec, emb in zip(chunks, embeddings):
            new_rec = dict(rec)
            new_rec["embedding"] = list(emb)
            output.append(new_rec)
        return output
