# services/embedding_service.py

import numpy as np
from sentence_transformers import SentenceTransformer
from schemas.embedding_schemas import TextEmbedding, TextEmbeddings
from schemas.input_schemas import TextChunk, TextChunks


class EmbeddingService:
    """
    Wraps a SentenceTransformer embedding model.
    Supports callbacks for progress reporting.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        callbacks: list = None,
    ):
        self.model = SentenceTransformer(model_name)
        self.callbacks = callbacks or []

    # ----------------------------------------
    # Internal helper to notify callbacks
    # ----------------------------------------
    def _callback(self, event: str, payload: dict):
        for cb in self.callbacks:
            try:
                cb.on_event("embedding", event, payload)
            except:
                pass

    # -------------------------------------------------------
    # MAIN: embed list of TextChunk → TextEmbeddings
    # -------------------------------------------------------
    def embed_chunks(self, text_chunks: TextChunks) -> TextEmbeddings:

        total = len(text_chunks.chunks)
        self._callback("start", {"total": total})

        texts = [c.text for c in text_chunks.chunks]

        # Progress example
        vectors = []
        batch_size = 8

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_texts = texts[start:end]

            self._callback("progress", {"current": end, "total": total})

            batch_vecs = (
                self.model.encode(batch_texts, normalize_embeddings=True).tolist()
            )
            vectors.extend(batch_vecs)

        embeddings = []
        for vec, chunk in zip(vectors, text_chunks.chunks):
            embeddings.append(
                TextEmbedding(
                    text=chunk.text,
                    embedding=vec,
                    metadata=chunk.metadata
                )
            )

        self._callback("end", {"total": total})

        return TextEmbeddings(embeddings=embeddings)

    # -------------------------------------------------------
    # NEW: embed a single text string for query → TextEmbedding
    # -------------------------------------------------------
    def embed_text(self, text: str) -> TextEmbedding:

        self._callback("start", {"total": 1})

        vec = self.model.encode([text], normalize_embeddings=True)[0].tolist()

        self._callback("end", {"total": 1})

        return TextEmbedding(
            text=text,
            embedding=vec,
            metadata={"source": "query"}
        )
