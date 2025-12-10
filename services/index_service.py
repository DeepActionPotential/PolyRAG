# services/index_service.py

import os
import json
import faiss
import numpy as np
from typing import List, Dict, Any, Optional

from schemas.embedding_schemas import TextEmbedding, TextEmbeddings


class FaissIndexManager:
    """
    Manages FAISS vector index creation, saving, loading, and searching.
    Works with TextEmbeddings schema and returns retrieval results
    compatible with the ChatRetrievalManager.
    """

    def __init__(self, dim: int = 384):
        """
        Args:
            dim: dimension of embedding vectors (default 384 for MiniLM)
        """
        self.dim = dim
        self.index: Optional[faiss.IndexFlatL2] = None
        self.metadata: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # INDEX CREATION
    # ------------------------------------------------------------------

    def create_new_index(self):
        """Initialize an empty FAISS L2 index."""
        self.index = faiss.IndexFlatL2(self.dim)
        self.metadata = []

    def add_embeddings(self, embeddings: TextEmbeddings):
        """
        Add new embeddings to the FAISS index.
        """
        if self.index is None:
            self.create_new_index()

        vectors = [e.embedding for e in embeddings.embeddings]
        matrix = np.array(vectors).astype("float32")

        self.index.add(matrix)

        # Store metadata alongside index rows
        for e in embeddings.embeddings:
            self.metadata.append({
                "text": e.text,
                "metadata": e.metadata
            })

    # ------------------------------------------------------------------
    # SAVING AND LOADING
    # ------------------------------------------------------------------

    def save(self, folder: str):
        """
        Save FAISS index and metadata to a folder.
        """
        os.makedirs(folder, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, os.path.join(folder, "faiss_index.bin"))

        # Save metadata
        with open(os.path.join(folder, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def load(self, folder: str):
        """
        Load FAISS index and metadata from a folder.
        """
        index_path = os.path.join(folder, "faiss_index.bin")
        meta_path = os.path.join(folder, "metadata.json")

        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            raise FileNotFoundError("Index or metadata file missing in folder: " + folder)

        self.index = faiss.read_index(index_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    # ------------------------------------------------------------------
    # SEARCHING
    # ------------------------------------------------------------------

    def search_by_text(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Convert text → embedding is done elsewhere.
        This function expects that the embedding of the query is provided using
        a separate embedding service.

        This version keeps compatibility with your ChatRetrievalManager
        by expecting that the user will pass the embedding separately.

        So instead, we implement a convenience wrapper:
        search_by_vector(vector, k)
        """
        raise NotImplementedError(
            "search_by_text() is not handled here. "
            "You must use embedding_service to embed query text, then call search_by_vector()."
        )

    def search_by_vector(self, vector: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """
        vector: list[float] query embedding
        Return: list of {text, metadata, distance}
        """

        if self.index is None or self.index.ntotal == 0:
            return []

        vec = np.array([vector], dtype="float32")
        distances, indices = self.index.search(vec, k)

        output = []

        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue  # no more results

            record = self.metadata[idx]

            output.append({
                "text": record["text"],
                "metadata": record["metadata"],
                "distance": float(dist),
            })

        return output
