# schemas/embedding_schemas.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any


class TextEmbedding(BaseModel):
    """
    Embedding vector for a single chunk of text.
    """
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TextEmbeddings(BaseModel):
    """
    A batch of embeddings produced by EmbeddingService.
    """
    embeddings: List[TextEmbedding] = Field(default_factory=list)
