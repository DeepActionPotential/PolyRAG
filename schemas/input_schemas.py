# schemas/input_schemas.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any


class TextChunk(BaseModel):
    """
    A piece of text extracted from user input, OCR, or transcription.
    """
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TextChunks(BaseModel):
    """
    A collection of text chunks.
    """
    chunks: List[TextChunk] = Field(default_factory=list)
