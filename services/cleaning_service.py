# services/cleaning_service.py
import re
from typing import List
from schemas.input_schemas import TextChunk, TextChunks


class TextCleaner:
    """
    Provides text normalization utilities for the RAG pipeline.
    Supported operations:
        - trimming whitespace
        - removing excessive newlines
        - collapsing multiple spaces
        - optional lowercasing
    """

    def __init__(self, lowercase: bool = False):
        self.lowercase = lowercase

    def clean_text(self, text: str) -> str:
        """Clean a single text string."""
        if not text or not isinstance(text, str):
            return ""

        cleaned = text.strip()

        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)

        if self.lowercase:
            cleaned = cleaned.lower()

        return cleaned

    def process_chunks(self, text_chunks: TextChunks) -> TextChunks:
        """Clean each chunk inside a TextChunks model."""
        cleaned_list: List[TextChunk] = []

        for chunk in text_chunks.chunks:
            cleaned_text = self.clean_text(chunk.text)
            cleaned_list.append(TextChunk(text=cleaned_text, metadata=chunk.metadata))

        return TextChunks(chunks=cleaned_list)
