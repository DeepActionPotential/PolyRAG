# schemas/ocr_schemas.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union


# =====================================================================
# 1) Low-level chunk models (Doctr / EasyOCR output)
# =====================================================================

class TextOCRChunk(BaseModel):
    """
    Represents a single OCR-detected word or text segment with its bounding box.
    Used by DoctrTextExtractor & EasyOCRTextExtractor.
    """
    text: str = Field(..., description="Detected text segment.")
    text_bounding_box: List[List[Union[int, float]]] = Field(
        ..., description="4-point polygon bounding box in pixel coordinates."
    )
    confidence_score: float = Field(
        ..., description="Confidence score for this OCR segment."
    )


class TextOCRChunks(BaseModel):
    """
    Represents a collection of OCR chunks (words or lines).
    This is the direct output of Doctr/EasyOCR extractors.
    """
    text_ocr_chunks: List[TextOCRChunk] = Field(
        default_factory=list,
        description="List of OCR-detected text segments."
    )

    def to_list(self) -> List[TextOCRChunk]:
        return list(self.text_ocr_chunks)

    class Config:
        arbitrary_types_allowed = True


# =====================================================================
# 2) High-level OCR result (used by your pipeline InputManager)
