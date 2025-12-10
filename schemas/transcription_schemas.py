# schemas/transcription_schemas.py
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional


class TranscriptionResult(BaseModel):
    """
    Holds audio → text transcription output.
    """
    text: str
    confidence: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    file_path: Optional[str] = None
