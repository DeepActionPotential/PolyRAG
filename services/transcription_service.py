# services/transcription_service.py

import os
from typing import Optional, Dict, Any
from faster_whisper import WhisperModel
from schemas.transcription_schemas import TranscriptionResult


class TranscriptionService:
    """
    Transcribes audio files (WAV/MP3/M4A) into structured text results.
    Uses Faster-Whisper for efficient local transcription.
    """

    def __init__(self, model_size: str = "small"):
        """
        Args:
            model_size: Whisper model size ("tiny", "small", "medium", "large-v2")
        """
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio_path: str) -> Optional[TranscriptionResult]:
        """
        Transcribe a single audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            TranscriptionResult or None
        """

        if not os.path.exists(audio_path):
            print(f"Transcription Error: File does not exist — {audio_path}")
            return None

        try:
            segments, info = self.model.transcribe(audio_path, beam_size=5)

            text_output = " ".join([seg.text.strip() for seg in segments])
            avg_confidence = sum(seg.avg_logprob for seg in segments) / max(len(list(segments)), 1)

            metadata = {
                "file_path": audio_path,
                "file_name": os.path.basename(audio_path),
                "file_size": os.path.getsize(audio_path),
                "duration": info.duration,
                "language": info.language,
                "content_type": "transcription",
            }

            return TranscriptionResult(
                text=text_output,
                confidence=float(avg_confidence),
                metadata=metadata
            )

        except Exception as e:
            print(f"Transcription failed for {audio_path}: {e}")
            return None
