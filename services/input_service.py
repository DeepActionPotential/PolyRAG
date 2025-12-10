# services/input_service.py

import os
from typing import List, Union, Optional, Dict, Any
from PIL import Image
import asyncio

from schemas.input_schemas import TextChunk, TextChunks
from services.transcription_service import TranscriptionService
from services.callbacks import PipelineCallback


class InputManager:
    """
    Converts multiple input types (text, images, audio) into unified TextChunks.

    OCR is external: pass an OCR service implementing `.extract(image) -> TextOCRChunks`.
    Callbacks: list of PipelineCallback instances (sync or async methods supported).
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
    PDF_EXTENSIONS = {".pdf"}

    def __init__(
        self,
        ocr_service,
        transcription_service: Optional[TranscriptionService] = None,
        chunk_size: int = 150,
        callbacks: Optional[List[PipelineCallback]] = None,
    ):
        """
        Args:
            ocr_service: MUST implement `.extract(image: PIL.Image) -> TextOCRChunks`
            transcription_service: audio transcription handler
            chunk_size: max words per returned chunk
            callbacks: optional list of PipelineCallback instances
        """
        self.ocr_service = ocr_service
        self.transcription_service = transcription_service or TranscriptionService()
        self.chunk_size = chunk_size
        self.callbacks = callbacks or []

    # -------------------------------------------
    # CALLBACK HELPERS
    # -------------------------------------------
    async def _emit_async(self, name: str, *args, **kwargs):
        tasks = []
        for cb in self.callbacks:
            fn = getattr(cb, name, None)
            if fn is None:
                continue
            if asyncio.iscoroutinefunction(fn):
                tasks.append(fn(*args, **kwargs))
            else:
                # run sync function in threadpool
                loop = asyncio.get_running_loop()
                tasks.append(loop.run_in_executor(None, lambda: fn(*args, **kwargs)))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _emit(self, name: str, *args, **kwargs):
        """
        Synchronous wrapper to emit events. If an asyncio loop is running,
        schedule as tasks, otherwise run them to completion.
        """
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                # schedule asynchronously (non-blocking)
                asyncio.create_task(self._emit_async(name, *args, **kwargs))
                return
        except RuntimeError:
            # no running loop
            pass

        # run to completion in a fresh event loop (blocking)
        asyncio.run(self._emit_async(name, *args, **kwargs))

    # -------------------------------------------
    # TEXT UTILITIES
    # -------------------------------------------
    def split_text_into_chunks(self, text: str) -> List[str]:
        words = text.split()
        return [" ".join(words[i:i + self.chunk_size]) for i in range(0, len(words), self.chunk_size)]

    def process_text_input(self, text_inputs: List[str]) -> List[TextChunk]:
        chunks: List[TextChunk] = []
        for txt in text_inputs:
            if not txt.strip():
                continue
            for c in self.split_text_into_chunks(txt):
                chunks.append(TextChunk(text=c, metadata={"source": "raw_text"}))
        return chunks

    # -------------------------------------------
    # FILE HANDLERS
    # -------------------------------------------
    def process_image(self, file_path: str) -> List[TextChunk]:
        """Run doctr-based OCR service and emit callbacks."""
        # Emit stage start
        self._emit("on_stage_start", "OCR", {"file": file_path})

        try:
            image = Image.open(file_path).convert("RGB")
        except Exception as e:
            msg = f"Failed to open image {file_path}: {e}"
            self._emit("on_log", msg)
            self._emit("on_stage_end", "OCR", {"file": file_path, "error": str(e)})
            return []

        try:
            chunks = self.ocr_service.extract(image)
        except Exception as e:
            msg = f"OCR failed on {file_path}: {e}"
            self._emit("on_log", msg)
            self._emit("on_stage_end", "OCR", {"file": file_path, "error": str(e)})
            return []

        count = len(chunks.text_ocr_chunks) if hasattr(chunks, "text_ocr_chunks") else 0
        self._emit("on_stage_end", "OCR", {"file": file_path, "chunks": count})

        if count == 0:
            return []

        full_text = " ".join(c.text for c in chunks.text_ocr_chunks)

        return [
            TextChunk(text=t, metadata={"file_path": file_path, "content_type": "ocr"})
            for t in self.split_text_into_chunks(full_text)
        ]

    def process_audio(self, file_path: str) -> List[TextChunk]:
        self._emit("on_stage_start", "Transcription", {"file": file_path})
        result = self.transcription_service.transcribe(file_path)
        if not result:
            self._emit("on_stage_end", "Transcription", {"file": file_path, "success": False})
            return []

        self._emit("on_stage_end", "Transcription", {"file": file_path, "success": True})
        return [
            TextChunk(text=t, metadata=result.metadata)
            for t in self.split_text_into_chunks(result.text)
        ]

    def process_pdf(self, file_path: str) -> List[TextChunk]:
        self._emit("on_log", f"PDF processing not implemented for {file_path}")
        return []

    # -------------------------------------------
    # MAIN PROCESSOR
    # -------------------------------------------
    def process_inputs(self, text_inputs: List[str], file_paths: List[Union[str, bytes]]) -> TextChunks:
        all_chunks: List[TextChunk] = []

        # 1. Raw text
        self._emit("on_log", "Processing raw text inputs")
        all_chunks.extend(self.process_text_input(text_inputs))

        # 2. Uploaded files
        for fp in file_paths:
            if not isinstance(fp, str):
                continue

            ext = os.path.splitext(fp)[1].lower()

            if ext in self.IMAGE_EXTENSIONS:
                self._emit("on_log", f"Processing image: {fp}")
                all_chunks.extend(self.process_image(fp))

            elif ext in self.AUDIO_EXTENSIONS:
                self._emit("on_log", f"Processing audio: {fp}")
                all_chunks.extend(self.process_audio(fp))

            elif ext in self.PDF_EXTENSIONS:
                self._emit("on_log", f"Processing pdf: {fp}")
                all_chunks.extend(self.process_pdf(fp))

            else:
                self._emit("on_log", f"Unsupported file type: {fp}")

        return TextChunks(chunks=all_chunks)
