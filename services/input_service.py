# services/input_service.py

import os
from typing import List, Union, Optional
from PIL import Image
import asyncio
from PyPDF2 import PdfReader
import fitz
from io import BytesIO

from docx import Document
from pptx import Presentation

from schemas.input_schemas import TextChunk, TextChunks
from services.transcription_service import TranscriptionService
from cores.callbacks import PipelineCallback


class InputManager:
    """
    Converts inputs (text, images, audio, PDF, Word, PPTX, TXT)
    into unified TextChunks.
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
    PDF_EXTENSIONS = {".pdf"}
    TEXT_EXTENSIONS = {".txt"}
    WORD_EXTENSIONS = {".docx"}
    PPTX_EXTENSIONS = {".pptx"}

    def __init__(
        self,
        ocr_service,
        transcription_service: Optional[TranscriptionService] = None,
        chunk_size: int = 150,
        callbacks: Optional[List[PipelineCallback]] = None,
    ):
        """
        Args:
            ocr_service: MUST implement `.extract(image: PIL.Image)`
            transcription_service: audio handler
            chunk_size: max words per chunk
            callbacks: list of PipelineCallback instances
        """
        self.ocr_service = ocr_service
        self.transcription_service = transcription_service or TranscriptionService()
        self.chunk_size = chunk_size
        self.callbacks = callbacks or []

    # -------------------------------------------------------------------
    # EMIT HELPERS
    # -------------------------------------------------------------------
    async def _emit_async(self, name: str, *args, **kwargs):
        tasks = []
        for cb in self.callbacks:
            fn = getattr(cb, name, None)
            if fn is None:
                continue
            if asyncio.iscoroutinefunction(fn):
                tasks.append(fn(*args, **kwargs))
            else:
                loop = asyncio.get_running_loop()
                tasks.append(loop.run_in_executor(None, lambda: fn(*args, **kwargs)))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _emit(self, name: str, *args, **kwargs):
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                asyncio.create_task(self._emit_async(name, *args, **kwargs))
                return
        except RuntimeError:
            pass

        asyncio.run(self._emit_async(name, *args, **kwargs))

    # -------------------------------------------------------------------
    # TEXT UTILITIES
    # -------------------------------------------------------------------
    def split_text_into_chunks(self, text: str) -> List[str]:
        words = text.split()
        return [
            " ".join(words[i:i + self.chunk_size])
            for i in range(0, len(words), self.chunk_size)
        ]

    def process_text_input(self, text_inputs: List[str], verbose=False) -> List[TextChunk]:
        if verbose:
            print("[TEXT] Processing raw text inputs")
        chunks = []
        for txt in text_inputs:
            if not txt.strip():
                continue
            for part in self.split_text_into_chunks(txt):
                chunks.append(TextChunk(text=part, metadata={"source": "raw_text"}))
        return chunks

    # -------------------------------------------------------------------
    # TXT HANDLER
    # -------------------------------------------------------------------
    def process_text_file(self, file_path: str, verbose=False) -> List[TextChunk]:
        if verbose:
            print(f"[TXT] Reading text file: {file_path}")

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
        except Exception as e:
            if verbose:
                print(f"[TXT ERROR] {e}")
            return []

        if not content:
            return []

        chunks = [
            TextChunk(
                text=c,
                metadata={"file_path": file_path, "content_type": "txt", "source": "txt"},
            )
            for c in self.split_text_into_chunks(content)
        ]

        if verbose:
            print(f"[TXT] Extracted {len(chunks)} chunks")

        return chunks

    # -------------------------------------------------------------------
    # WORD HANDLER (.docx)
    # -------------------------------------------------------------------
    def process_word(self, file_path: str, verbose=False) -> List[TextChunk]:
        if verbose:
            print(f"[DOCX] Reading Word file: {file_path}")

        try:
            doc = Document(file_path)
        except Exception as e:
            if verbose:
                print(f"[DOCX ERROR] {e}")
            return []

        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if not paragraphs:
            return []

        full_text = "\n".join(paragraphs)

        chunks = [
            TextChunk(
                text=c,
                metadata={
                    "file_path": file_path,
                    "content_type": "docx",
                    "paragraphs": len(paragraphs),
                    "source": "word",
                },
            )
            for c in self.split_text_into_chunks(full_text)
        ]

        if verbose:
            print(f"[DOCX] Extracted {len(chunks)} chunks")

        return chunks

    # -------------------------------------------------------------------
    # PPTX HANDLER
    # -------------------------------------------------------------------
    def process_pptx(self, file_path: str, verbose=False) -> List[TextChunk]:
        if verbose:
            print(f"[PPTX] Reading PowerPoint: {file_path}")

        try:
            pres = Presentation(file_path)
        except Exception as e:
            if verbose:
                print(f"[PPTX ERROR] {e}")
            return []

        chunks = []
        total_slides = len(pres.slides)

        for idx, slide in enumerate(pres.slides, start=1):
            collected = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    collected.append(shape.text.strip())

            slide_text = "\n".join(collected).strip()

            chunks.append(
                TextChunk(
                    text=slide_text,
                    metadata={
                        "file_path": file_path,
                        "content_type": "pptx_slide",
                        "slide_number": idx,
                        "total_slides": total_slides,
                        "source": "pptx",
                    },
                )
            )

        if verbose:
            print(f"[PPTX] Extracted {len(chunks)} slide chunks")

        return chunks

    # -------------------------------------------------------------------
    # IMAGE HANDLER
    # -------------------------------------------------------------------
    def process_image(self, file_path: str, verbose=False) -> List[TextChunk]:
        self._emit("on_stage_start", "OCR", {"file": file_path})
        if verbose:
            print(f"[IMAGE] OCR on {file_path}")

        try:
            img = Image.open(file_path).convert("RGB")
        except Exception as e:
            self._emit("on_log", f"OCR image load failed: {e}")
            return []

        try:
            ocr = self.ocr_service.extract(img)
        except Exception as e:
            self._emit("on_log", f"OCR error: {e}")
            return []

        full_text = " ".join([c.text for c in ocr.text_ocr_chunks])
        chunks = [
            TextChunk(
                text=part,
                metadata={"file_path": file_path, "content_type": "ocr", "source": "image"},
            )
            for part in self.split_text_into_chunks(full_text)
        ]

        self._emit("on_stage_end", "OCR", {"file": file_path, "chunks": len(chunks)})
        return chunks

    # -------------------------------------------------------------------
    # AUDIO HANDLER
    # -------------------------------------------------------------------
    def process_audio(self, file_path: str, verbose=False) -> List[TextChunk]:
        self._emit("on_stage_start", "Transcription", {"file": file_path})
        if verbose:
            print(f"[AUDIO] Transcribing {file_path}")

        result = self.transcription_service.transcribe(file_path)
        if not result:
            return []

        chunks = [
            TextChunk(text=t, metadata=result.metadata)
            for t in self.split_text_into_chunks(result.text)
        ]

        self._emit("on_stage_end", "Transcription", {"file": file_path, "chunks": len(chunks)})
        return chunks

        # -------------------------------------------------------------------
    # PDF HANDLER
    # -------------------------------------------------------------------
    def process_pdf(self, file_path: str, verbose=True) -> List[TextChunk]:
        if verbose:
            print(f"\n--- PROCESSING PDF: {file_path} ---")

        self._emit("on_stage_start", "PDF", {"file": file_path})

        chunks = []
        text_pages = []


        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)

            for i in range(total_pages):
                page_number = i + 1

                # ========== NEW EVENT: PAGE START ==========
                self._emit("on_log", f"[PDF] Page {page_number} start")
                self._emit("on_stage_start", "page_start", {"page": page_number})

                page = reader.pages[i]
                txt = (page.extract_text() or "").strip()
                text_pages.append(txt)

                # ========== NEW EVENT: EMBEDDED TEXT ==========
                self._emit(
                    "on_log",
                    f"[PDF] Embedded text extracted | Page {page_number}/{total_pages} | {len(txt)} chars"
                )
                self._emit(
                    "on_stage_start",
                    "page_text",
                    {"page": page_number, "chars": len(txt)}
                )

                # Continue standard progress event
                self._emit(
                    "on_progress",
                    {"file": file_path, "page": page_number, "total": total_pages}
                )

                chunks.append(
                    TextChunk(
                        text=txt,
                        metadata={
                            "content_type": "pdf_text",
                            "page_number": page_number,
                            "total_pages": total_pages,
                            "file_path": file_path,
                            "source": "pdf",
                        },
                    )
                )

                # ========== NEW EVENT: PAGE DONE ==========
                self._emit("on_stage_end", "page_done", {"page": page_number})

        except Exception:
            chunks = []
            text_pages = []

    

        if verbose:
            print(f"[PDF] Finished extracting {len(chunks)} page-chunks")

        return chunks



    # -------------------------------------------------------------------
    # MAIN PROCESSOR
    # -------------------------------------------------------------------
    def process_inputs(self, text_inputs: List[str], file_paths: List[str], verbose=True) -> TextChunks:
        all_chunks = []

        # TEXT INPUTS
        all_chunks.extend(self.process_text_input(text_inputs, verbose=verbose))

        for fp in file_paths:
            if not isinstance(fp, str):
                continue

            ext = os.path.splitext(fp)[1].lower()

            if ext in self.IMAGE_EXTENSIONS:
                all_chunks.extend(self.process_image(fp, verbose=verbose))

            elif ext in self.AUDIO_EXTENSIONS:
                all_chunks.extend(self.process_audio(fp, verbose=verbose))

            elif ext in self.PDF_EXTENSIONS:
                all_chunks.extend(self.process_pdf(fp, verbose=verbose))

            elif ext in self.TEXT_EXTENSIONS:
                all_chunks.extend(self.process_text_file(fp, verbose=verbose))

            elif ext in self.WORD_EXTENSIONS:
                all_chunks.extend(self.process_word(fp, verbose=verbose))

            elif ext in self.PPTX_EXTENSIONS:
                all_chunks.extend(self.process_pptx(fp, verbose=verbose))

            else:
                if verbose:
                    print(f"[SKIP] Unsupported type: {fp}")

        return TextChunks(chunks=all_chunks)
