# services/pipeline_manager.py
"""
PipelineManager
---------------
A unified high-level orchestrator for your entire RAG pipeline.
"""

import os
from typing import List, Optional

# Services
from services.cleaning_service import TextCleaner
from services.input_service import InputManager
from services.embedding_service import EmbeddingService
from services.index_service import FaissIndexManager
from services.llm_service import GeminiLLMAgent
from services.ocr_service import DoctrTextExtractor
from cores.callbacks import PipelineCallback
from services.transcription_service import TranscriptionService

# Schemas
from schemas.input_schemas import TextChunks, TextChunk
from schemas.embedding_schemas import TextEmbeddings

# OCR model
from doctr.models import ocr_predictor


# ============================================================
# PipelineManager (SYNC callback-safe)
# ============================================================
class PipelineManager:
    def __init__(
        self,
        faiss_dim: int = 384,
        faiss_index_path: str = "rag_index",
        google_api_key: Optional[str] = None,
        llm_model_name: str = "gemini-2.5-flash-lite",
        callbacks: Optional[List[PipelineCallback]] = None,
    ):
        self.callbacks = callbacks or []

        # Core services
        self.cleaner = TextCleaner(lowercase=True)

        # Load OCR model (Doctr)
        doctr_model = ocr_predictor(pretrained=True)
        self.ocr_service = DoctrTextExtractor(doctr_model)

        # Create ONE transcription service for the entire system
        self.transcription_service = TranscriptionService(model_size="small")

        # InputManager now receives BOTH OCR + Transcription Service
        self.input_manager = InputManager(
            ocr_service=self.ocr_service,
            transcription_service=self.transcription_service,
            chunk_size=150,
            callbacks=self.callbacks,
        )

        # Embedding + Index
        self.embedder = EmbeddingService(callbacks=self.callbacks)
        self.index = FaissIndexManager(dim=faiss_dim)
        self.index_path = faiss_index_path

        # LLM agent
        self.llm = GeminiLLMAgent(
            model_name=llm_model_name,
            api_key=google_api_key,
            system_prompt="You are a helpful RAG assistant.",
            callbacks=self.callbacks,
        )

        # Load FAISS index if exists
        if os.path.exists(f"{faiss_index_path}.index"):
            try:
                self.index.load(faiss_index_path)
                print(f"[PipelineManager] Loaded existing FAISS index: {faiss_index_path}")
            except Exception:
                print("[PipelineManager] Failed to load FAISS index, creating new one.")
                self.index.create_new_index()
        else:
            print("[PipelineManager] Creating new FAISS index...")
            self.index.create_new_index()


    # -------------------------------------------------------
    # CALLBACK HELPERS (sync)
    # -------------------------------------------------------
    def _stage_start(self, stage: str, payload: dict):
        for cb in self.callbacks:
            cb.sync_on_stage_start(stage, payload)

    def _stage_end(self, stage: str, payload: dict):
        for cb in self.callbacks:
            cb.sync_on_stage_end(stage, payload)

    def _log(self, msg: str):
        for cb in self.callbacks:
            cb.sync_on_log(msg)

    def _progress(self, value: float):
        for cb in self.callbacks:
            cb.sync_on_progress(value)

    def _retrieval(self, results):
        for cb in self.callbacks:
            cb.sync_on_retrieval(results)

    # -------------------------------------------------------
    # INGESTION PIPELINE
    # -------------------------------------------------------
    def ingest(self, text_inputs: List[str], file_paths: List[str]) -> TextEmbeddings:

        self._stage_start("Ingestion",
            {"text_inputs": len(text_inputs), "files": len(file_paths)}
        )

        self._log("[PipelineManager] Converting inputs to chunks")
        chunks: TextChunks = self.input_manager.process_inputs(text_inputs, file_paths)
        self._progress(10.0)

        self._log("[PipelineManager] Cleaning text")
        cleaned_chunks = self.cleaner.process_chunks(chunks)
        self._progress(30.0)

        self._stage_start("Embedding", {"count": len(cleaned_chunks.chunks)})
        self._log("[PipelineManager] Generating embeddings")
        embedded = self.embedder.embed_chunks(cleaned_chunks)
        self._stage_end("Embedding", {"vectors": len(embedded.embeddings)})
        self._progress(70.0)

        self._log("[PipelineManager] Indexing embeddings")
        self.index.add_embeddings(embedded)
        self.index.save(self.index_path)
        self._stage_end("Indexing", {"index_path": self.index_path, "added": len(embedded.embeddings)})
        self._progress(100.0)

        self._stage_end("Ingestion", {"success": True, "items": len(embedded.embeddings)})
        print("[PipelineManager] Ingestion complete.")

        return embedded

    # -------------------------------------------------------
    # RETRIEVAL PIPELINE
    # -------------------------------------------------------
    def retrieve(self, query: str, k: int = 3):

        self._stage_start("Retrieval", {"query": query, "k": k})
        self._log("[PipelineManager] Retrieving relevant chunks...")

        query_emb = self.embedder.embed_text(query)
        results = self.index.search_by_vector(query_emb.embedding, k=k)

        self._retrieval(results)
        self._stage_end("Retrieval", {"count": len(results)})

        return results

    # -------------------------------------------------------
    # GENERATION PIPELINE
    # -------------------------------------------------------
    def answer_question(self, question: str, k: int = 3):
        """
        Run the retrieval-augmented generation flow and return an LLMResponse.
        If the LLM returns an empty string, we treat this as failure.
        """

        self._stage_start("RAG", {"question": question})
        self._log("[PipelineManager] Running retrieval-augmented generation...")

        retrieved = self.retrieve(question, k=k)

        context = "\n\n".join(
            f"[Ref {i+1}] {r['text']}" for i, r in enumerate(retrieved)
        )

        prompt = (
            f"Use the context below to answer the question.\n\n"
            f"=== CONTEXT ===\n{context}\n\n"
            f"=== QUESTION ===\n{question}"
        )

        self._log("[PipelineManager] Sending prompt to LLM")
        response = self.llm.send_text_prompt(prompt)

        # Validate response content: not None and contains non-whitespace text
        answer_text = ""
        try:
            answer_text = getattr(response, "answer", "") or ""
        except Exception:
            answer_text = str(response)

        if response and isinstance(answer_text, str) and answer_text.strip():
            self._stage_end("RAG", {"success": True})
            self._log("[PipelineManager] LLM returned a response")
        else:
            self._stage_end("RAG", {"success": False})
            self._log("[PipelineManager] LLM returned empty or invalid response")

        return response
