# test_input_manager.py

import os
from pathlib import Path

# --- REAL SERVICES ---
from services.input_service import InputManager
from services.ocr_service import DoctrTextExtractor
from services.transcription_service import TranscriptionService
from schemas.input_schemas import TextChunks

# doctr OCR model
from doctr.models import ocr_predictor


# -----------------------------------------------------------
# 1. Initialize REAL Doctr OCR service
# -----------------------------------------------------------
print("Loading Doctr OCR model (please wait)...")

# pretrained=True loads detection+recognition pipeline
doctr_model = ocr_predictor(pretrained=True)
ocr_service = DoctrTextExtractor(model=doctr_model)


# -----------------------------------------------------------
# 2. Initialize REAL Transcription service (Faster Whisper)
# -----------------------------------------------------------
print("Loading Whisper transcription model...")

transcription_service = TranscriptionService(model_size="tiny")


# -----------------------------------------------------------
# 3. Create InputManager with REAL services
# -----------------------------------------------------------
manager = InputManager(
    ocr_service=ocr_service,
    transcription_service=transcription_service,
    chunk_size=80
)


# -----------------------------------------------------------
# 4. Test files — update paths to real files on your machine
# -----------------------------------------------------------
TEST_FILES = [
    r"C:\Users\Dream\Downloads\EMLE Content\1.jpg",
    r"C:\Users\Dream\Downloads\EMLE Content\2.jpg",
    r"C:\Users\Dream\Downloads\EMLE Content\EMLE Golden File.pdf",
    r"C:\Users\Dream\Downloads\EMLE Content\lecture.mp3",
]

RAW_TEXTS = [
    "This is a sample raw text that should be chunked.",
    "Another text input for testing purposes."
]


# -----------------------------------------------------------
# 5. Verify files exist
# -----------------------------------------------------------
print("\nChecking test files:")
for f in TEST_FILES:
    if Path(f).exists():
        print(f"  ✓ FOUND  {f}")
    else:
        print(f"  ✗ MISSING FILE — {f}")


# -----------------------------------------------------------
# 6. Run pipeline
# -----------------------------------------------------------
print("\n===== Running InputManager.process_inputs() =====\n")

result: TextChunks = manager.process_inputs(
    text_inputs=RAW_TEXTS,
    file_paths=TEST_FILES
)


# -----------------------------------------------------------
# 7. Print results
# -----------------------------------------------------------
print("\n==============================================")
print(f" TOTAL CHUNKS EXTRACTED: {len(result.chunks)}")
print("==============================================\n")

for i, chunk in enumerate(result.chunks, start=1):
    print(f"\n----------------------- Chunk {i} -----------------------")
    print("TEXT:")
    print(chunk.text[:600])   # preview only first 600 chars
    print("\nMETADATA:")
    for k, v in chunk.metadata.items():
        print(f"  {k}: {v}")

print("\n========================= DONE =========================\n")
