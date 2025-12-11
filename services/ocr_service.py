from PIL import Image
import numpy as np
from doctr.models import ocr_predictor
from doctr.io import DocumentFile
from io import BytesIO

from schemas.ocr_schemas import TextOCRChunk, TextOCRChunks


class DoctrTextExtractor:
    """
    Wrapper for Doctr OCR that MERGES words into line-level chunks.
    This dramatically reduces the number of chunks and produces readable text.
    """

    def __init__(self, model: ocr_predictor):
        self._model = model

    def extract(self, image: Image.Image) -> TextOCRChunks:
        """
        Extract OCR text as line-level chunks (not word-level).
        """

        # Convert PIL image → PNG bytes for Doctr
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        img_bytes = buffer.getvalue()

        # Run Doctr model
        doc = DocumentFile.from_images(img_bytes)
        result = self._model(doc)

        width, height = image.size
        text_ocr_chunks = []

        # ---------------------------
        # LINE-LEVEL MERGING LOGIC
        # ---------------------------
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:

                    # Collect all words for this line
                    words = line.words
                    if not words:
                        continue

                    # Merge text from all words
                    line_text = " ".join([w.value for w in words]).strip()

                    # Build bounding box covering the entire line
                    xs = []
                    ys = []
                    for word in words:
                        (x_min, y_min), (x_max, y_max) = word.geometry
                        xs.extend([x_min * width, x_max * width])
                        ys.extend([y_min * height, y_max * height])

                    x_min_px = min(xs)
                    y_min_px = min(ys)
                    x_max_px = max(xs)
                    y_max_px = max(ys)

                    line_polygon = [
                        [x_min_px, y_min_px],      # TL
                        [x_max_px, y_min_px],      # TR
                        [x_max_px, y_max_px],      # BR
                        [x_min_px, y_max_px],      # BL
                    ]

                    # Average confidence for the whole line
                    avg_conf = float(np.mean([w.confidence for w in words]))

                    # Append as a single line chunk
                    text_ocr_chunks.append(
                        TextOCRChunk(
                            text=line_text,
                            text_bounding_box=line_polygon,
                            confidence_score=avg_conf
                        )
                    )

        return TextOCRChunks(text_ocr_chunks=text_ocr_chunks)
