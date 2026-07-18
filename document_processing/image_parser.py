"""Image handling for scanned documents (PNG/JPG).

OCR is optional. If ``pytesseract`` + Pillow (and the Tesseract binary) are
present we run OCR; otherwise we return an empty string plus a clear warning so
the pipeline degrades gracefully (the document is still recorded, just with no
extractable text). We never execute anything embedded in an image.

For the offline demo and tests, images are provided with an accompanying text
sidecar so the workflow is fully reproducible without an OCR engine.
"""

from __future__ import annotations

import io
import logging

from config import MAX_DOC_TEXT_CHARS

logger = logging.getLogger("fintrust.image")


def ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
    except Exception:
        return False
    return True


def extract_text_from_image(content: bytes) -> tuple[str, list[str]]:
    """Return (text, warnings). OCR only if the optional stack is installed."""
    if not ocr_available():
        return "", [
            "Image OCR is not enabled (install pytesseract + Pillow + the Tesseract "
            "binary to read scanned images). The document was recorded but no text "
            "was extracted from it."
        ]
    try:
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(content))
        text = pytesseract.image_to_string(image) or ""
    except Exception as exc:
        return "", [f"OCR failed: {exc.__class__.__name__}."]

    warnings: list[str] = []
    if not text.strip():
        warnings.append("OCR produced no readable text from the image.")
    if len(text) > MAX_DOC_TEXT_CHARS:
        text = text[:MAX_DOC_TEXT_CHARS]
        warnings.append("OCR text truncated to the size limit.")
    return text, warnings
