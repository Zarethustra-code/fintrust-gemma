"""PDF text extraction (text-layer only; no code/macros are ever executed).

Uses ``pypdf`` if installed. We only read the embedded text layer — we never run
JavaScript, open attachments, or follow actions inside the PDF. Scanned PDFs with
no text layer yield an empty string plus a warning (OCR is out of scope here).
"""

from __future__ import annotations

import io
import logging

from config import MAX_DOC_TEXT_CHARS

logger = logging.getLogger("fintrust.pdf")


def extract_text_from_pdf(content: bytes) -> tuple[str, list[str]]:
    """Return (text, warnings). Never raises for a malformed PDF."""
    warnings: list[str] = []
    try:
        import pypdf
    except Exception:  # pragma: no cover - dependency guard
        return "", ["PDF parsing unavailable (pypdf not installed)."]

    try:
        reader = pypdf.PdfReader(io.BytesIO(content))
    except Exception as exc:
        return "", [f"Could not read PDF: {exc.__class__.__name__}."]

    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")  # try an empty password only
        except Exception:
            return "", ["PDF is password-protected; text could not be extracted."]

    parts: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - defensive per-page
            warnings.append(f"Page {i} could not be parsed ({exc.__class__.__name__}).")
            continue
        if text.strip():
            parts.append(f"[page {i}]\n{text}")

    joined = "\n\n".join(parts)
    if not joined.strip():
        warnings.append("No extractable text layer found (scanned/image-only PDF?).")
    if len(joined) > MAX_DOC_TEXT_CHARS:
        joined = joined[:MAX_DOC_TEXT_CHARS]
        warnings.append("PDF text truncated to the size limit.")
    return joined, warnings


_MAX_RENDER_PAGES = 8


def render_pdf_to_images(content: bytes) -> list[bytes]:
    """Render PDF pages to PNG bytes for multimodal Gemma. [] if unavailable.

    Optional: needs ``pdf2image`` + the ``poppler`` binary. Used only for scanned
    PDFs (no text layer) when a multimodal Gemma backend is active; otherwise the
    pipeline falls back to OCR / text. Never raises.
    """
    try:
        from pdf2image import convert_from_bytes
    except Exception:  # pragma: no cover - optional dependency
        return []
    try:
        import io as _io

        pages = convert_from_bytes(content, fmt="png")[:_MAX_RENDER_PAGES]
        out: list[bytes] = []
        for page in pages:
            buf = _io.BytesIO()
            page.save(buf, format="PNG")
            out.append(buf.getvalue())
        return out
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("PDF-to-image render failed: %s", exc)
        return []
