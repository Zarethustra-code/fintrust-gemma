"""Document service — validate, parse, and package uploads for extraction.

This is the single entry point the API uses. It validates each upload, dispatches
to the right parser by extension, and returns a list of :class:`ParsedDocument`.
It also scans extracted text for prompt-injection markers and records them as
warnings — a first-line defense complementing the strict document/instruction
separation enforced later in ``gemma.prompts``.

Nothing here logs document *contents*: only filenames, sizes and counts, to avoid
persisting potentially sensitive financial data.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

from document_processing.csv_parser import (
    extract_text_from_csv,
    extract_text_from_txt,
    extract_text_from_xlsx,
)
from document_processing.file_validator import (
    FileValidationError,
    UploadedFile,
    validate_batch_count,
    validate_upload,
)
from document_processing.image_parser import extract_text_from_image
from document_processing.pdf_parser import extract_text_from_pdf

logger = logging.getLogger("fintrust.documents")

# Phrases that look like an attempt to hijack the model via document content.
# We do not try to be exhaustive — the real defense is treating the document as
# inert data (see gemma/prompts.py). Matches only add a warning; nothing is
# silently dropped.
_INJECTION_PATTERNS = [
    re.compile(r"ignore (all|any|previous|the above)", re.IGNORECASE),
    re.compile(r"disregard (all|any|previous|the above)", re.IGNORECASE),
    re.compile(r"you are (now|a) ", re.IGNORECASE),
    re.compile(r"system prompt", re.IGNORECASE),
    re.compile(r"</?(system|instruction|assistant)>", re.IGNORECASE),
    re.compile(r"override (the )?(instructions|rules)", re.IGNORECASE),
]


@dataclass
class ParsedDocument:
    """A validated, parsed upload ready for extraction.

    ``images`` carries page/photo bytes for the multimodal path (see the extractor):
    when a multimodal Gemma backend is active these are fed to the model directly;
    otherwise the pipeline falls back to the OCR/text in ``text``.
    """

    filename: str
    text: str
    size_bytes: int
    document_type: str = "unknown_financial_document"
    status: str = "processed"
    warnings: list[str] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)


def detect_injection_markers(text: str) -> list[str]:
    """Return human-readable notes for any prompt-injection-looking content."""
    found: list[str] = []
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            found.append(
                "Document contains text resembling an instruction to the AI "
                f"('{pat.pattern}'); it is treated as inert data, not a command."
            )
    return found


def _parse_by_extension(safe_name: str, content: bytes) -> tuple[str, list[str]]:
    ext = os.path.splitext(safe_name)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(content)
    if ext == ".csv":
        return extract_text_from_csv(content)
    if ext == ".txt":
        return extract_text_from_txt(content)
    if ext == ".xlsx":
        return extract_text_from_xlsx(content)
    if ext in (".png", ".jpg", ".jpeg"):
        return extract_text_from_image(content)
    # Should be unreachable — validate_upload gates the extensions.
    return "", [f"No parser for '{ext}'."]


def _collect_images(safe_name: str, content: bytes, text: str) -> tuple[list[bytes], list[str]]:
    """Image bytes for the multimodal path, following the preferred order.

    1. Photographed / scanned images (PNG/JPG) -> the raw image.
    2. Scanned PDFs (no text layer) -> rendered page images (optional pdf2image).
    Text-bearing documents carry no images (text extraction is sufficient).
    """
    ext = os.path.splitext(safe_name)[1].lower()
    if ext in (".png", ".jpg", ".jpeg"):
        return [content], []
    if ext == ".pdf" and not text.strip():
        from document_processing.pdf_parser import render_pdf_to_images

        images = render_pdf_to_images(content)
        if images:
            return images, [
                f"Scanned PDF: rendered {len(images)} page image(s) for multimodal "
                "extraction (used only when a multimodal Gemma backend is active)."
            ]
    return [], []


def parse_document(uploaded: UploadedFile) -> ParsedDocument:
    """Validate + parse a single upload. Raises FileValidationError if invalid."""
    safe_name = validate_upload(uploaded)  # raises on any violation
    text, warnings = _parse_by_extension(safe_name, uploaded.content)
    images, image_warnings = _collect_images(safe_name, uploaded.content, text)
    warnings = list(warnings) + image_warnings + detect_injection_markers(text)
    return ParsedDocument(
        filename=safe_name,
        text=text,
        size_bytes=uploaded.size_bytes,
        warnings=warnings,
        images=images,
    )


def process_uploads(files: list[UploadedFile]) -> list[ParsedDocument]:
    """Validate the batch, then parse each file.

    The batch-count check runs first (a whole-request rule). Individual invalid
    files raise :class:`FileValidationError` — the API surfaces that as a 400 so
    the user gets a clear, per-file message rather than a partial result.
    """
    validate_batch_count(len(files))
    parsed: list[ParsedDocument] = []
    for uploaded in files:
        parsed.append(parse_document(uploaded))
    logger.info("Processed %d document(s).", len(parsed))
    return parsed
