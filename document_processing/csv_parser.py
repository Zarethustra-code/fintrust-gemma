"""Tabular parsing for CSV, TXT and XLSX uploads.

CSV/TXT are decoded with the stdlib (no pandas dependency needed). XLSX is read
with ``openpyxl`` in ``read_only, data_only`` mode — formulas are read as their
last cached value and are **never evaluated**, so a spreadsheet cannot execute
anything. Everything degrades gracefully to an empty string plus a warning.
"""

from __future__ import annotations

import csv
import io
import logging

from config import MAX_DOC_TEXT_CHARS

logger = logging.getLogger("fintrust.tabular")


def _decode(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def extract_text_from_csv(content: bytes) -> tuple[str, list[str]]:
    """Return (text, warnings) for a CSV file, normalized to 'a | b | c' rows."""
    warnings: list[str] = []
    text = _decode(content)
    try:
        dialect = csv.Sniffer().sniff(text[:2048], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel  # sensible default
    rows: list[str] = []
    reader = csv.reader(io.StringIO(text), dialect)
    for row in reader:
        cells = [c.strip() for c in row]
        if any(cells):
            rows.append(" | ".join(cells))
    joined = "\n".join(rows)
    if not joined.strip():
        warnings.append("CSV contained no readable rows.")
    if len(joined) > MAX_DOC_TEXT_CHARS:
        joined = joined[:MAX_DOC_TEXT_CHARS]
        warnings.append("CSV text truncated to the size limit.")
    return joined, warnings


def extract_text_from_txt(content: bytes) -> tuple[str, list[str]]:
    """Return (text, warnings) for a plain-text file."""
    warnings: list[str] = []
    text = _decode(content)
    if not text.strip():
        warnings.append("Text file was empty after decoding.")
    if len(text) > MAX_DOC_TEXT_CHARS:
        text = text[:MAX_DOC_TEXT_CHARS]
        warnings.append("Text truncated to the size limit.")
    return text, warnings


def extract_text_from_xlsx(content: bytes) -> tuple[str, list[str]]:
    """Return (text, warnings) for an XLSX workbook (values only; no formula eval)."""
    warnings: list[str] = []
    try:
        import openpyxl
    except Exception:  # pragma: no cover - dependency guard
        return "", ["XLSX parsing unavailable (openpyxl not installed)."]

    try:
        wb = openpyxl.load_workbook(
            io.BytesIO(content), read_only=True, data_only=True, keep_links=False
        )
    except Exception as exc:
        return "", [f"Could not read XLSX: {exc.__class__.__name__}."]

    rows: list[str] = []
    for ws in wb.worksheets:
        rows.append(f"[sheet {ws.title}]")
        for row in ws.iter_rows(values_only=True):
            cells = ["" if c is None else str(c).strip() for c in row]
            if any(cells):
                rows.append(" | ".join(cells))
    try:
        wb.close()
    except Exception:  # pragma: no cover
        pass

    joined = "\n".join(rows)
    if not joined.strip():
        warnings.append("Workbook contained no readable cells.")
    if len(joined) > MAX_DOC_TEXT_CHARS:
        joined = joined[:MAX_DOC_TEXT_CHARS]
        warnings.append("XLSX text truncated to the size limit.")
    return joined, warnings
