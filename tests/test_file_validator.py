"""File validation & filename sanitization."""

from __future__ import annotations

import pytest

from config import max_upload_size_bytes
from document_processing.file_validator import (
    FileValidationError,
    UploadedFile,
    sanitize_filename,
    validate_batch_count,
    validate_upload,
)


@pytest.mark.parametrize("raw", [
    "../../etc/passwd",
    "..\\..\\windows\\system32.txt",
    "my report (final).pdf",
])
def test_sanitize_strips_paths(raw):
    out = sanitize_filename(raw)
    assert "/" not in out and "\\" not in out
    assert ".." not in out
    assert out  # never empty


def test_sanitize_empty_defaults():
    assert sanitize_filename("") == "upload"
    assert sanitize_filename(None) == "upload"


def test_valid_txt_upload():
    name = validate_upload(UploadedFile("statement.txt", b"hello", "text/plain"))
    assert name == "statement.txt"


def test_unsupported_extension_rejected():
    with pytest.raises(FileValidationError, match="Unsupported file type"):
        validate_upload(UploadedFile("malware.exe", b"MZ", "application/octet-stream"))


def test_empty_file_rejected():
    with pytest.raises(FileValidationError, match="empty"):
        validate_upload(UploadedFile("empty.csv", b"", "text/csv"))


def test_oversized_file_rejected():
    big = b"x" * (max_upload_size_bytes() + 1)
    with pytest.raises(FileValidationError, match="too large"):
        validate_upload(UploadedFile("big.txt", big, "text/plain"))


def test_content_type_mismatch_rejected():
    with pytest.raises(FileValidationError, match="does not match"):
        validate_upload(UploadedFile("doc.pdf", b"%PDF-1.4 fake", "image/png"))


def test_octet_stream_tolerated():
    # Browsers often send octet-stream; extension is authoritative.
    name = validate_upload(UploadedFile("book.xlsx", b"PK\x03\x04zip", "application/octet-stream"))
    assert name == "book.xlsx"


def test_batch_count_limits():
    with pytest.raises(FileValidationError, match="No files"):
        validate_batch_count(0)
    with pytest.raises(FileValidationError, match="Too many"):
        validate_batch_count(999)
    validate_batch_count(3)  # ok


def test_unsafe_filename_still_validates_by_sanitized_ext():
    # A traversal-y name with a good extension is sanitized to a safe basename.
    name = validate_upload(UploadedFile("../../x/report.csv", b"a,b\n1,2", "text/csv"))
    assert name == "report.csv"
