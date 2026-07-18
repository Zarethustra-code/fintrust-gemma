"""Upload validation & filename sanitization.

Every uploaded file passes through here before any parser touches it. We check the
extension, the declared content-type, the size, and reject empty or unsafe files.
Filenames are sanitized to a safe basename so a crafted name (``../../etc/passwd``)
can never influence a path.

Raises :class:`FileValidationError` with a user-safe message on any violation; the
message never leaks internal paths.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

from config import (
    ALLOWED_EXTENSIONS,
    MAX_FILES_PER_REQUEST,
    max_upload_size_bytes,
    max_upload_size_mb,
)


class FileValidationError(ValueError):
    """Raised when an uploaded file is unsupported, oversized, empty or unsafe."""


# Human-readable list of accepted extensions (for /health and error messages).
ALLOWED_EXTENSIONS_HELP: list[str] = sorted(ALLOWED_EXTENSIONS)


@dataclass
class UploadedFile:
    """A received upload before parsing."""

    filename: str
    content: bytes
    content_type: Optional[str] = None

    @property
    def size_bytes(self) -> int:
        return len(self.content or b"")


_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_DOT = re.compile(r"\.{2,}")


def sanitize_filename(name: Optional[str]) -> str:
    """Return a safe basename: no directories, no traversal, printable chars only."""
    if not name:
        return "upload"
    # Drop any directory components from both separators, then take the basename.
    base = os.path.basename(name.replace("\\", "/").strip())
    base = _MULTI_DOT.sub(".", base)          # collapse ".." runs (traversal)
    base = _SAFE_CHARS.sub("_", base).strip("._")
    if not base:
        return "upload"
    return base[:128]


def _extension(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def validate_batch_count(count: int) -> None:
    """Reject a request with no files or too many files."""
    if count <= 0:
        raise FileValidationError("No files were uploaded.")
    if count > MAX_FILES_PER_REQUEST:
        raise FileValidationError(
            f"Too many files: {count} (max {MAX_FILES_PER_REQUEST} per request)."
        )


def validate_upload(uploaded: UploadedFile) -> str:
    """Validate one upload; return its sanitized filename or raise.

    Checks (in order): safe filename, allowed extension, non-empty, size cap,
    content-type consistency (lenient — extension is authoritative, but a wildly
    mismatched declared type is rejected).
    """
    safe_name = sanitize_filename(uploaded.filename)
    ext = _extension(safe_name)

    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file type '{ext or safe_name}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    size = uploaded.size_bytes
    if size == 0:
        raise FileValidationError(f"File '{safe_name}' is empty.")
    if size > max_upload_size_bytes():
        raise FileValidationError(
            f"File '{safe_name}' is too large "
            f"({size / (1024 * 1024):.1f} MB > {max_upload_size_mb()} MB limit)."
        )

    declared = (uploaded.content_type or "").split(";")[0].strip().lower()
    allowed_types = ALLOWED_EXTENSIONS[ext]
    # Empty/unknown declared types are tolerated (browsers vary); a declared type
    # that is clearly inconsistent with the extension is rejected.
    if declared and declared not in allowed_types and declared != "application/octet-stream":
        raise FileValidationError(
            f"File '{safe_name}' declares content-type '{declared}', which does not "
            f"match a {ext} file."
        )
    return safe_name
