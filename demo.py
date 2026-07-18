"""Bundled demo businesses — reliable, offline showcase for the hackathon.

Loads the fictional sample documents in ``data/demo_documents`` and turns them into
the same ``UploadedFile`` objects a browser upload produces, so ``/demo`` exercises
the *real* pipeline (parse → extract → score → report), not a shortcut. All figures
are illustrative and contain no real personal or financial information.
"""

from __future__ import annotations

import json
import mimetypes
import os
from typing import Optional

from document_processing.file_validator import UploadedFile

_HERE = os.path.dirname(os.path.abspath(__file__))
_MANIFEST_PATH = os.path.join(_HERE, "data", "sample_businesses", "manifest.json")
_DOCS_ROOT = os.path.join(_HERE, "data", "demo_documents")

_EXT_MIME = {
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _load_manifest() -> list[dict]:
    with open(_MANIFEST_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh).get("businesses", [])


def list_demo_businesses() -> list[dict]:
    """Public catalog for the UI selector: key, label, description."""
    return [
        {"key": b["key"], "label": b["label"], "description": b["description"]}
        for b in _load_manifest()
    ]


def _find(key: Optional[str]) -> dict:
    businesses = _load_manifest()
    if not businesses:
        raise ValueError("No demo businesses are configured.")
    if key is None:
        return businesses[0]
    for b in businesses:
        if b["key"] == key:
            return b
    valid = ", ".join(b["key"] for b in businesses)
    raise ValueError(f"Unknown demo business '{key}'. Choose one of: {valid}.")


def load_demo_uploads(key: Optional[str] = None) -> tuple[str, list[UploadedFile]]:
    """Return (business_key, uploads) for the selected demo business."""
    business = _find(key)
    doc_dir = os.path.join(_DOCS_ROOT, business["doc_dir"])
    uploads: list[UploadedFile] = []
    for name in business["files"]:
        path = os.path.join(doc_dir, name)
        with open(path, "rb") as fh:
            content = fh.read()
        ext = os.path.splitext(name)[1].lower()
        content_type = _EXT_MIME.get(ext) or mimetypes.guess_type(name)[0]
        uploads.append(UploadedFile(filename=name, content=content, content_type=content_type))
    return business["key"], uploads
