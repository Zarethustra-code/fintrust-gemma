"""Streamed upload limits, multimodal fallback ordering, and report extras."""

from __future__ import annotations

from document_processing.document_service import ParsedDocument
from gemma.client import MockGemmaBackend
from gemma.extractor import extract_all


# --------------------------------------------------------------------------- #
# Multimodal fallback ordering
# --------------------------------------------------------------------------- #
class _MultimodalBackend(MockGemmaBackend):
    name = "fake_mm"

    @property
    def supports_multimodal(self) -> bool:
        return True

    def extract_multimodal(self, filename, images):
        # Pretend a vision model read the image.
        return {"currency": "USD", "line_items": {"revenue": {"value": 777, "confidence": 0.8}}}


def test_multimodal_used_when_supported_and_images_present():
    doc = ParsedDocument(filename="scan.png", text="", size_bytes=10, images=[b"\x89PNGfake"])
    out = extract_all([doc], _MultimodalBackend())
    assert out.multimodal_used is True
    assert out.extracted.value("revenue") == 777


def test_falls_back_to_text_when_multimodal_unsupported():
    # Mock backend does not support multimodal -> uses OCR/text, not images.
    doc = ParsedDocument(filename="scan.png", text="Revenue: 500\n", size_bytes=12, images=[b"img"])
    out = extract_all([doc], MockGemmaBackend())
    assert out.multimodal_used is False
    assert out.extracted.value("revenue") == 500


def test_multimodal_falls_back_when_it_returns_nothing():
    class _EmptyMM(_MultimodalBackend):
        def extract_multimodal(self, filename, images):
            return None  # vision produced nothing usable

    doc = ParsedDocument(filename="scan.png", text="Revenue: 42\n", size_bytes=12, images=[b"img"])
    out = extract_all([doc], _EmptyMM())
    assert out.multimodal_used is False
    assert out.extracted.value("revenue") == 42


# --------------------------------------------------------------------------- #
# Streamed / size-guarded uploads
# --------------------------------------------------------------------------- #
def test_oversized_upload_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    big = b"x" * (2 * 1024 * 1024)  # 2 MB > 1 MB cap
    r = client.post("/analyze", files=[("files", ("big.txt", big, "text/plain"))])
    assert r.status_code == 400
    assert "limit" in r.json()["detail"].lower()


def test_normal_upload_within_limit(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "15")
    r = client.post("/analyze", files=[("files", ("ok.txt", b"Revenue: 100000\nNet Profit: 10000\n", "text/plain"))])
    assert r.status_code == 200


# --------------------------------------------------------------------------- #
# Report extras: processing metadata, tool calls, financing capacity
# --------------------------------------------------------------------------- #
def test_report_has_processing_and_tool_calls(client):
    r = client.post("/demo", json={"business": "healthy"}).json()
    p = r["processing"]
    assert p["gemma_backend"] == "mock"
    assert p["tool_calls_executed"] >= 1
    assert p["extraction_confidence"] is not None
    assert "extraction" in p["stage_timings_ms"]
    assert p["total_ms"] >= 0
    assert any(c["name"] == "calculate_credit_score" for c in r["tool_calls"])


def test_financing_capacity_language(client):
    r = client.post("/demo", json={"business": "healthy"}).json()
    rec = r["recommendation"]
    assert rec["indicative_financing_capacity"] is not None
    assert rec["indicative_financing_capacity"] == rec["suggested_loan_amount"]  # deprecated mirror
    assert rec["capacity_basis"] and "approval" in rec["capacity_basis"].lower()


def test_incomplete_has_null_health_and_gated_anomaly(client):
    r = client.post("/demo", json={"business": "incomplete"}).json()
    assert r["business_health_score"] is None            # not 50
    assert r["score_breakdown"]["anomaly_gated"] is True
    assert r["tool_calls"] == []                          # nothing to call
