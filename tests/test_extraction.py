"""Gemma extraction: mock backend, schema validation, hallucination prevention,
and malformed-output handling."""

from __future__ import annotations

from document_processing.document_service import ParsedDocument
from gemma.client import (
    MockGemmaBackend,
    extract_json,
    get_gemma_client,
    reset_gemma_clients,
)
from gemma.extractor import extract_all
from gemma.schemas import DocumentExtraction, coerce_number


# --------------------------------------------------------------------------- #
# coerce_number (untrusted value coercion)
# --------------------------------------------------------------------------- #
def test_coerce_number_variants():
    assert coerce_number("1,200,000") == 1_200_000.0
    assert coerce_number("$45,000") == 45_000.0
    assert coerce_number("(12,500)") == -12_500.0  # accounting negative
    assert coerce_number(1000) == 1000.0
    assert coerce_number(None) is None
    assert coerce_number("n/a") is None
    assert coerce_number(True) is None  # bool is not a number here


# --------------------------------------------------------------------------- #
# Schema validation & anti-hallucination
# --------------------------------------------------------------------------- #
def test_unknown_line_item_dropped():
    """A model that invents a field name has it silently dropped."""
    ext = DocumentExtraction.model_validate({
        "line_items": {"revenue": {"value": 100}, "totally_made_up_metric": {"value": 999}},
    })
    assert "revenue" in ext.line_items
    assert "totally_made_up_metric" not in ext.line_items


def test_invalid_document_type_falls_back():
    ext = DocumentExtraction.model_validate({"document_type": "crypto_whitepaper"})
    assert ext.document_type == "unknown_financial_document"


def test_missing_value_is_none_not_zero():
    ext = DocumentExtraction.model_validate({"line_items": {"revenue": {"value": None}}})
    assert ext.line_items["revenue"].value is None


def test_confidence_clamped():
    ext = DocumentExtraction.model_validate({"line_items": {"revenue": {"value": 1, "confidence": 5}}})
    assert ext.line_items["revenue"].confidence == 1.0


# --------------------------------------------------------------------------- #
# JSON parsing failures
# --------------------------------------------------------------------------- #
def test_extract_json_handles_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_finds_embedded_object():
    assert extract_json('Sure! Here you go: {"document_type": "invoice"} done.') == {"document_type": "invoice"}


def test_extract_json_returns_none_on_garbage():
    assert extract_json("this is not json at all") is None
    assert extract_json("") is None


def test_malformed_extraction_degrades_gracefully():
    """A backend returning a non-dict extraction yields an empty (not crashing) result."""
    class BrokenBackend(MockGemmaBackend):
        name = "broken"
        def extract(self, filename, text):
            return ["not", "a", "dict"]  # invalid shape

    docs = [ParsedDocument(filename="x.txt", text="Revenue: 100", size_bytes=12)]
    out = extract_all(docs, BrokenBackend())
    # No figures extracted, a warning recorded on the document, no exception.
    assert out.extracted.line_items == {}
    assert any("malformed" in w for w in out.documents[0].warnings)


# --------------------------------------------------------------------------- #
# Mock backend end-to-end extraction
# --------------------------------------------------------------------------- #
def test_mock_backend_default(monkeypatch):
    monkeypatch.setenv("GEMMA_BACKEND", "mock")
    reset_gemma_clients()
    assert get_gemma_client().name == "mock"
    assert get_gemma_client().available is True


def test_mock_extracts_and_merges(income_statement_txt):
    docs = [ParsedDocument(
        filename="is.txt", text=income_statement_txt.decode(), size_bytes=len(income_statement_txt),
    )]
    out = extract_all(docs, MockGemmaBackend())
    ef = out.extracted
    assert ef.business_name == "Acme Ltd"
    assert ef.currency == "USD"
    assert ef.value("revenue") == 1_000_000
    assert ef.value("net_profit") == 150_000
    # provenance preserved
    assert ef.line_items["revenue"].source_document == "is.txt"
    assert ef.line_items["revenue"].evidence


def test_operating_cash_flow_not_confused_with_cash_balance():
    text = "Operating Cash Flow: 80000\nCash Balance: 45000\n"
    docs = [ParsedDocument(filename="cf.txt", text=text, size_bytes=len(text))]
    ef = extract_all(docs, MockGemmaBackend()).extracted
    assert ef.value("operating_cash_flow") == 80000
    assert ef.value("cash_balance") == 45000


def test_unpaid_invoices_not_confused_with_paid():
    text = "Paid Invoices: 390000\nUnpaid Invoices: 250000\n"
    docs = [ParsedDocument(filename="inv.txt", text=text, size_bytes=len(text))]
    ef = extract_all(docs, MockGemmaBackend()).extracted
    assert ef.value("paid_invoices") == 390000
    assert ef.value("unpaid_invoices") == 250000
