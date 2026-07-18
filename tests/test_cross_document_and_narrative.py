"""Cross-document consistency checks and the grounded Gemma narrative."""

from __future__ import annotations

from document_processing.document_service import ParsedDocument
from gemma.client import MockGemmaBackend
from gemma.extractor import extract_all
from gemma.mock_extraction import mock_cross_document, mock_narrative
from gemma.narrative import build_narrative_facts, generate_narrative
from service import analyze_documents


# --------------------------------------------------------------------------- #
# Cross-document consistency
# --------------------------------------------------------------------------- #
def test_currency_conflict_detected():
    facts = [
        {"filename": "a.txt", "currency": "USD", "reporting_period": "FY2025", "values": {}},
        {"filename": "b.txt", "currency": "EUR", "reporting_period": "FY2025", "values": {}},
    ]
    findings = mock_cross_document(facts)
    assert any(f["type"] == "currency_conflict" for f in findings)


def test_revenue_vs_deposits_detected():
    facts = [
        {"filename": "is.txt", "currency": "USD", "reporting_period": "FY2025", "values": {"revenue": 1_000_000}},
        {"filename": "bank.csv", "currency": "USD", "reporting_period": "FY2025", "values": {"cash_inflows": 500_000}},
    ]
    findings = mock_cross_document(facts)
    assert any(f["type"] == "revenue_vs_deposits" for f in findings)


def test_no_findings_when_consistent():
    facts = [
        {"filename": "a.txt", "currency": "USD", "reporting_period": "FY2025", "values": {"revenue": 1_000_000}},
        {"filename": "b.txt", "currency": "USD", "reporting_period": "FY2025", "values": {"cash_inflows": 1_010_000}},
    ]
    assert mock_cross_document(facts) == []


def test_single_document_has_no_cross_findings():
    docs = [ParsedDocument(filename="only.txt", text="Revenue: 100", size_bytes=12)]
    out = extract_all(docs, MockGemmaBackend())
    assert out.cross_document_findings == []


# --------------------------------------------------------------------------- #
# Narrative grounding
# --------------------------------------------------------------------------- #
def test_narrative_facts_only_from_report(high_risk_values, make_upload):
    from document_processing.document_service import process_uploads
    text = "\n".join(f"{k.replace('_',' ').title()}: {v}" for k, v in high_risk_values.items())
    report = analyze_documents(process_uploads([make_upload("d.txt", text.encode(), "text/plain")]))
    facts = build_narrative_facts(report)
    assert facts["risk_level"] == report.risk_level.value
    assert facts["credit_risk_score"] == report.credit_risk_score


def test_mock_narrative_grounded_and_deterministic():
    facts = {
        "risk_level": "HIGH", "credit_risk_score": 82, "business_health_score": 10,
        "confidence": "MEDIUM", "data_completeness_pct": 70,
        "top_flags": ["Net loss", "Negative cash flow"], "strengths": [],
    }
    a = mock_narrative(facts)
    b = mock_narrative(facts)
    assert a == b  # deterministic
    assert "HIGH" in a
    assert "82" in a


def test_narrative_disabled_returns_none(high_risk_values, make_upload):
    from document_processing.document_service import process_uploads
    report = analyze_documents(process_uploads([make_upload("d.txt", b"Revenue: 100\nNet Profit: -50\n", "text/plain")]))
    # override=False forces the narrative off regardless of env.
    assert generate_narrative(report, override=False) is None
