"""Provenance (candidate values) and validated cross-document handling."""

from __future__ import annotations

from document_processing.document_service import ParsedDocument
from gemma.client import MockGemmaBackend
from gemma.extractor import extract_all
from models.financial import ExtractedFinancials, ExtractedValue
from financial.normalizer import normalize
from models.response import CrossDocumentFinding
from risk.cross_document import validate_cross_document


def _docs(*texts: str) -> list[ParsedDocument]:
    return [ParsedDocument(filename=f"d{i}.txt", text=t, size_bytes=len(t)) for i, t in enumerate(texts)]


def test_conflicting_values_kept_as_candidates():
    # Two documents report different revenue for the same business.
    docs = _docs(
        "Business Name: Acme\nCurrency: USD\nRevenue: 1,000,000\n",
        "Business Name: Acme\nCurrency: USD\nRevenue: 1,200,000\n",
    )
    ef = extract_all(docs, MockGemmaBackend()).extracted
    rev = ef.line_items["revenue"]
    assert len(rev.candidates) == 2                 # nothing overwritten
    assert rev.selection_reason and "conflicting" in rev.selection_reason
    assert rev.value in (1_000_000, 1_200_000)      # one was selected
    # every candidate carries its own source document
    assert {c.source_document for c in rev.candidates} == {"d0.txt", "d1.txt"}


def test_agreeing_values_recorded_as_confirmation():
    docs = _docs("Currency: USD\nRevenue: 500000\n", "Currency: USD\nRevenue: 500000\n")
    ef = extract_all(docs, MockGemmaBackend()).extracted
    rev = ef.line_items["revenue"]
    assert len(rev.candidates) == 2
    assert "confirmed" in (rev.selection_reason or "")


def test_currency_conflict_forces_manual_review():
    extracted = ExtractedFinancials(
        currency="USD",
        line_items={
            "revenue": ExtractedValue(value=1000, currency="USD"),
            "cash_balance": ExtractedValue(value=200, currency="EUR"),
        },
    )
    profile = normalize(extracted).profile
    result = validate_cross_document([], profile, extracted)
    assert result.force_manual_review is True
    assert any("currency" in r.lower() for r in result.review_reasons)


def test_period_mismatch_forces_manual_review():
    finding = CrossDocumentFinding(type="reporting_period_mismatch", message="FY2024 vs FY2025", severity="MEDIUM")
    extracted = ExtractedFinancials(currency="USD", line_items={})
    profile = normalize(extracted).profile
    result = validate_cross_document([finding], profile, extracted)
    assert result.force_manual_review is True


def test_revenue_deposit_mismatch_becomes_validated_flag():
    extracted = ExtractedFinancials(currency="USD", line_items={
        "revenue": ExtractedValue(value=1_000_000, currency="USD"),
        "cash_inflows": ExtractedValue(value=400_000, currency="USD"),
    })
    profile = normalize(extracted).profile
    finding = CrossDocumentFinding(type="revenue_vs_deposits", message="mismatch", severity="MEDIUM",
                                   documents=["is.txt", "bank.csv"])
    result = validate_cross_document([finding], profile, extracted)
    assert any(f.rule == "cross_doc_revenue_vs_deposits" for f in result.risk_flags)
    assert result.risk_flags[0].points > 0  # validated -> scored


def test_unvalidatable_mismatch_not_scored():
    # A revenue_vs_deposits finding with no deposits in the profile can't be
    # re-validated numerically, so it must NOT produce a scored risk flag.
    extracted = ExtractedFinancials(currency="USD", line_items={"revenue": ExtractedValue(value=1_000_000)})
    profile = normalize(extracted).profile
    finding = CrossDocumentFinding(type="revenue_vs_deposits", message="mismatch", severity="MEDIUM")
    result = validate_cross_document([finding], profile, extracted)
    assert not any(f.rule == "cross_doc_revenue_vs_deposits" for f in result.risk_flags)
