"""Bundled demo businesses load and produce the expected outcomes offline."""

from __future__ import annotations

import pytest

from demo import list_demo_businesses, load_demo_uploads
from document_processing.document_service import process_uploads
from service import analyze_documents


def test_demo_catalog_has_all_business():
    keys = {b["key"] for b in list_demo_businesses()}
    assert {"healthy", "medium_risk", "high_risk", "incomplete"} <= keys
    for b in list_demo_businesses():
        assert b["label"] and b["description"]


def test_load_demo_uploads_returns_files():
    key, uploads = load_demo_uploads("healthy")
    assert key == "healthy"
    assert len(uploads) >= 3
    assert all(u.size_bytes > 0 for u in uploads)


def test_unknown_demo_raises():
    with pytest.raises(ValueError, match="Unknown demo business"):
        load_demo_uploads("nope")


@pytest.mark.parametrize("key,risk,decision_contains", [
    ("healthy", "LOW", "eligible"),
    ("medium_risk", "MEDIUM", ""),
    ("high_risk", "HIGH", "Not recommended"),
    ("incomplete", "INCONCLUSIVE", "Insufficient"),
])
def test_demo_business_outcomes(key, risk, decision_contains):
    _, uploads = load_demo_uploads(key)
    report = analyze_documents(process_uploads(uploads))
    assert report.risk_level.value == risk
    if decision_contains:
        assert decision_contains.lower() in report.recommendation.decision.lower()


def test_high_risk_has_cross_document_finding():
    _, uploads = load_demo_uploads("high_risk")
    report = analyze_documents(process_uploads(uploads))
    assert report.cross_document_findings  # unpaid invoices vs receivables


def test_healthy_produces_loan_amount():
    _, uploads = load_demo_uploads("healthy")
    report = analyze_documents(process_uploads(uploads))
    assert report.recommendation.suggested_loan_amount is not None
