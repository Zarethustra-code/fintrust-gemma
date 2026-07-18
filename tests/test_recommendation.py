"""Loan recommendation: conservative decisions + deterministic loan sizing."""

from __future__ import annotations

from financial.feature_extractor import build_features
from financial.metrics import compute_metrics
from financial.normalizer import normalize
from risk.recommendation import (
    INSUFFICIENT_DATA,
    NOT_RECOMMENDED,
    POTENTIALLY_ELIGIBLE,
    build_recommendation,
)
from risk.scorer import CreditScorer
from tests.conftest import make_extracted


def _recommend(values, series=None):
    ef = make_extracted(values, series=series or {})
    profile = normalize(ef).profile
    metrics, _ = compute_metrics(profile)
    fs = build_features(profile, metrics)
    scoring = CreditScorer().score(fs, metrics, profile)
    return build_recommendation(scoring, metrics, profile), scoring


def test_healthy_potentially_eligible_with_amount(healthy_values):
    rec, _ = _recommend(healthy_values)
    assert rec.decision == POTENTIALLY_ELIGIBLE
    assert rec.suggested_loan_amount is not None
    assert rec.suggested_loan_amount > 0
    assert rec.currency == "USD"
    assert rec.disclaimer  # always present


def test_high_risk_not_recommended_no_amount(high_risk_values):
    rec, _ = _recommend(high_risk_values)
    assert rec.decision == NOT_RECOMMENDED
    assert rec.suggested_loan_amount is None


def test_sparse_is_insufficient_data():
    rec, _ = _recommend({"invoice_total": 45_000})
    assert rec.decision == INSUFFICIENT_DATA
    assert rec.suggested_loan_amount is None


def test_loan_amount_deterministic(healthy_values):
    a, _ = _recommend(healthy_values)
    b, _ = _recommend(healthy_values)
    assert a.suggested_loan_amount == b.suggested_loan_amount  # deterministic


def test_negative_cash_flow_blocks_amount():
    # Low-risk-looking but negative OCF -> no amount, with a condition explaining why.
    rec, _ = _recommend({
        "revenue": 800_000, "net_profit": 40_000, "current_assets": 300_000,
        "current_liabilities": 120_000, "total_liabilities": 200_000, "equity": 400_000,
        "operating_cash_flow": -10_000,
    })
    assert rec.suggested_loan_amount is None
