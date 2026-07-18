"""Hybrid scorer: boundaries, INCONCLUSIVE, completeness, health vs risk."""

from __future__ import annotations

from financial.feature_extractor import build_features
from financial.metrics import compute_metrics
from financial.normalizer import normalize
from models.response import Confidence, RiskLevel
from risk.scorer import CreditScorer
from tests.conftest import make_extracted


def _score(values, series=None):
    ef = make_extracted(values, series=series or {})
    profile = normalize(ef).profile
    metrics, _ = compute_metrics(profile)
    fs = build_features(profile, metrics)
    return CreditScorer().score(fs, metrics, profile), metrics, profile


def test_scores_within_bounds(healthy_values, high_risk_values):
    for vals in (healthy_values, high_risk_values):
        result, _, _ = _score(vals)
        assert 0 <= result.credit_risk_score <= 100
        assert 0 <= result.business_health_score <= 100


def test_healthy_is_low_risk(healthy_values):
    result, _, _ = _score(healthy_values)
    assert result.risk_level == RiskLevel.LOW
    assert result.business_health_score >= 70
    assert not result.flags


def test_high_risk_is_high(high_risk_values):
    result, _, _ = _score(high_risk_values)
    assert result.risk_level == RiskLevel.HIGH
    assert result.credit_risk_score >= 60
    assert result.business_health_score <= 30
    assert result.flags


def test_sparse_data_is_inconclusive():
    # Only an invoice total -> nothing to compute, no rule fires -> INCONCLUSIVE.
    result, _, _ = _score({"invoice_total": 45_000})
    assert result.risk_level == RiskLevel.INCONCLUSIVE
    assert result.confidence == Confidence.LOW
    assert result.data_completeness < 0.45


def test_confirmed_rule_overrides_inconclusive():
    # Sparse data, but a confirmed net loss + negative cash flow -> not INCONCLUSIVE.
    result, _, _ = _score({"revenue": 100_000, "net_profit": -50_000, "operating_cash_flow": -20_000})
    assert result.risk_level != RiskLevel.INCONCLUSIVE
    assert result.flags


def test_health_is_not_inverse_of_risk(healthy_values):
    # A data-starved profile is low-risk-by-absence but health is neutral/unknown,
    # so health != 100 - risk.
    result, _, _ = _score({"invoice_total": 45_000})
    assert result.credit_risk_score == 0
    assert result.business_health_score != 100  # not simply the inverse


def test_breakdown_is_traceable(high_risk_values):
    result, _, _ = _score(high_risk_values)
    bd = result.breakdown
    assert bd.rule_penalty_total > 0
    assert bd.raw_total >= bd.rule_penalty_total
    assert len(bd.rule_penalties) == len(result.flags)
    assert 0.0 <= bd.data_completeness <= 1.0


def test_explanation_mentions_score(healthy_values):
    result, _, _ = _score(healthy_values)
    assert "risk" in result.explanation.lower()
