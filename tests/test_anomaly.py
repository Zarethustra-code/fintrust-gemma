"""Isolation Forest anomaly model: trains, scores in range, deterministic."""

from __future__ import annotations

from financial.feature_extractor import FINANCIAL_FEATURE_ORDER, IMPUTATION_DEFAULTS
from risk.anomaly_model import AnomalyModel, get_anomaly_model


def _healthy_vector() -> list[float]:
    return [IMPUTATION_DEFAULTS[name] for name in FINANCIAL_FEATURE_ORDER]


def test_model_loads_or_trains_and_is_fitted():
    model = get_anomaly_model()
    assert model.is_fitted
    assert model.feature_order == list(FINANCIAL_FEATURE_ORDER)


def test_score_in_range():
    model = get_anomaly_model()
    score = model.score(_healthy_vector())
    assert 0.0 <= score <= 100.0


def test_healthy_profile_scores_low():
    # The imputation prior is a "typical healthy SME" and should not look anomalous.
    model = get_anomaly_model()
    assert model.score(_healthy_vector()) < 50.0


def test_extreme_profile_scores_higher():
    """A comprehensively distressed profile is flagged as anomalous vs a healthy one."""
    model = get_anomaly_model()
    distressed = {
        "revenue_growth": -40.0, "gross_margin": 5.0, "net_profit_margin": -80.0,
        "operating_margin": -30.0, "current_ratio": 0.1, "quick_ratio": 0.05,
        "debt_to_equity": 25.0, "debt_to_assets": 1.5, "debt_service_coverage_ratio": 0.1,
        "cash_flow_coverage": -0.5, "receivables_collection_ratio": 0.9,
        "overdue_invoice_ratio": 80.0, "expense_ratio": 1.5,
        "cash_reserve_coverage_months": 0.05, "transaction_volatility": 2.0,
        "revenue_concentration": 0.9, "working_capital_ratio": -0.5,
        "operating_cash_flow_margin": -0.4, "avg_invoice_payment_delay_days": 200.0,
    }
    vec = [distressed[n] for n in FINANCIAL_FEATURE_ORDER]
    assert model.score(vec) > model.score(_healthy_vector())
    assert model.score(vec) > 50.0


def test_training_is_deterministic():
    rows = [{name: IMPUTATION_DEFAULTS[name] for name in FINANCIAL_FEATURE_ORDER} for _ in range(30)]
    vectors = [[r[name] for name in FINANCIAL_FEATURE_ORDER] for r in rows]
    m1 = AnomalyModel().train(vectors)
    m2 = AnomalyModel().train(vectors)
    v = _healthy_vector()
    assert m1.score(v) == m2.score(v)  # fixed seed -> identical
