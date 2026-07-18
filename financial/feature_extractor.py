"""SME financial feature vector for the Isolation Forest.

Replaces the token feature vector with a **scale-free** SME financial profile:
almost every feature is a ratio or percentage, so a corner shop and a mid-size
firm sit in the same space and the anomaly model compares *shape*, not size.

Two philosophies, preserved from the original architecture:

* Missing values are imputed to a **healthy-SME prior** (``IMPUTATION_DEFAULTS``)
  so absence of data is treated *neutrally* by the ML model — never as risk.
* ``data_completeness`` (fraction of features actually observed) is tracked so the
  scorer can down-weight the anomaly signal on sparse profiles and mark the
  verdict INCONCLUSIVE when too little was observed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from models.financial import FinancialProfile
from models.response import FinancialMetrics

# Canonical, scale-free feature schema (single source of truth for the ML layer).
FINANCIAL_FEATURE_ORDER: list[str] = [
    "revenue_growth",                 # %
    "gross_margin",                   # %
    "net_profit_margin",              # %
    "operating_margin",               # %
    "current_ratio",
    "quick_ratio",
    "debt_to_equity",
    "debt_to_assets",
    "debt_service_coverage_ratio",
    "cash_flow_coverage",             # OCF / total liabilities
    "receivables_collection_ratio",   # AR / revenue
    "overdue_invoice_ratio",          # %
    "expense_ratio",                  # (COGS+opex) / revenue
    "cash_reserve_coverage_months",
    "transaction_volatility",         # coefficient of variation
    "revenue_concentration",          # largest-month share (0-1)
    "working_capital_ratio",          # working capital / revenue
    "operating_cash_flow_margin",     # OCF / revenue
    "avg_invoice_payment_delay_days",
]

# Healthy-SME priors: a typical, financially-sound small business. Chosen so that
# "unknown" looks normal to the anomaly model, not like an outlier.
IMPUTATION_DEFAULTS: dict[str, float] = {
    "revenue_growth": 8.0,
    "gross_margin": 45.0,
    "net_profit_margin": 10.0,
    "operating_margin": 12.0,
    "current_ratio": 2.0,
    "quick_ratio": 1.3,
    "debt_to_equity": 0.8,
    "debt_to_assets": 0.4,
    "debt_service_coverage_ratio": 1.8,
    "cash_flow_coverage": 0.35,
    "receivables_collection_ratio": 0.15,
    "overdue_invoice_ratio": 5.0,
    "expense_ratio": 0.85,
    "cash_reserve_coverage_months": 4.0,
    "transaction_volatility": 0.20,
    "revenue_concentration": 0.12,
    "working_capital_ratio": 0.25,
    "operating_cash_flow_margin": 0.12,
    "avg_invoice_payment_delay_days": 30.0,
}


@dataclass
class FeatureSet:
    """Extracted features in three views (mirrors the original design)."""

    raw: dict[str, Optional[float]]          # observed value or None
    imputed: dict[str, float]                # never None (used for the vector)
    vector: list[float]                      # in FINANCIAL_FEATURE_ORDER
    imputed_features: list[str] = field(default_factory=list)

    @property
    def data_completeness(self) -> float:
        observed = len(FINANCIAL_FEATURE_ORDER) - len(self.imputed_features)
        return observed / len(FINANCIAL_FEATURE_ORDER)


def _safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    return a / b


def raw_features(profile: FinancialProfile, metrics: FinancialMetrics) -> dict[str, Optional[float]]:
    """Assemble the observed (possibly-None) feature dict from metrics + profile."""
    revenue = profile.get("revenue")
    return {
        "revenue_growth": metrics.revenue_growth,
        "gross_margin": metrics.gross_margin,
        "net_profit_margin": metrics.net_profit_margin,
        "operating_margin": metrics.operating_margin,
        "current_ratio": metrics.current_ratio,
        "quick_ratio": metrics.quick_ratio,
        "debt_to_equity": metrics.debt_to_equity,
        "debt_to_assets": metrics.debt_to_assets,
        "debt_service_coverage_ratio": metrics.debt_service_coverage_ratio,
        "cash_flow_coverage": metrics.cash_flow_coverage,
        "receivables_collection_ratio": metrics.receivables_collection_ratio,
        "overdue_invoice_ratio": metrics.overdue_invoice_ratio,
        "expense_ratio": metrics.expense_ratio,
        "cash_reserve_coverage_months": metrics.cash_reserve_coverage_months,
        "transaction_volatility": metrics.transaction_volatility,
        "revenue_concentration": metrics.revenue_concentration,
        "working_capital_ratio": _safe_div(metrics.working_capital, revenue),
        "operating_cash_flow_margin": _safe_div(metrics.operating_cash_flow, revenue),
        "avg_invoice_payment_delay_days": metrics.average_invoice_payment_delay_days,
    }


def _impute(raw: dict[str, Optional[float]]) -> FeatureSet:
    imputed: dict[str, float] = {}
    imputed_features: list[str] = []
    for name in FINANCIAL_FEATURE_ORDER:
        value = raw.get(name)
        if value is None:
            value = IMPUTATION_DEFAULTS[name]
            imputed_features.append(name)
        imputed[name] = float(value)
    vector = [imputed[name] for name in FINANCIAL_FEATURE_ORDER]
    return FeatureSet(raw=dict(raw), imputed=imputed, vector=vector, imputed_features=imputed_features)


def build_features(profile: FinancialProfile, metrics: FinancialMetrics) -> FeatureSet:
    """Build the feature set for one business from its profile + computed metrics."""
    raw = {name: raw_features(profile, metrics).get(name) for name in FINANCIAL_FEATURE_ORDER}
    return _impute(raw)


def features_from_dict(row: dict) -> FeatureSet:
    """Build a feature set from a raw feature dict (used to load training rows)."""
    raw = {name: (float(row[name]) if row.get(name) is not None else None)
           for name in FINANCIAL_FEATURE_ORDER}
    return _impute(raw)
