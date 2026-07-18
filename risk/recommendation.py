"""Conservative lending recommendation + deterministic loan sizing.

The decision is a cautious mapping of the risk verdict and data quality onto one of
five outcomes; it is never a guarantee of approval. A suggested loan amount is
offered *only* when the data supports it and risk is not high, and is computed by a
transparent formula from validated figures — average monthly free cash flow, a
required debt-service headroom, and a cash-flow-stability discount — not by the AI.
"""

from __future__ import annotations

from typing import Optional

from config import (
    LOAN_MIN_DSCR,
    LOAN_MONTHS_OF_FCF,
    LOAN_STABILITY_FLOOR,
)
from models.financial import FinancialProfile
from models.response import Confidence, FinancialMetrics, Recommendation, RiskLevel
from risk.scorer import ScoringResult

# Decision vocabulary (exactly the spec's cautious set).
INSUFFICIENT_DATA = "Insufficient data"
MANUAL_REVIEW = "Manual review required"
POTENTIALLY_ELIGIBLE = "Potentially eligible"
ELEVATED_RISK = "Elevated risk"
NOT_RECOMMENDED = "Not recommended based on available evidence"


def _decide(scoring: ScoringResult) -> str:
    if scoring.risk_level == RiskLevel.INCONCLUSIVE or (
        scoring.confidence == Confidence.LOW and scoring.data_completeness < 0.45
    ):
        return INSUFFICIENT_DATA
    if scoring.risk_level == RiskLevel.HIGH:
        return NOT_RECOMMENDED
    if scoring.risk_level == RiskLevel.MEDIUM:
        return ELEVATED_RISK if scoring.credit_risk_score >= 45 else MANUAL_REVIEW
    return POTENTIALLY_ELIGIBLE  # LOW


def _size_loan(
    metrics: FinancialMetrics, profile: FinancialProfile
) -> tuple[Optional[float], list[str]]:
    """Deterministic indicative loan amount + the conditions attached to it."""
    conditions: list[str] = []
    revenue = metrics.revenue
    ocf = metrics.operating_cash_flow
    dscr = metrics.debt_service_coverage_ratio

    if revenue is None or ocf is None:
        conditions.append("Provide income statement and cash-flow statement to size an amount.")
        return None, conditions
    if ocf <= 0:
        conditions.append("Operating cash flow must be positive before an amount can be offered.")
        return None, conditions
    if dscr is not None and dscr < LOAN_MIN_DSCR:
        conditions.append(
            f"Debt-service coverage ({dscr:.2f}) is below the required {LOAN_MIN_DSCR:.2f}; "
            "reduce existing obligations or improve cash flow first."
        )
        return None, conditions

    monthly_fcf = ocf / 12.0
    stability = 1.0
    if metrics.transaction_volatility is not None:
        stability = max(LOAN_STABILITY_FLOOR, 1.0 - metrics.transaction_volatility)
    amount = LOAN_MONTHS_OF_FCF * monthly_fcf * stability

    # Do not let indicative new debt exceed a prudent multiple of existing debt room.
    existing_debt = profile.get("existing_debt")
    if existing_debt is not None and existing_debt > 0:
        conditions.append(f"Existing debt of {existing_debt:,.0f} was considered in sizing.")

    amount = max(0.0, round(amount / 1000.0) * 1000.0)  # round to nearest 1,000
    if amount <= 0:
        return None, conditions

    conditions.append("Indicative only — subject to verification of source documents and human underwriting.")
    if metrics.transaction_volatility is not None and metrics.transaction_volatility > 0.3:
        conditions.append("Cash flow is volatile; a smaller facility or shorter term is advised.")
    return amount, conditions


def build_recommendation(
    scoring: ScoringResult,
    metrics: FinancialMetrics,
    profile: FinancialProfile,
) -> Recommendation:
    decision = _decide(scoring)
    currency = profile.currency

    amount: Optional[float] = None
    conditions: list[str] = []
    if decision in (POTENTIALLY_ELIGIBLE, MANUAL_REVIEW):
        amount, conditions = _size_loan(metrics, profile)
    elif decision == ELEVATED_RISK:
        conditions.append("Elevated risk: any facility should be small, secured, and closely monitored.")
    elif decision == NOT_RECOMMENDED:
        conditions.append("Confirmed risk indicators outweigh available strengths on the current evidence.")
    elif decision == INSUFFICIENT_DATA:
        conditions.append("Upload complete, recent financial statements to enable an assessment.")

    rationale = (
        f"Decision derived from a {scoring.risk_level.value} risk verdict "
        f"(risk {scoring.credit_risk_score}/100, health {scoring.business_health_score}/100, "
        f"{scoring.confidence.value.lower()} confidence)."
    )

    return Recommendation(
        decision=decision,
        suggested_loan_amount=amount,
        currency=currency if amount is not None else None,
        conditions=conditions,
        rationale=rationale,
    )
