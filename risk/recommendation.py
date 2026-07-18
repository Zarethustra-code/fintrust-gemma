"""Conservative recommendation + deterministic *indicative financing capacity*.

The decision is a cautious mapping of the risk verdict and data quality onto one of
five outcomes; it is never a guarantee of approval. Instead of a "suggested loan
amount", the system reports an **indicative financing capacity** — a transparent,
deterministic figure computed from validated cash flow — with the formula stated.
A confirmed currency/period conflict (from cross-document validation) forces
*Manual review required*.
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


def _decide(scoring: ScoringResult, force_manual_review: bool) -> str:
    if scoring.risk_level == RiskLevel.INCONCLUSIVE or (
        scoring.confidence == Confidence.LOW and scoring.data_completeness < 0.45
    ):
        return INSUFFICIENT_DATA
    if scoring.risk_level == RiskLevel.HIGH:
        return NOT_RECOMMENDED
    base = ELEVATED_RISK if (scoring.risk_level == RiskLevel.MEDIUM and scoring.credit_risk_score >= 45) else (
        MANUAL_REVIEW if scoring.risk_level == RiskLevel.MEDIUM else POTENTIALLY_ELIGIBLE
    )
    # A validated currency/period conflict overrides an otherwise-eligible verdict.
    if force_manual_review and base in (POTENTIALLY_ELIGIBLE, ELEVATED_RISK):
        return MANUAL_REVIEW
    return base


def _size_capacity(
    metrics: FinancialMetrics, profile: FinancialProfile
) -> tuple[Optional[float], Optional[str], list[str]]:
    """Deterministic indicative financing capacity + basis + attached conditions."""
    conditions: list[str] = []
    revenue = metrics.revenue
    ocf = metrics.operating_cash_flow
    dscr = metrics.debt_service_coverage_ratio

    if revenue is None or ocf is None:
        conditions.append("Provide income statement and cash-flow statement to size a capacity.")
        return None, None, conditions
    if ocf <= 0:
        conditions.append("Operating cash flow must be positive before a capacity can be offered.")
        return None, None, conditions
    if dscr is not None and dscr < LOAN_MIN_DSCR:
        conditions.append(
            f"Debt-service coverage ({dscr:.2f}) is below the required {LOAN_MIN_DSCR:.2f}; "
            "reduce existing obligations or improve cash flow first."
        )
        return None, None, conditions

    monthly_fcf = ocf / 12.0
    stability = 1.0
    if metrics.transaction_volatility is not None:
        stability = max(LOAN_STABILITY_FLOOR, 1.0 - metrics.transaction_volatility)
    amount = LOAN_MONTHS_OF_FCF * monthly_fcf * stability

    existing_debt = profile.get("existing_debt")
    if existing_debt is not None and existing_debt > 0:
        conditions.append(f"Existing debt of {existing_debt:,.0f} was considered in sizing.")

    amount = max(0.0, round(amount / 1000.0) * 1000.0)  # round to nearest 1,000
    if amount <= 0:
        return None, None, conditions

    basis = (
        f"Indicative capacity = {LOAN_MONTHS_OF_FCF:.0f} months of free cash flow "
        f"(operating cash flow {ocf:,.0f} / 12 = {monthly_fcf:,.0f} per month) "
        f"× cash-flow-stability factor {stability:.2f}"
        + (f", with debt-service coverage {dscr:.2f} ≥ {LOAN_MIN_DSCR:.2f}." if dscr is not None else ".")
        + " This is an indicative capacity from validated cash flow — NOT a loan approval."
    )
    conditions.append("Indicative only — subject to verification of source documents and human underwriting.")
    if metrics.transaction_volatility is not None and metrics.transaction_volatility > 0.3:
        conditions.append("Cash flow is volatile; a smaller facility or shorter term is advised.")
    return amount, basis, conditions


def build_recommendation(
    scoring: ScoringResult,
    metrics: FinancialMetrics,
    profile: FinancialProfile,
    *,
    force_manual_review: bool = False,
    review_reasons: Optional[list[str]] = None,
) -> Recommendation:
    decision = _decide(scoring, force_manual_review)
    currency = profile.currency

    amount: Optional[float] = None
    basis: Optional[str] = None
    conditions: list[str] = list(review_reasons or [])

    if decision in (POTENTIALLY_ELIGIBLE, MANUAL_REVIEW):
        amount, basis, sizing_conditions = _size_capacity(metrics, profile)
        conditions.extend(sizing_conditions)
    elif decision == ELEVATED_RISK:
        conditions.append("Elevated risk: any facility should be small, secured, and closely monitored.")
    elif decision == NOT_RECOMMENDED:
        conditions.append("Confirmed risk indicators outweigh available strengths on the current evidence.")
    elif decision == INSUFFICIENT_DATA:
        conditions.append("Upload complete, recent financial statements to enable an assessment.")

    health_txt = scoring.business_health_score if scoring.business_health_score is not None else "n/a"
    rationale = (
        f"Decision derived from a {scoring.risk_level.value} risk verdict "
        f"(risk {scoring.credit_risk_score}/100, health {health_txt}/100, "
        f"{scoring.confidence.value.lower()} confidence)."
    )

    return Recommendation(
        decision=decision,
        indicative_financing_capacity=amount,
        capacity_basis=basis,
        suggested_loan_amount=amount,  # deprecated mirror (backward compatibility)
        currency=currency if amount is not None else None,
        conditions=conditions,
        rationale=rationale,
    )
