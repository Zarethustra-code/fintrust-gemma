"""Internal consistency validation (accounting identities within one profile).

Distinct from the *cross-document* findings (which compare figures between
uploaded files): these checks test whether a single normalized profile is
internally coherent — the balance sheet balances, subtotals add up, current
figures don't exceed totals. Violations reduce a ``consistency_score`` (0-1) and
surface as warnings. Tolerances are relative, so tiny rounding differences don't
trip a flag.

The consistency score is informational (data quality); it does not itself move the
credit-risk score, but a severe inconsistency is picked up by the rule engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from models.financial import FinancialProfile

_TOLERANCE = 0.05  # 5% relative tolerance on identities

_SEVERITY_PENALTY = {"LOW": 0.1, "MEDIUM": 0.2, "HIGH": 0.35}


@dataclass
class ConsistencyIssue:
    check: str
    message: str
    severity: str
    observed: Optional[float] = None
    expected: Optional[float] = None


@dataclass
class ValidationResult:
    issues: list[ConsistencyIssue] = field(default_factory=list)
    consistency_score: float = 1.0

    @property
    def warnings(self) -> list[str]:
        return [i.message for i in self.issues]


def _rel_off(observed: float, expected: float) -> float:
    base = max(abs(observed), abs(expected), 1.0)
    return abs(observed - expected) / base


def validate_profile(profile: FinancialProfile) -> ValidationResult:
    """Return internal-consistency issues + a 0-1 consistency score."""
    g = profile.get
    issues: list[ConsistencyIssue] = []

    def check_identity(check: str, observed_key: str, expected: float, label: str, severity: str):
        observed = g(observed_key)
        if observed is None:
            return
        if _rel_off(observed, expected) > _TOLERANCE:
            issues.append(ConsistencyIssue(
                check=check,
                message=f"{label}: reported {observed:,.0f} vs expected {expected:,.0f}.",
                severity=severity,
                observed=observed,
                expected=expected,
            ))

    # Balance sheet: total_assets == total_liabilities + equity.
    if g("total_liabilities") is not None and g("equity") is not None:
        check_identity(
            "balance_sheet_balance", "total_assets",
            g("total_liabilities") + g("equity"),
            "Balance sheet does not balance (assets vs liabilities + equity)", "HIGH",
        )

    # Gross profit == revenue - COGS.
    if g("revenue") is not None and g("cost_of_goods_sold") is not None:
        check_identity(
            "gross_profit_identity", "gross_profit",
            g("revenue") - g("cost_of_goods_sold"),
            "Gross profit inconsistent with revenue minus COGS", "MEDIUM",
        )

    # Operating profit == gross profit - operating expenses.
    if g("gross_profit") is not None and g("operating_expenses") is not None:
        check_identity(
            "operating_profit_identity", "operating_profit",
            g("gross_profit") - g("operating_expenses"),
            "Operating profit inconsistent with gross profit minus operating expenses", "LOW",
        )

    # Current figures cannot exceed their totals.
    if g("current_assets") is not None and g("total_assets") is not None and g("current_assets") > g("total_assets") * (1 + _TOLERANCE):
        issues.append(ConsistencyIssue(
            "current_exceeds_total_assets",
            "Current assets exceed total assets.",
            "MEDIUM", g("current_assets"), g("total_assets"),
        ))
    if g("current_liabilities") is not None and g("total_liabilities") is not None and g("current_liabilities") > g("total_liabilities") * (1 + _TOLERANCE):
        issues.append(ConsistencyIssue(
            "current_exceeds_total_liabilities",
            "Current liabilities exceed total liabilities.",
            "MEDIUM", g("current_liabilities"), g("total_liabilities"),
        ))

    score = 1.0
    for issue in issues:
        score -= _SEVERITY_PENALTY.get(issue.severity, 0.15)
    score = max(0.0, min(1.0, score))
    return ValidationResult(issues=issues, consistency_score=score)
