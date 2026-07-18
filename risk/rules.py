"""Explainable SME financial rule engine.

The interpretable half of the hybrid scorer. Each rule inspects one metric and, if
a *confirmed* adverse condition holds, contributes risk points and a traceable
:class:`Flag`. Rules are deliberately conservative: if the inspected value is
``None`` (unknown), the rule is **skipped** — missing data is never penalized as
risk (that neutrality is handled by imputation on the ML side). Every threshold
comes from ``config.RULE_THRESHOLDS`` — the single place to calibrate policy.

These are PROTOTYPE risk indicators for decision support, not regulatory lending
criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from config import RULE_THRESHOLDS
from models.financial import FinancialProfile
from models.response import FinancialMetrics, Flag


@dataclass(frozen=True)
class _RuleDef:
    name: str
    feature: str
    getter: Callable[[FinancialMetrics, FinancialProfile], Optional[float]]
    predicate: Callable[[float, float], bool]
    message: Callable[[float, float], str]


def _g(attr: str) -> Callable[[FinancialMetrics, FinancialProfile], Optional[float]]:
    return lambda m, p: getattr(m, attr)


def _pf(field: str) -> Callable[[FinancialMetrics, FinancialProfile], Optional[float]]:
    return lambda m, p: p.get(field)


_RULES: list[_RuleDef] = [
    _RuleDef(
        "negative_operating_cash_flow", "operating_cash_flow", _g("operating_cash_flow"),
        lambda v, t: v < t,
        lambda v, t: f"Operating cash flow is negative ({v:,.0f}); the business is burning cash from operations.",
    ),
    _RuleDef(
        "current_ratio_below_1", "current_ratio", _g("current_ratio"),
        lambda v, t: v < t,
        lambda v, t: f"Current ratio {v:.2f} is below {t:.1f}: short-term liabilities exceed current assets.",
    ),
    _RuleDef(
        "quick_ratio_below_0_8", "quick_ratio", _g("quick_ratio"),
        lambda v, t: v < t,
        lambda v, t: f"Quick ratio {v:.2f} is below {t:.1f}: limited liquidity excluding inventory.",
    ),
    _RuleDef(
        "debt_to_equity_above_2", "debt_to_equity", _g("debt_to_equity"),
        lambda v, t: v > t,
        lambda v, t: f"Debt-to-equity {v:.2f} exceeds {t:.1f}: the business is highly leveraged.",
    ),
    _RuleDef(
        "dscr_below_1", "debt_service_coverage_ratio", _g("debt_service_coverage_ratio"),
        lambda v, t: v < t,
        lambda v, t: f"Debt-service coverage ratio {v:.2f} is below {t:.1f}: cash flow may not cover debt payments.",
    ),
    _RuleDef(
        "net_loss", "net_profit", _pf("net_profit"),
        lambda v, t: v < t,
        lambda v, t: f"The business is reporting a net loss ({v:,.0f}).",
    ),
    _RuleDef(
        "revenue_decline_gt_25pct", "revenue_growth", _g("revenue_growth"),
        lambda v, t: v < t,
        lambda v, t: f"Revenue declined {abs(v):.0f}% period-over-period (more than {abs(t):.0f}%).",
    ),
    _RuleDef(
        "overdue_invoice_ratio_gt_30pct", "overdue_invoice_ratio", _g("overdue_invoice_ratio"),
        lambda v, t: v > t,
        lambda v, t: f"{v:.0f}% of invoiced value is overdue (above {t:.0f}%): collection risk.",
    ),
    _RuleDef(
        "low_cash_reserves", "cash_reserve_coverage_months", _g("cash_reserve_coverage_months"),
        lambda v, t: v < t,
        lambda v, t: f"Cash reserves cover only {v:.1f} month(s) of outflows (below {t:.0f}).",
    ),
    _RuleDef(
        "high_transaction_volatility", "transaction_volatility", _g("transaction_volatility"),
        lambda v, t: v > t,
        lambda v, t: f"Monthly cash-flow volatility is high (coefficient of variation {v:.2f} > {t:.2f}).",
    ),
    _RuleDef(
        "high_debt_to_assets", "debt_to_assets", _g("debt_to_assets"),
        lambda v, t: v > t,
        lambda v, t: f"Debt-to-assets {v:.2f} exceeds {t:.1f}: most assets are financed by debt.",
    ),
    _RuleDef(
        "negative_working_capital", "working_capital", _g("working_capital"),
        lambda v, t: v < t,
        lambda v, t: f"Working capital is negative ({v:,.0f}): current liabilities exceed current assets.",
    ),
]


def _make_flag(rule: _RuleDef, value: float, threshold: float, cfg: dict) -> Flag:
    return Flag(
        rule=rule.name,
        message=rule.message(value, threshold),
        feature=rule.feature,
        observed_value=round(value, 4),
        threshold=threshold,
        points=float(cfg["points"]),
        severity=cfg["severity"],
    )


def evaluate_rules(metrics: FinancialMetrics, profile: FinancialProfile) -> list[Flag]:
    """Return every fired rule as a Flag (conservative: skip None values)."""
    flags: list[Flag] = []
    for rule in _RULES:
        cfg = RULE_THRESHOLDS[rule.name]
        threshold = float(cfg["threshold"])
        value = rule.getter(metrics, profile)
        if value is None:
            continue
        try:
            if rule.predicate(float(value), threshold):
                flags.append(_make_flag(rule, float(value), threshold, cfg))
        except (TypeError, ValueError):
            continue

    # Expense-ratio rules: mutually exclusive bands so risk isn't double-counted.
    # expense_ratio is a fraction (e.g. 1.05 == expenses are 105% of revenue).
    expense_ratio = metrics.expense_ratio
    if expense_ratio is not None:
        over_cfg = RULE_THRESHOLDS["expenses_exceed_revenue"]
        high_cfg = RULE_THRESHOLDS["high_expense_ratio"]
        if expense_ratio > (over_cfg["threshold"] / 100.0):  # > 1.0
            flags.append(Flag(
                rule="expenses_exceed_revenue", feature="expense_ratio",
                message=f"Total expenses are {expense_ratio * 100:.0f}% of revenue — expenses exceed revenue.",
                observed_value=round(expense_ratio, 4), threshold=over_cfg["threshold"] / 100.0,
                points=float(over_cfg["points"]), severity=over_cfg["severity"],
            ))
        elif expense_ratio > high_cfg["threshold"]:  # 0.95 < ratio <= 1.0
            flags.append(Flag(
                rule="high_expense_ratio", feature="expense_ratio",
                message=f"Total expenses are {expense_ratio * 100:.0f}% of revenue — very thin operating margin.",
                observed_value=round(expense_ratio, 4), threshold=float(high_cfg["threshold"]),
                points=float(high_cfg["points"]), severity=high_cfg["severity"],
            ))

    return flags


def total_penalty(flags: list[Flag]) -> float:
    return float(sum(f.points for f in flags))
