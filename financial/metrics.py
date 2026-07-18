"""Deterministic financial metric functions — the tool registry.

Every financial ratio is computed here, in plain Python, from validated inputs.
Gemma never computes these itself: when a figure is needed, the orchestration
layer calls one of these functions and records the call (inputs + output) in the
report's ``function_calls`` for full traceability. This is the "native tool /
function-calling" layer — the model reasons and extracts; deterministic code does
the arithmetic.

Each ``calculate_*`` function is pure and returns ``None`` when a required input is
missing or a denominator is zero — missing data never silently becomes ``0``.
"""

from __future__ import annotations

from typing import Callable, Optional

from models.financial import FinancialProfile
from models.response import FinancialMetrics, FunctionCall


def _safe_div(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


# --------------------------------------------------------------------------- #
# Pure metric functions (the callable "tools").
# --------------------------------------------------------------------------- #
def calculate_current_ratio(current_assets, current_liabilities) -> Optional[float]:
    return _safe_div(current_assets, current_liabilities)


def calculate_quick_ratio(current_assets, inventory, current_liabilities) -> Optional[float]:
    if current_assets is None or current_liabilities is None:
        return None
    quick_assets = current_assets - (inventory or 0.0)
    return _safe_div(quick_assets, current_liabilities)


def calculate_debt_to_equity(total_liabilities, equity) -> Optional[float]:
    return _safe_div(total_liabilities, equity)


def calculate_debt_to_assets(total_liabilities, total_assets) -> Optional[float]:
    return _safe_div(total_liabilities, total_assets)


def calculate_gross_margin(gross_profit, revenue) -> Optional[float]:
    ratio = _safe_div(gross_profit, revenue)
    return None if ratio is None else ratio * 100.0


def calculate_net_profit_margin(net_profit, revenue) -> Optional[float]:
    ratio = _safe_div(net_profit, revenue)
    return None if ratio is None else ratio * 100.0


def calculate_operating_margin(operating_profit, revenue) -> Optional[float]:
    ratio = _safe_div(operating_profit, revenue)
    return None if ratio is None else ratio * 100.0


def calculate_working_capital(current_assets, current_liabilities) -> Optional[float]:
    if current_assets is None or current_liabilities is None:
        return None
    return current_assets - current_liabilities


def calculate_cash_flow_coverage(operating_cash_flow, total_liabilities) -> Optional[float]:
    return _safe_div(operating_cash_flow, total_liabilities)


def calculate_debt_service_coverage_ratio(operating_cash_flow, monthly_debt_payments) -> Optional[float]:
    """DSCR = annual operating cash flow / annual debt service."""
    if monthly_debt_payments is None:
        return None
    annual_service = monthly_debt_payments * 12.0
    return _safe_div(operating_cash_flow, annual_service)


def calculate_receivables_collection_ratio(accounts_receivable, revenue) -> Optional[float]:
    return _safe_div(accounts_receivable, revenue)


def calculate_overdue_invoice_ratio(overdue_invoices, invoice_total) -> Optional[float]:
    ratio = _safe_div(overdue_invoices, invoice_total)
    return None if ratio is None else ratio * 100.0


def calculate_revenue_growth(revenue, previous_revenue) -> Optional[float]:
    if revenue is None or previous_revenue is None or previous_revenue == 0:
        return None
    return (revenue - previous_revenue) / abs(previous_revenue) * 100.0


def calculate_expense_ratio(cost_of_goods_sold, operating_expenses, revenue) -> Optional[float]:
    if revenue is None or revenue == 0:
        return None
    total_expenses = (cost_of_goods_sold or 0.0) + (operating_expenses or 0.0)
    if cost_of_goods_sold is None and operating_expenses is None:
        return None
    return total_expenses / revenue


def calculate_cash_reserve_coverage(cash_balance, monthly_outflow) -> Optional[float]:
    """Months of runway = cash balance / average monthly cash outflow."""
    return _safe_div(cash_balance, monthly_outflow)


def calculate_transaction_volatility(series: Optional[list[float]]) -> Optional[float]:
    """Coefficient of variation of a monthly series (std / |mean|). 0 = stable."""
    if not series or len(series) < 2:
        return None
    n = len(series)
    mean = sum(series) / n
    if mean == 0:
        return None
    variance = sum((x - mean) ** 2 for x in series) / n
    std = variance ** 0.5
    return std / abs(mean)


def calculate_revenue_concentration(series: Optional[list[float]]) -> Optional[float]:
    """Share of total in the single largest month (0-1). Higher = more concentrated."""
    if not series:
        return None
    total = sum(series)
    if total <= 0:
        return None
    return max(series) / total


def calculate_financial_health_score(components: dict[str, float]) -> float:
    """Blend named 0-100 health components (already computed) into one 0-100 score."""
    if not components:
        return 0.0
    score = sum(components.values())
    return float(max(0.0, min(100.0, score)))


# Registry of the callable tools (names match the spec). Used for the function-call
# trace and to let an orchestration/agent layer invoke deterministic math by name.
TOOL_REGISTRY: dict[str, Callable] = {
    "calculate_current_ratio": calculate_current_ratio,
    "calculate_quick_ratio": calculate_quick_ratio,
    "calculate_debt_to_equity": calculate_debt_to_equity,
    "calculate_debt_to_assets": calculate_debt_to_assets,
    "calculate_gross_margin": calculate_gross_margin,
    "calculate_net_profit_margin": calculate_net_profit_margin,
    "calculate_operating_margin": calculate_operating_margin,
    "calculate_working_capital": calculate_working_capital,
    "calculate_cash_flow_coverage": calculate_cash_flow_coverage,
    "calculate_debt_service_coverage_ratio": calculate_debt_service_coverage_ratio,
    "calculate_receivables_collection_ratio": calculate_receivables_collection_ratio,
    "calculate_overdue_invoice_ratio": calculate_overdue_invoice_ratio,
    "calculate_revenue_growth": calculate_revenue_growth,
    "calculate_expense_ratio": calculate_expense_ratio,
    "calculate_cash_reserve_coverage": calculate_cash_reserve_coverage,
    "calculate_transaction_volatility": calculate_transaction_volatility,
    "calculate_revenue_concentration": calculate_revenue_concentration,
    "calculate_financial_health_score": calculate_financial_health_score,
}


def _record(
    calls: list[FunctionCall], name: str, inputs: dict[str, Optional[float]], output: Optional[float]
) -> Optional[float]:
    calls.append(
        FunctionCall(
            name=name,
            inputs=inputs,
            output=None if output is None else round(output, 4),
            status="ok" if output is not None else "skipped_missing_data",
            note=None if output is not None else "Required inputs unavailable.",
        )
    )
    return output


def compute_metrics(profile: FinancialProfile) -> tuple[FinancialMetrics, list[FunctionCall]]:
    """Compute every metric from the profile and record each function call."""
    g = profile.get
    calls: list[FunctionCall] = []

    current_ratio = _record(calls, "calculate_current_ratio",
                            {"current_assets": g("current_assets"), "current_liabilities": g("current_liabilities")},
                            calculate_current_ratio(g("current_assets"), g("current_liabilities")))
    quick_ratio = _record(calls, "calculate_quick_ratio",
                        {"current_assets": g("current_assets"), "inventory": g("inventory"), "current_liabilities": g("current_liabilities")},
                        calculate_quick_ratio(g("current_assets"), g("inventory"), g("current_liabilities")))
    debt_to_equity = _record(calls, "calculate_debt_to_equity",
                            {"total_liabilities": g("total_liabilities"), "equity": g("equity")},
                            calculate_debt_to_equity(g("total_liabilities"), g("equity")))
    debt_to_assets = _record(calls, "calculate_debt_to_assets",
                            {"total_liabilities": g("total_liabilities"), "total_assets": g("total_assets")},
                            calculate_debt_to_assets(g("total_liabilities"), g("total_assets")))
    gross_margin = _record(calls, "calculate_gross_margin",
                        {"gross_profit": g("gross_profit"), "revenue": g("revenue")},
                        calculate_gross_margin(g("gross_profit"), g("revenue")))
    net_margin = _record(calls, "calculate_net_profit_margin",
                        {"net_profit": g("net_profit"), "revenue": g("revenue")},
                        calculate_net_profit_margin(g("net_profit"), g("revenue")))
    operating_margin = _record(calls, "calculate_operating_margin",
                            {"operating_profit": g("operating_profit"), "revenue": g("revenue")},
                            calculate_operating_margin(g("operating_profit"), g("revenue")))
    working_capital = _record(calls, "calculate_working_capital",
                            {"current_assets": g("current_assets"), "current_liabilities": g("current_liabilities")},
                            calculate_working_capital(g("current_assets"), g("current_liabilities")))
    cash_flow_coverage = _record(calls, "calculate_cash_flow_coverage",
                                {"operating_cash_flow": g("operating_cash_flow"), "total_liabilities": g("total_liabilities")},
                                calculate_cash_flow_coverage(g("operating_cash_flow"), g("total_liabilities")))
    dscr = _record(calls, "calculate_debt_service_coverage_ratio",
                {"operating_cash_flow": g("operating_cash_flow"), "monthly_debt_payments": g("monthly_debt_payments")},
                calculate_debt_service_coverage_ratio(g("operating_cash_flow"), g("monthly_debt_payments")))
    receivables_ratio = _record(calls, "calculate_receivables_collection_ratio",
                                {"accounts_receivable": g("accounts_receivable"), "revenue": g("revenue")},
                                calculate_receivables_collection_ratio(g("accounts_receivable"), g("revenue")))
    overdue_ratio = _record(calls, "calculate_overdue_invoice_ratio",
                            {"overdue_invoices": g("overdue_invoices"), "invoice_total": g("invoice_total")},
                            calculate_overdue_invoice_ratio(g("overdue_invoices"), g("invoice_total")))
    revenue_growth = _record(calls, "calculate_revenue_growth",
                            {"revenue": g("revenue"), "previous_revenue": g("previous_revenue")},
                            calculate_revenue_growth(g("revenue"), g("previous_revenue")))
    expense_ratio = _record(calls, "calculate_expense_ratio",
                            {"cost_of_goods_sold": g("cost_of_goods_sold"), "operating_expenses": g("operating_expenses"), "revenue": g("revenue")},
                            calculate_expense_ratio(g("cost_of_goods_sold"), g("operating_expenses"), g("revenue")))

    # Monthly outflow for runway: prefer cash_outflows, else (COGS+opex) as annual proxy.
    monthly_outflow = None
    if g("cash_outflows") is not None:
        monthly_outflow = g("cash_outflows") / 12.0
    elif g("cost_of_goods_sold") is not None or g("operating_expenses") is not None:
        monthly_outflow = ((g("cost_of_goods_sold") or 0.0) + (g("operating_expenses") or 0.0)) / 12.0
        if monthly_outflow == 0:
            monthly_outflow = None
    cash_reserve = _record(calls, "calculate_cash_reserve_coverage",
                        {"cash_balance": g("cash_balance"), "monthly_outflow": monthly_outflow},
                        calculate_cash_reserve_coverage(g("cash_balance"), monthly_outflow))

    volatility_series = profile.monthly_net_cash_flow or profile.monthly_revenue
    volatility = _record(calls, "calculate_transaction_volatility",
                        {"series_points": float(len(volatility_series)) if volatility_series else None},
                        calculate_transaction_volatility(volatility_series))
    concentration = _record(calls, "calculate_revenue_concentration",
                            {"series_points": float(len(profile.monthly_revenue)) if profile.monthly_revenue else None},
                            calculate_revenue_concentration(profile.monthly_revenue))

    metrics = FinancialMetrics(
        revenue=g("revenue"),
        revenue_growth=revenue_growth,
        gross_margin=gross_margin,
        net_profit_margin=net_margin,
        operating_margin=operating_margin,
        current_ratio=current_ratio,
        quick_ratio=quick_ratio,
        working_capital=working_capital,
        debt_to_equity=debt_to_equity,
        debt_to_assets=debt_to_assets,
        debt_service_coverage_ratio=dscr,
        operating_cash_flow=g("operating_cash_flow"),
        cash_flow_coverage=cash_flow_coverage,
        receivables_collection_ratio=receivables_ratio,
        overdue_invoice_ratio=overdue_ratio,
        average_invoice_payment_delay_days=g("average_invoice_payment_delay_days"),
        expense_ratio=expense_ratio,
        cash_reserve_coverage_months=cash_reserve,
        transaction_volatility=volatility,
        revenue_concentration=concentration,
    )
    return metrics, calls
