"""SME rule engine: thresholds fire on confirmed conditions, skip on missing data."""

from __future__ import annotations

from config import RULE_THRESHOLDS
from financial.metrics import compute_metrics
from financial.normalizer import normalize
from risk.rules import evaluate_rules, total_penalty
from tests.conftest import make_extracted


def _flags(values):
    profile = normalize(make_extracted(values)).profile
    metrics, _ = compute_metrics(profile)
    return {f.rule: f for f in evaluate_rules(metrics, profile)}, metrics, profile


def test_no_rules_fire_on_healthy(healthy_values):
    flags, _, _ = _flags(healthy_values)
    assert flags == {}


def test_negative_operating_cash_flow_fires():
    flags, _, _ = _flags({"revenue": 100_000, "operating_cash_flow": -5_000})
    assert "negative_operating_cash_flow" in flags


def test_current_ratio_below_1_fires():
    flags, _, _ = _flags({"current_assets": 50, "current_liabilities": 100})
    f = flags["current_ratio_below_1"]
    assert f.threshold == RULE_THRESHOLDS["current_ratio_below_1"]["threshold"]
    assert f.observed_value < 1.0
    assert f.points > 0


def test_debt_to_equity_above_2_fires():
    flags, _, _ = _flags({"total_liabilities": 300, "equity": 100})
    assert "debt_to_equity_above_2" in flags


def test_net_loss_fires():
    flags, _, _ = _flags({"revenue": 100, "net_profit": -20})
    assert "net_loss" in flags


def test_revenue_decline_fires():
    flags, _, _ = _flags({"revenue": 70, "previous_revenue": 100})  # -30%
    assert "revenue_decline_gt_25pct" in flags


def test_expenses_exceed_revenue_fires_exclusively():
    flags, _, _ = _flags({"revenue": 100, "cost_of_goods_sold": 80, "operating_expenses": 40})  # 120%
    assert "expenses_exceed_revenue" in flags
    assert "high_expense_ratio" not in flags  # mutually exclusive band


def test_missing_data_never_penalized():
    # Only revenue known: nothing about liquidity/leverage/cash flow -> no rules fire.
    flags, _, _ = _flags({"revenue": 100_000})
    assert flags == {}


def test_total_penalty_sums_points():
    flags, _, _ = _flags({"current_assets": 50, "current_liabilities": 100, "net_profit": -10, "revenue": 100})
    assert total_penalty(list(flags.values())) == sum(f.points for f in flags.values())
