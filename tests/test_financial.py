"""Deterministic financial engine: metrics, normalization, validators, features."""

from __future__ import annotations

import math

from financial.feature_extractor import (
    FINANCIAL_FEATURE_ORDER,
    IMPUTATION_DEFAULTS,
    build_features,
)
from financial.metrics import (
    TOOL_REGISTRY,
    calculate_current_ratio,
    calculate_debt_to_equity,
    calculate_gross_margin,
    calculate_revenue_growth,
    calculate_transaction_volatility,
    compute_metrics,
)
from financial.normalizer import normalize
from financial.validators import validate_profile
from tests.conftest import make_extracted


# --------------------------------------------------------------------------- #
# Pure metric functions
# --------------------------------------------------------------------------- #
def test_current_ratio():
    assert calculate_current_ratio(200, 100) == 2.0


def test_current_ratio_missing_returns_none():
    assert calculate_current_ratio(None, 100) is None
    assert calculate_current_ratio(200, 0) is None  # no divide-by-zero


def test_debt_to_equity():
    assert calculate_debt_to_equity(300, 150) == 2.0


def test_gross_margin_pct():
    assert calculate_gross_margin(50, 100) == 50.0


def test_revenue_growth():
    assert calculate_revenue_growth(110, 100) == 10.0
    assert calculate_revenue_growth(75, 100) == -25.0
    assert calculate_revenue_growth(100, None) is None


def test_transaction_volatility_stable_vs_volatile():
    stable = calculate_transaction_volatility([100, 101, 99, 100, 102])
    volatile = calculate_transaction_volatility([10, 200, 5, 300, 1])
    assert stable < volatile
    assert calculate_transaction_volatility([100]) is None  # need >= 2 points


def test_tool_registry_complete():
    # Every spec-listed calculator is registered and callable.
    for name in ("calculate_current_ratio", "calculate_debt_service_coverage_ratio",
                 "calculate_overdue_invoice_ratio", "calculate_financial_health_score"):
        assert name in TOOL_REGISTRY
        assert callable(TOOL_REGISTRY[name])


# --------------------------------------------------------------------------- #
# compute_metrics + function-call trace
# --------------------------------------------------------------------------- #
def test_compute_metrics_records_calls(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    metrics, calls = compute_metrics(profile)
    assert metrics.current_ratio is not None
    assert metrics.net_profit_margin is not None
    # Each call records inputs + output + status.
    ok = [c for c in calls if c.status == "ok"]
    assert ok
    cr = next(c for c in calls if c.name == "calculate_current_ratio")
    assert cr.inputs["current_assets"] == 380_000
    assert cr.output is not None


def test_missing_data_yields_skipped_calls():
    profile = normalize(make_extracted({"revenue": 100_000})).profile
    metrics, calls = compute_metrics(profile)
    assert metrics.current_ratio is None
    skipped = [c for c in calls if c.status == "skipped_missing_data"]
    assert skipped


# --------------------------------------------------------------------------- #
# Normalizer
# --------------------------------------------------------------------------- #
def test_normalizer_sign_correction():
    result = normalize(make_extracted({"revenue": -500_000}))  # revenue can't be negative
    assert result.profile.get("revenue") == 500_000
    assert any("negative" in w for w in result.warnings)


def test_normalizer_keeps_signed_fields_negative():
    result = normalize(make_extracted({"net_profit": -50_000, "operating_cash_flow": -20_000}))
    assert result.profile.get("net_profit") == -50_000
    assert result.profile.get("operating_cash_flow") == -20_000


def test_normalizer_derives_gross_profit():
    result = normalize(make_extracted({"revenue": 100, "cost_of_goods_sold": 40}))
    assert result.profile.get("gross_profit") == 60
    assert any(d.name == "derive_gross_profit" for d in result.derivations)


def test_normalizer_missing_fields_listed():
    result = normalize(make_extracted({"revenue": 100}))
    assert result.missing_fields  # many core fields absent


# --------------------------------------------------------------------------- #
# Validators (internal consistency)
# --------------------------------------------------------------------------- #
def test_balance_sheet_balances_ok(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    result = validate_profile(profile)
    assert result.consistency_score == 1.0
    assert not result.issues


def test_balance_sheet_imbalance_flagged():
    profile = normalize(make_extracted({
        "total_assets": 1_000_000, "total_liabilities": 400_000, "equity": 100_000,  # 500k != 1M
    })).profile
    result = validate_profile(profile)
    assert any(i.check == "balance_sheet_balance" for i in result.issues)
    assert result.consistency_score < 1.0


# --------------------------------------------------------------------------- #
# Feature extractor
# --------------------------------------------------------------------------- #
def test_feature_vector_shape_and_completeness(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    metrics, _ = compute_metrics(profile)
    fs = build_features(profile, metrics)
    assert len(fs.vector) == len(FINANCIAL_FEATURE_ORDER)
    assert all(isinstance(x, float) for x in fs.vector)
    assert 0.0 <= fs.data_completeness <= 1.0


def test_missing_features_imputed_to_healthy_prior():
    profile = normalize(make_extracted({"revenue": 100_000})).profile
    metrics, _ = compute_metrics(profile)
    fs = build_features(profile, metrics)
    # current_ratio unavailable -> imputed to the healthy default, and marked imputed.
    assert "current_ratio" in fs.imputed_features
    idx = FINANCIAL_FEATURE_ORDER.index("current_ratio")
    assert math.isclose(fs.vector[idx], IMPUTATION_DEFAULTS["current_ratio"])
    assert fs.data_completeness < 0.5
