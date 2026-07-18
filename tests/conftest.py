"""Shared fixtures for the FinTrust Gemma test suite.

Everything here is OFFLINE and deterministic — no test needs a real Gemma model or
a paid API. The default Gemma backend is the deterministic ``mock``. The FastAPI
TestClient's lifespan trains/loads the Isolation Forest on the committed synthetic
training set.
"""

from __future__ import annotations

import copy
import os

import pytest

# Force the offline, deterministic backend for the whole suite.
os.environ.setdefault("GEMMA_BACKEND", "mock")
os.environ.setdefault("RISK_NARRATIVE", "on")

from document_processing.file_validator import UploadedFile  # noqa: E402
from models.financial import ExtractedFinancials, ExtractedValue  # noqa: E402

# --------------------------------------------------------------------------- #
# Canonical normalized profiles (caller-supplied /score shape: field -> value)
# --------------------------------------------------------------------------- #
HEALTHY_VALUES = {
    "revenue": 1_200_000, "previous_revenue": 1_050_000, "cost_of_goods_sold": 540_000,
    "gross_profit": 660_000, "operating_expenses": 420_000, "operating_profit": 240_000,
    "net_profit": 180_000, "current_assets": 380_000, "current_liabilities": 150_000,
    "inventory": 60_000, "total_assets": 720_000, "total_liabilities": 250_000,
    "equity": 470_000, "cash_balance": 210_000, "accounts_receivable": 95_000,
    "existing_debt": 180_000, "monthly_debt_payments": 6_000, "operating_cash_flow": 150_000,
    "cash_outflows": 1_090_000,
}

HIGH_RISK_VALUES = {
    "revenue": 640_000, "previous_revenue": 900_000, "cost_of_goods_sold": 520_000,
    "gross_profit": 120_000, "operating_expenses": 240_000, "operating_profit": -120_000,
    "net_profit": -180_000, "current_assets": 90_000, "current_liabilities": 260_000,
    "inventory": 55_000, "total_assets": 300_000, "total_liabilities": 340_000,
    "equity": -40_000, "cash_balance": 12_000, "accounts_receivable": 40_000,
    "existing_debt": 300_000, "monthly_debt_payments": 9_000, "operating_cash_flow": -95_000,
    "invoice_total": 640_000, "overdue_invoices": 250_000,
}


@pytest.fixture
def healthy_values() -> dict:
    return copy.deepcopy(HEALTHY_VALUES)


@pytest.fixture
def high_risk_values() -> dict:
    return copy.deepcopy(HIGH_RISK_VALUES)


def make_extracted(values: dict, **identity) -> ExtractedFinancials:
    """Build ExtractedFinancials from a plain field->value dict (for unit tests)."""
    return ExtractedFinancials(
        business_name=identity.get("business_name", "Test SME"),
        reporting_period=identity.get("reporting_period", "FY2025"),
        currency=identity.get("currency", "USD"),
        line_items={
            k: ExtractedValue(value=v, source_document="test", confidence=1.0)
            for k, v in values.items()
        },
        series=identity.get("series", {}),
    )


@pytest.fixture
def make_upload():
    def _make(name: str, content: bytes, content_type: str | None = None) -> UploadedFile:
        return UploadedFile(filename=name, content=content, content_type=content_type)
    return _make


@pytest.fixture
def income_statement_txt() -> bytes:
    return (
        b"Business Name: Acme Ltd\nDocument Type: Income Statement\nCurrency: USD\n"
        b"Reporting Period: FY2025\nRevenue: 1,000,000\nPrevious Revenue: 900,000\n"
        b"Cost of Goods Sold: 450,000\nOperating Expenses: 300,000\nNet Profit: 150,000\n"
        b"Operating Cash Flow: 160,000\nCurrent Assets: 300,000\nCurrent Liabilities: 120,000\n"
        b"Total Liabilities: 200,000\nEquity: 400,000\nCash Balance: 90,000\n"
    )


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    import app as app_module

    with TestClient(app_module.app) as test_client:
        yield test_client
