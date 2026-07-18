"""Core financial data schemas — the shared vocabulary of the pipeline.

Three layers, kept deliberately distinct so the report can separate *facts* from
*calculations*:

* :class:`ExtractedValue` — one value **as read from a document**, carrying its
  provenance (currency, period, source document, location, confidence, evidence
  snippet). This is a fact, not a derivation.
* :class:`ExtractedFinancials` — the full bag of extracted facts for one analysis
  (business identity + a dict of line items + optional monthly series).
* :class:`FinancialProfile` — the validated, normalized numeric view that the
  deterministic metric functions, rules and Isolation Forest consume. Missing
  fields are ``None`` here (never invented); imputation for the ML vector happens
  later and separately, in ``financial.feature_extractor``.

``LINE_ITEM_FIELDS`` is the single source of truth for which scalar financial
figures the system understands. Gemma's extraction schema, the normalizer and the
metric functions all agree on these names.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Canonical scalar line items (single source of truth)
# --------------------------------------------------------------------------- #
# name -> short human label. Order is presentation order in the UI.
LINE_ITEM_FIELDS: dict[str, str] = {
    # Income statement
    "revenue": "Revenue",
    "previous_revenue": "Revenue (prior period)",
    "cost_of_goods_sold": "Cost of goods sold",
    "gross_profit": "Gross profit",
    "operating_expenses": "Operating expenses",
    "operating_profit": "Operating profit",
    "net_profit": "Net profit",
    "tax_amount": "Tax amount",
    # Balance sheet
    "current_assets": "Current assets",
    "current_liabilities": "Current liabilities",
    "total_assets": "Total assets",
    "total_liabilities": "Total liabilities",
    "equity": "Equity",
    "cash_balance": "Cash balance",
    "accounts_receivable": "Accounts receivable",
    "accounts_payable": "Accounts payable",
    "inventory": "Inventory",
    # Debt
    "existing_debt": "Existing debt",
    "monthly_debt_payments": "Monthly debt payments",
    # Cash flow
    "operating_cash_flow": "Operating cash flow",
    "cash_inflows": "Cash inflows",
    "cash_outflows": "Cash outflows",
    # Invoices / receivables detail
    "invoice_total": "Invoice total",
    "paid_invoices": "Paid invoices",
    "unpaid_invoices": "Unpaid invoices",
    "overdue_invoices": "Overdue invoices",
    "average_invoice_payment_delay_days": "Avg invoice payment delay (days)",
}

# Fields that may legitimately be negative (profit/loss, cash flow, working
# capital-ish). Everything else must be >= 0 after normalization.
SIGNED_FIELDS: frozenset[str] = frozenset(
    {
        "gross_profit",
        "operating_profit",
        "net_profit",
        "operating_cash_flow",
    }
)

# Optional monthly time series (used for volatility / concentration features).
SERIES_FIELDS: dict[str, str] = {
    "monthly_revenue": "Monthly revenue series",
    "monthly_net_cash_flow": "Monthly net cash-flow series",
}


class ExtractedValueCandidate(BaseModel):
    """One candidate reading of a financial value (before selection).

    When several documents report the same field, every reading is kept as a
    candidate so nothing is silently overwritten; the winner is promoted to the
    :class:`ExtractedValue` and the reason recorded.
    """

    model_config = {"extra": "forbid"}

    value: Optional[float] = None
    currency: Optional[str] = None
    period: Optional[str] = None
    source_document: Optional[str] = None
    location: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    evidence: Optional[str] = None


class ExtractedValue(BaseModel):
    """A single financial value read from a document, with its provenance.

    ``value`` may be ``None`` when the model located the label but could not read a
    number — we surface the uncertainty rather than invent a figure. When the same
    field was read from more than one document, every reading is preserved in
    ``candidates`` and ``selection_reason`` explains why this one was chosen.
    """

    model_config = {"extra": "forbid"}

    value: Optional[float] = Field(None, description="The selected numeric value, or null if unreadable.")
    currency: Optional[str] = Field(None, description="ISO-ish currency code/symbol if stated.")
    period: Optional[str] = Field(None, description="Reporting period this value belongs to.")
    source_document: Optional[str] = Field(None, description="Filename it was read from.")
    location: Optional[str] = Field(None, description="Page number or section, if known.")
    confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Extraction confidence 0-1, if available."
    )
    evidence: Optional[str] = Field(
        None, description="Short verbatim snippet supporting the value (may be truncated)."
    )
    candidates: list[ExtractedValueCandidate] = Field(
        default_factory=list,
        description="All readings of this field across documents (>=2 means a conflict was resolved).",
    )
    selection_reason: Optional[str] = Field(
        None, description="Why this value was selected over other candidates, when there were several."
    )


class ExtractedFinancials(BaseModel):
    """All facts extracted from the uploaded documents for one analysis."""

    model_config = {"extra": "forbid"}

    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = None

    line_items: dict[str, ExtractedValue] = Field(
        default_factory=dict,
        description="Canonical field name -> extracted value+provenance (present fields only).",
    )
    series: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Optional monthly series (e.g. monthly_revenue) for volatility features.",
    )

    def value(self, field: str) -> Optional[float]:
        """Convenience: the plain numeric value for ``field`` (or None)."""
        item = self.line_items.get(field)
        return None if item is None else item.value


class FinancialProfile(BaseModel):
    """Validated, normalized numeric view consumed by the deterministic engine.

    Every scalar in ``LINE_ITEM_FIELDS`` is exposed as an optional attribute here
    (via ``values``), plus the optional monthly series. ``None`` means "not
    observed" — it is never treated as zero by the metric functions.
    """

    model_config = {"extra": "forbid"}

    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = None

    values: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description="Canonical field name -> normalized numeric value or None.",
    )
    monthly_revenue: Optional[list[float]] = None
    monthly_net_cash_flow: Optional[list[float]] = None

    def get(self, field: str) -> Optional[float]:
        """Numeric value for ``field`` or None if missing/unknown."""
        return self.values.get(field)
