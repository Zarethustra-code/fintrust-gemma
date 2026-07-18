"""Pydantic schemas for Gemma's structured output.

Gemma output is treated as **untrusted** until it validates against these
schemas. They are deliberately lenient about *extra* keys (a real model may add
chatter) but strict about *values*: numbers are coerced from strings, unknown
line-item names are dropped (a model cannot invent a new financial field), and the
document type is constrained to the known set. Anything unparseable becomes
``None`` rather than a guessed figure.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, field_validator

from models.financial import LINE_ITEM_FIELDS, SERIES_FIELDS

# Allowed document classifications.
DOCUMENT_TYPES: tuple[str, ...] = (
    "invoice",
    "bank_statement",
    "balance_sheet",
    "income_statement",
    "cash_flow_statement",
    "general_ledger",
    "tax_report",
    "unknown_financial_document",
)

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def coerce_number(value) -> Optional[float]:
    """Best-effort numeric coercion; None if not a real number.

    Handles thousands separators, currency symbols, and accounting negatives
    written in parentheses, e.g. ``"(12,500)"`` -> ``-12500.0``. Never raises.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    match = _NUM_RE.search(text)
    if not match:
        return None
    try:
        num = float(match.group(0).replace(",", ""))
    except ValueError:
        return None
    return -num if negative else num


class RawExtractedValue(BaseModel):
    """One extracted figure as Gemma returned it (pre-normalization)."""

    model_config = {"extra": "ignore"}

    value: Optional[float] = None
    currency: Optional[str] = None
    period: Optional[str] = None
    location: Optional[str] = None
    confidence: Optional[float] = None
    evidence: Optional[str] = None

    @field_validator("value", mode="before")
    @classmethod
    def _coerce_value(cls, v):
        return coerce_number(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_conf(cls, v):
        num = coerce_number(v)
        if num is None:
            return None
        return max(0.0, min(1.0, num))

    @field_validator("evidence")
    @classmethod
    def _truncate_evidence(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = str(v).strip()
        return v[:240] if v else None


class DocumentExtraction(BaseModel):
    """The full structured extraction for one document."""

    model_config = {"extra": "ignore"}

    document_type: str = "unknown_financial_document"
    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = None
    line_items: dict[str, RawExtractedValue] = {}
    series: dict[str, list[float]] = {}

    @field_validator("document_type", mode="before")
    @classmethod
    def _valid_type(cls, v) -> str:
        text = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
        return text if text in DOCUMENT_TYPES else "unknown_financial_document"

    @field_validator("line_items", mode="before")
    @classmethod
    def _filter_line_items(cls, v):
        """Drop any key that is not a canonical financial field (anti-hallucination)."""
        if not isinstance(v, dict):
            return {}
        cleaned = {}
        for key, item in v.items():
            norm = str(key).strip().lower()
            if norm in LINE_ITEM_FIELDS:
                cleaned[norm] = item if isinstance(item, dict) else {"value": item}
        return cleaned

    @field_validator("series", mode="before")
    @classmethod
    def _filter_series(cls, v):
        if not isinstance(v, dict):
            return {}
        cleaned: dict[str, list[float]] = {}
        for key, seq in v.items():
            norm = str(key).strip().lower()
            if norm in SERIES_FIELDS and isinstance(seq, (list, tuple)):
                nums = [coerce_number(x) for x in seq]
                cleaned[norm] = [n for n in nums if n is not None]
        return cleaned


class CrossDocFindingOut(BaseModel):
    """One cross-document observation as returned by a Gemma backend."""

    model_config = {"extra": "ignore"}

    type: str = "observation"
    message: str = ""
    severity: str = "INFO"
    documents: list[str] = []
    evidence: Optional[str] = None

    @field_validator("severity", mode="before")
    @classmethod
    def _valid_severity(cls, v) -> str:
        text = str(v or "INFO").strip().upper()
        return text if text in ("INFO", "LOW", "MEDIUM", "HIGH") else "INFO"
