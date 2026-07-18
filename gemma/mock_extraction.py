"""Deterministic, offline extraction for the ``mock`` Gemma backend.

This is NOT a language model. It is a transparent rule-based parser over the
*structured* demo/test documents (labelled ``Field: value`` lines and ``Field |
value`` CSV rows). It exists so the whole pipeline — upload → extract → score →
report → narrative — runs reproducibly with zero setup and no paid API, and so the
tests are deterministic.

Everything it emits is attributed to the ``mock`` backend in the report, so it is
never presented as a real Gemma result. On genuinely unstructured, real-world
documents you must use the ``local`` or ``api`` backend with an actual Gemma model.
"""

from __future__ import annotations

import re
from typing import Optional

from gemma.schemas import coerce_number
from models.financial import LINE_ITEM_FIELDS

# --------------------------------------------------------------------------- #
# Label patterns (checked in priority order — most specific first).
# --------------------------------------------------------------------------- #
_SERIES_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("monthly_net_cash_flow", re.compile(r"monthly\s+(net\s+)?cash[\s_-]*flow", re.I)),
    ("monthly_revenue", re.compile(r"monthly\s+(revenue|sales|turnover)", re.I)),
]

# Order matters: the FIRST matching pattern wins, so more specific / easily-confused
# labels are listed before broader ones. In particular the cash-flow family
# (operating cash flow / inflows / outflows) is checked BEFORE ``cash_balance`` so a
# label like "Operating Cash Flow" is never captured as a cash balance.
_FIELD_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("previous_revenue", re.compile(r"(previous|prior|last)[\s-]*(year|period)?\s*(revenue|sales|turnover)", re.I)),
    ("cost_of_goods_sold", re.compile(r"(cost of goods sold|cogs|cost of sales)", re.I)),
    ("gross_profit", re.compile(r"gross profit", re.I)),
    ("operating_expenses", re.compile(r"(operating expenses|opex|operating costs|total expenses)", re.I)),
    ("operating_profit", re.compile(r"(operating profit|operating income|ebit)\b", re.I)),
    ("net_profit", re.compile(r"(net profit|net income|net earnings|net loss|profit for the (year|period))", re.I)),
    ("tax_amount", re.compile(r"(income tax|tax amount|tax payable|tax paid|gst payable|vat payable|gst|vat)", re.I)),
    ("monthly_debt_payments", re.compile(r"(monthly debt (payment|service)|monthly (loan )?repayment|monthly instal?lment|debt service per month)", re.I)),
    ("existing_debt", re.compile(r"(existing debt|total debt|outstanding (debt|loans?)|loans? payable|borrowings|long[\s-]*term debt|term loan)", re.I)),
    ("operating_cash_flow", re.compile(r"(operating cash flow|cash flow from operations|net cash (from|used in) operating|net operating cash)", re.I)),
    ("cash_inflows", re.compile(r"(cash inflows?|total deposits|total inflows|total credits|deposits)", re.I)),
    ("cash_outflows", re.compile(r"(cash outflows?|total withdrawals|total outflows|total debits|withdrawals)", re.I)),
    ("current_assets", re.compile(r"current assets", re.I)),
    ("current_liabilities", re.compile(r"current liabilities", re.I)),
    ("total_assets", re.compile(r"total assets", re.I)),
    ("total_liabilities", re.compile(r"total liabilities", re.I)),
    ("equity", re.compile(r"(total equity|shareholders?'?\s*equity|owners?'?\s*equity|net equity|equity)", re.I)),
    ("cash_balance", re.compile(r"(cash and cash equivalents|cash balance|cash at bank|closing cash|opening cash|cash on hand|cash equivalents|\bcash\b(?!\s*(flow|in|out|from|used|and|equivalent)))", re.I)),
    ("accounts_receivable", re.compile(r"(accounts receivable|trade receivables|receivables|debtors)", re.I)),
    ("accounts_payable", re.compile(r"(accounts payable|trade payables|payables|creditors)", re.I)),
    ("inventory", re.compile(r"(inventory|inventories|stock on hand)", re.I)),
    ("invoice_total", re.compile(r"(invoice total|total invoiced|total invoices|invoiced amount|total billed)", re.I)),
    ("paid_invoices", re.compile(r"(\bpaid invoices|invoices paid|amount paid)", re.I)),
    ("unpaid_invoices", re.compile(r"(unpaid invoices|invoices unpaid|outstanding invoices|amount outstanding)", re.I)),
    ("overdue_invoices", re.compile(r"(overdue invoices|invoices overdue|past due|amount overdue)", re.I)),
    ("average_invoice_payment_delay_days", re.compile(r"(average (invoice )?payment delay|avg payment delay|days sales outstanding|\bdso\b|average collection period)", re.I)),
    ("revenue", re.compile(r"(total revenue|net sales|gross sales|\brevenue\b|\bsales\b|turnover|total income)", re.I)),
]

_BUSINESS_NAME_RE = re.compile(r"(business name|company name|company|business|entity|trading as|legal name)", re.I)
_PERIOD_RE = re.compile(r"(reporting period|financial year|fiscal year|for the (year|period)|period ended|as at|as of|\bfy\b|period)", re.I)
_CURRENCY_LABEL_RE = re.compile(r"currency", re.I)
_CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|INR|AUD|CAD|SGD|JPY|CNY|AED)\b")
_CURRENCY_SYMBOL = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY"}

# document_type keyword -> classification.
_CLASS_KEYWORDS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\binvoice\b", re.I), "invoice"),
    (re.compile(r"(bank statement|account statement|statement of account)", re.I), "bank_statement"),
    (re.compile(r"balance sheet", re.I), "balance_sheet"),
    (re.compile(r"(income statement|profit and loss|profit & loss|p&l|statement of operations)", re.I), "income_statement"),
    (re.compile(r"cash[\s-]*flow", re.I), "cash_flow_statement"),
    (re.compile(r"general ledger", re.I), "general_ledger"),
    (re.compile(r"(tax report|tax return|gst return|vat return|gst report)", re.I), "tax_report"),
]


def _split_label_value(line: str) -> Optional[tuple[str, str]]:
    """Split 'Label: value' or 'Label | value | ...' into (label, value-part)."""
    if ":" in line:
        label, _, rest = line.partition(":")
        return label.strip(), rest.strip()
    if "|" in line:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2:
            return parts[0], " ".join(parts[1:])
    return None


def _parse_series(value_part: str) -> list[float]:
    nums = [coerce_number(tok) for tok in re.split(r"[,\|;/\s]+", value_part) if tok.strip()]
    return [n for n in nums if n is not None]


def _detect_currency(text: str) -> Optional[str]:
    code = _CURRENCY_CODE_RE.search(text)
    if code:
        return code.group(1).upper()
    for sym, iso in _CURRENCY_SYMBOL.items():
        if sym in text:
            return iso
    return None


def mock_classify(filename: str, text: str) -> str:
    """Deterministic document classification by filename + content keywords."""
    haystack = f"{filename}\n{text[:4000]}"
    for pattern, doc_type in _CLASS_KEYWORDS:
        if pattern.search(haystack):
            return doc_type
    return "unknown_financial_document"


def mock_extract(filename: str, text: str) -> dict:
    """Parse a structured document into the extraction dict shape.

    Returns the same JSON shape a real Gemma backend would (validated later by
    ``gemma.schemas.DocumentExtraction``). Missing fields are simply absent — never
    invented.
    """
    line_items: dict[str, dict] = {}
    series: dict[str, list[float]] = {}
    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = _detect_currency(text)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = _split_label_value(line)
        if parsed is None:
            continue
        label, value_part = parsed
        low_label = label.lower()

        # 1) Monthly series (checked before scalar revenue/cash-flow, whose labels
        #    they contain as a substring).
        series_hit = next((f for f, pat in _SERIES_PATTERNS if pat.search(low_label)), None)
        if series_hit is not None:
            nums = _parse_series(value_part)
            if nums:
                series[series_hit] = nums
            continue

        # 2) Scalar line items (first matching pattern wins). A matched label
        #    consumes the line so it can never be misread as an identity field.
        field_hit = next((f for f, pat in _FIELD_PATTERNS if pat.search(low_label)), None)
        if field_hit is not None:
            if field_hit not in line_items:
                num = coerce_number(value_part)
                if num is not None:
                    line_items[field_hit] = {
                        "value": num,
                        "currency": _detect_currency(value_part) or currency,
                        "period": reporting_period,
                        "location": None,
                        "confidence": 0.9,  # deterministic label match (mock)
                        "evidence": line[:160],
                    }
            continue

        # 3) Identity fields (no scalar/series matched this line).
        if business_name is None and _BUSINESS_NAME_RE.search(low_label):
            if value_part and coerce_number(value_part) is None:
                business_name = value_part[:120]
                continue
        if _CURRENCY_LABEL_RE.fullmatch(low_label) or low_label.startswith("currency"):
            cur = _detect_currency(value_part) or (value_part.strip()[:8] or None)
            if cur:
                currency = cur
            continue
        if reporting_period is None and _PERIOD_RE.search(low_label):
            if value_part:
                reporting_period = value_part[:80]
            continue

    return {
        "document_type": mock_classify(filename, text),
        "business_name": business_name,
        "reporting_period": reporting_period,
        "currency": currency,
        "line_items": line_items,
        "series": series,
    }


def mock_cross_document(per_doc_facts: list[dict]) -> list[dict]:
    """Deterministic cross-document consistency checks over structured facts.

    ``per_doc_facts`` items: {filename, document_type, currency, reporting_period,
    values: {field: number}}. Findings are grounded entirely in these numbers.
    """
    findings: list[dict] = []

    # Currency conflict.
    currencies = {f.get("currency") for f in per_doc_facts if f.get("currency")}
    if len(currencies) > 1:
        findings.append({
            "type": "currency_conflict",
            "message": f"Documents use conflicting currencies: {', '.join(sorted(currencies))}.",
            "severity": "MEDIUM",
            "documents": [f["filename"] for f in per_doc_facts if f.get("currency")],
            "evidence": None,
        })

    # Reporting-period mismatch — compared SEMANTICALLY (normalized), so "FY2025"
    # and "year ended 31 Dec 2025" are the same period, not a mismatch.
    from financial.period import normalize_period, periods_conflict

    dated = [(f["filename"], normalize_period(f.get("reporting_period")))
             for f in per_doc_facts if f.get("reporting_period")]
    conflict_docs: set[str] = set()
    for i in range(len(dated)):
        for j in range(i + 1, len(dated)):
            if periods_conflict(dated[i][1], dated[j][1]):
                conflict_docs.update({dated[i][0], dated[j][0]})
    if conflict_docs:
        raws = sorted({str(f.get("reporting_period")) for f in per_doc_facts
                       if f["filename"] in conflict_docs})
        findings.append({
            "type": "reporting_period_mismatch",
            "message": f"Documents cite conflicting reporting periods: {', '.join(raws)}.",
            "severity": "MEDIUM",
            "documents": sorted(conflict_docs),
            "evidence": None,
        })

    def _first_with(field: str):
        for f in per_doc_facts:
            val = f.get("values", {}).get(field)
            if val is not None:
                return f["filename"], val
        return None

    def _rel_diff(a: float, b: float) -> float:
        base = max(abs(a), abs(b), 1.0)
        return abs(a - b) / base

    # Revenue vs bank deposits (cash inflows).
    rev = _first_with("revenue")
    inflow = _first_with("cash_inflows")
    if rev and inflow and _rel_diff(rev[1], inflow[1]) > 0.2:
        findings.append({
            "type": "revenue_vs_deposits",
            "message": (
                f"Reported revenue ({rev[1]:,.0f}) differs from total bank deposits "
                f"({inflow[1]:,.0f}) by more than 20%."
            ),
            "severity": "MEDIUM",
            "documents": [rev[0], inflow[0]],
            "evidence": None,
        })

    # Unpaid invoices vs accounts receivable.
    unpaid = _first_with("unpaid_invoices")
    ar = _first_with("accounts_receivable")
    if unpaid and ar and _rel_diff(unpaid[1], ar[1]) > 0.2:
        findings.append({
            "type": "invoices_vs_receivables",
            "message": (
                f"Unpaid invoices ({unpaid[1]:,.0f}) do not match accounts receivable "
                f"({ar[1]:,.0f})."
            ),
            "severity": "LOW",
            "documents": [unpaid[0], ar[0]],
            "evidence": None,
        })

    return findings


def mock_narrative(facts: dict) -> Optional[str]:
    """Template a grounded analyst narrative from the supplied facts only.

    Uses only values present in ``facts`` (produced by ``gemma.narrative``). No new
    numbers are introduced. Deterministic given the same facts.
    """
    if not facts:
        return None
    risk_level = facts.get("risk_level", "INCONCLUSIVE")
    risk_score = facts.get("credit_risk_score")
    health = facts.get("business_health_score")
    confidence = facts.get("confidence", "LOW")
    completeness = facts.get("data_completeness_pct")
    flags = facts.get("top_flags") or []
    strengths = facts.get("strengths") or []

    sentences: list[str] = []
    lead = f"The business presents a {risk_level} credit-risk profile"
    if risk_score is not None and health is not None:
        lead += f" (risk score {risk_score}/100, financial-health score {health}/100)."
    else:
        lead += "."
    sentences.append(lead)

    if flags:
        joined = "; ".join(flags[:3])
        sentences.append(f"Key risk drivers include: {joined}.")
    else:
        sentences.append("No deterministic risk rules were triggered on the observed data.")

    if strengths:
        sentences.append("Mitigating strengths: " + "; ".join(strengths[:2]) + ".")

    if risk_level == "INCONCLUSIVE" or (confidence == "LOW"):
        pct = f"{completeness}% of expected fields" if completeness is not None else "limited data"
        sentences.append(
            f"Confidence is {confidence.lower()} because only {pct} could be established; "
            "further documentation is recommended before any decision."
        )
    return " ".join(sentences)
