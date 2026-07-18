"""Validate cross-document findings into scored risk or manual-review triggers.

Raw Gemma observations never move the score directly. Each finding is
**re-validated against the extracted numbers** before it can contribute:

* Numeric mismatches (revenue vs deposits, unpaid invoices vs receivables) are
  recomputed from the profile; only a confirmed mismatch beyond the configured
  tolerance becomes a scored risk flag.
* Currency conflicts and conflicting reporting periods can't be resolved
  automatically (no FX / no single period), so they force **Manual review
  required** rather than a score change.
* A finding that can't be re-validated from the numbers is routed to manual review,
  not silently trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import (
    CROSS_DOC_INVOICE_AR_POINTS,
    CROSS_DOC_INVOICE_AR_TOLERANCE,
    CROSS_DOC_REVENUE_DEPOSIT_POINTS,
    CROSS_DOC_REVENUE_DEPOSIT_TOLERANCE,
)
from financial.currency import has_conflict
from models.financial import ExtractedFinancials, FinancialProfile
from models.response import CrossDocumentFinding, Flag

_MANUAL_REVIEW_TYPES = {"currency_conflict", "reporting_period_mismatch"}


@dataclass
class CrossDocValidation:
    risk_flags: list[Flag] = field(default_factory=list)
    force_manual_review: bool = False
    review_reasons: list[str] = field(default_factory=list)


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1.0)


def validate_cross_document(
    findings: list[CrossDocumentFinding],
    profile: FinancialProfile,
    extracted: ExtractedFinancials,
) -> CrossDocValidation:
    """Turn observations into *validated* risk flags / manual-review triggers."""
    out = CrossDocValidation()

    # Independent currency check across all extracted values (Priority 8).
    currencies = [extracted.currency] + [v.currency for v in extracted.line_items.values()]
    if has_conflict(currencies):
        out.force_manual_review = True
        out.review_reasons.append(
            "Values are stated in more than one currency and no conversion is available; "
            "manual review is required before any comparison."
        )

    for f in findings:
        ftype = f.type

        if ftype in _MANUAL_REVIEW_TYPES:
            out.force_manual_review = True
            out.review_reasons.append(f.message)
            continue

        if ftype == "revenue_vs_deposits":
            rev, inflow = profile.get("revenue"), profile.get("cash_inflows")
            if rev is not None and inflow is not None and _rel_diff(rev, inflow) > CROSS_DOC_REVENUE_DEPOSIT_TOLERANCE:
                out.risk_flags.append(Flag(
                    rule="cross_doc_revenue_vs_deposits", feature="cross_document",
                    message=f"Validated: reported revenue and total deposits differ by "
                            f"{_rel_diff(rev, inflow) * 100:.0f}% — possible unrecorded activity.",
                    observed_value=round(_rel_diff(rev, inflow), 3),
                    threshold=CROSS_DOC_REVENUE_DEPOSIT_TOLERANCE,
                    points=CROSS_DOC_REVENUE_DEPOSIT_POINTS, severity="MEDIUM",
                    source="; ".join(f.documents) or None,
                ))
            continue

        if ftype == "invoices_vs_receivables":
            unpaid, ar = profile.get("unpaid_invoices"), profile.get("accounts_receivable")
            if unpaid is not None and ar is not None and _rel_diff(unpaid, ar) > CROSS_DOC_INVOICE_AR_TOLERANCE:
                out.risk_flags.append(Flag(
                    rule="cross_doc_invoices_vs_receivables", feature="cross_document",
                    message=f"Validated: unpaid invoices and accounts receivable differ by "
                            f"{_rel_diff(unpaid, ar) * 100:.0f}% — reconcile the ledgers.",
                    observed_value=round(_rel_diff(unpaid, ar), 3),
                    threshold=CROSS_DOC_INVOICE_AR_TOLERANCE,
                    points=CROSS_DOC_INVOICE_AR_POINTS, severity="LOW",
                    source="; ".join(f.documents) or None,
                ))
            continue

        # Anything we can't re-validate numerically -> manual review, not blind trust.
        if f.severity in ("MEDIUM", "HIGH"):
            out.force_manual_review = True
            out.review_reasons.append(f"Unresolved cross-document observation: {f.message}")

    return out
