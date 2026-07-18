"""Validation & normalization: extracted facts -> a numeric FinancialProfile.

Turns the raw, best-effort :class:`ExtractedFinancials` (Gemma's output) into the
validated :class:`FinancialProfile` the deterministic engine consumes:

* Non-signed figures that arrive negative are corrected to their absolute value
  (with a warning) — a common OCR/sign artifact.
* A few composites are **derived by strict accounting identity** when absent and
  their inputs are present (e.g. ``gross_profit = revenue - cost_of_goods_sold``).
  These are *calculations*, recorded as function calls — never presented as facts
  read from a document.
* Nothing is imputed here. A field with no value stays ``None`` (imputation for the
  ML vector happens separately, in ``financial.feature_extractor``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from models.financial import (
    LINE_ITEM_FIELDS,
    SIGNED_FIELDS,
    ExtractedFinancials,
    FinancialProfile,
)
from models.response import FunctionCall

# Core fields whose presence defines a "reasonably complete" submission. Used for
# the human-facing missing-fields list (completeness itself is measured on the ML
# feature vector, in feature_extractor).
CORE_FIELDS: list[str] = [
    "revenue",
    "net_profit",
    "current_assets",
    "current_liabilities",
    "total_assets",
    "total_liabilities",
    "equity",
    "cash_balance",
    "operating_cash_flow",
    "existing_debt",
    "accounts_receivable",
]


@dataclass
class NormalizationResult:
    profile: FinancialProfile
    warnings: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    derivations: list[FunctionCall] = field(default_factory=list)


def _derive(
    values: dict[str, Optional[float]],
    target: str,
    a: str,
    b: str,
    op,
    derivations: list[FunctionCall],
) -> None:
    """Derive ``target = op(a, b)`` iff target is missing and a, b are present."""
    if values.get(target) is not None:
        return
    va, vb = values.get(a), values.get(b)
    if va is None or vb is None:
        return
    result = op(va, vb)
    values[target] = result
    derivations.append(
        FunctionCall(
            name=f"derive_{target}",
            inputs={a: va, b: vb},
            output=result,
            status="ok",
            note=f"Derived by accounting identity: {target} = {a} - {b}.",
        )
    )


def normalize(extracted: ExtractedFinancials, default_currency: str = "USD") -> NormalizationResult:
    """Normalize extracted facts into a validated numeric profile."""
    warnings: list[str] = []
    values: dict[str, Optional[float]] = {name: None for name in LINE_ITEM_FIELDS}

    for name in LINE_ITEM_FIELDS:
        item = extracted.line_items.get(name)
        if item is None or item.value is None:
            continue
        val = float(item.value)
        if name not in SIGNED_FIELDS and val < 0:
            warnings.append(
                f"'{LINE_ITEM_FIELDS[name]}' was read as negative ({val:g}); "
                "using its absolute value."
            )
            val = abs(val)
        values[name] = val

    derivations: list[FunctionCall] = []
    _derive(values, "gross_profit", "revenue", "cost_of_goods_sold", lambda a, b: a - b, derivations)
    _derive(values, "operating_profit", "gross_profit", "operating_expenses", lambda a, b: a - b, derivations)
    _derive(values, "operating_cash_flow", "cash_inflows", "cash_outflows", lambda a, b: a - b, derivations)

    profile = FinancialProfile(
        business_name=extracted.business_name,
        reporting_period=extracted.reporting_period,
        currency=extracted.currency or default_currency,
        values=values,
        monthly_revenue=extracted.series.get("monthly_revenue"),
        monthly_net_cash_flow=extracted.series.get("monthly_net_cash_flow"),
    )

    missing_fields = [
        LINE_ITEM_FIELDS[name] for name in CORE_FIELDS if values.get(name) is None
    ]
    return NormalizationResult(
        profile=profile,
        warnings=warnings,
        missing_fields=missing_fields,
        derivations=derivations,
    )
