"""Input schemas for the JSON endpoints (/score, /demo).

The file-upload endpoints (/analyze, /extract) take multipart uploads, not a JSON
body, so they are validated in ``document_processing.file_validator`` instead.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator

from models.financial import LINE_ITEM_FIELDS


class ScoreRequest(BaseModel):
    """Score-only request: a caller supplies a pre-built normalized profile.

    Keys of ``values`` are canonical field names (see
    ``models.financial.LINE_ITEM_FIELDS``). Unknown keys are rejected; missing keys
    are treated as unobserved (never as zero). No documents are read.
    """

    model_config = {"extra": "forbid"}

    values: dict[str, Optional[float]] = Field(
        ...,
        description="Canonical financial field name -> numeric value (None allowed).",
    )
    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = Field("USD", description="Currency for any suggested loan amount.")
    monthly_revenue: Optional[list[float]] = Field(
        None, description="Optional monthly revenue series for volatility/concentration."
    )
    monthly_net_cash_flow: Optional[list[float]] = Field(
        None, description="Optional monthly net cash-flow series for volatility."
    )
    include_narrative: Optional[bool] = Field(
        None, description="Override the Gemma narrative on/off for this request."
    )

    @field_validator("values")
    @classmethod
    def _known_fields(cls, v: dict[str, Optional[float]]) -> dict[str, Optional[float]]:
        unknown = set(v) - set(LINE_ITEM_FIELDS)
        if unknown:
            raise ValueError(
                f"Unknown financial field(s): {sorted(unknown)}. "
                f"Valid fields: {sorted(LINE_ITEM_FIELDS)}"
            )
        return v


class DemoRequest(BaseModel):
    """Analyze a bundled sample business (no upload required)."""

    model_config = {"extra": "forbid"}

    business: Optional[str] = Field(
        None,
        description="Sample business key (e.g. 'healthy', 'medium_risk', 'high_risk'). "
        "If null, the first available sample is used.",
    )
    include_narrative: Optional[bool] = None
