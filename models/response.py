"""Output schema: the structured FinTrust credit report.

The report is intentionally *explainable* and separates its sources of truth:

* ``extracted_financials`` — facts read from documents (with provenance).
* ``metrics`` — deterministic Python calculations over those facts.
* ``flags`` — rule-based findings (each traceable to a feature + threshold).
* ``score_breakdown`` — exactly how the two scores were assembled (rules +
  Isolation-Forest anomaly), including the ML anomaly contribution.
* ``cross_document_findings`` — Gemma's consistency observations (not scored).
* ``gemma_narrative`` — Gemma's prose explanation, grounded only in the above.
* ``function_calls`` — the deterministic functions invoked, with inputs/outputs.

Every model uses ``extra="forbid"`` so malformed data can never slip through.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from config import DISCLAIMER, RISK_LOW_MAX, RISK_MEDIUM_MAX
from models.financial import ExtractedFinancials


class RiskLevel(str, Enum):
    """Credit-risk band. INCONCLUSIVE is a distinct verdict, not a score band.

    INCONCLUSIVE means the uploaded documents were too incomplete to responsibly
    classify and no strong confirmed risk rule fired. It is never produced by
    :meth:`from_score`; the scorer selects it explicitly.
    """

    INCONCLUSIVE = "INCONCLUSIVE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"

    @classmethod
    def from_score(cls, score: float) -> "RiskLevel":
        """LOW < RISK_LOW_MAX <= MEDIUM < RISK_MEDIUM_MAX <= HIGH (higher = riskier)."""
        if score < RISK_LOW_MAX:
            return cls.LOW
        if score < RISK_MEDIUM_MAX:
            return cls.MEDIUM
        return cls.HIGH


class Confidence(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class BusinessInfo(BaseModel):
    """Best-effort business identity (fields may be null)."""

    model_config = {"extra": "forbid"}

    name: Optional[str] = None
    reporting_period: Optional[str] = None
    reporting_period_normalized: Optional[dict] = Field(
        None, description="Structured period: fiscal_year, period_type, period_start, period_end."
    )
    currency: Optional[str] = None


class DocumentInfo(BaseModel):
    """One processed upload: what it was, how it was classified, any issues."""

    model_config = {"extra": "forbid"}

    filename: str
    document_type: str = Field(
        "unknown_financial_document",
        description="Classification: invoice / bank_statement / balance_sheet / "
        "income_statement / cash_flow_statement / general_ledger / tax_report / "
        "unknown_financial_document.",
    )
    size_bytes: int = 0
    text_chars: int = Field(0, description="Characters of text extracted from the document.")
    status: str = Field("processed", description="'processed' or 'rejected'.")
    warnings: list[str] = Field(default_factory=list)


class FinancialMetrics(BaseModel):
    """Deterministic financial ratios/figures. None where inputs were unavailable."""

    model_config = {"extra": "forbid"}

    revenue: Optional[float] = None
    revenue_growth: Optional[float] = Field(None, description="Period-over-period revenue growth (%).")
    gross_margin: Optional[float] = Field(None, description="Gross profit / revenue (%).")
    net_profit_margin: Optional[float] = Field(None, description="Net profit / revenue (%).")
    operating_margin: Optional[float] = Field(None, description="Operating profit / revenue (%).")
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None
    working_capital: Optional[float] = None
    debt_to_equity: Optional[float] = None
    debt_to_assets: Optional[float] = None
    debt_service_coverage_ratio: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    cash_flow_coverage: Optional[float] = Field(
        None, description="Operating cash flow / total liabilities."
    )
    receivables_collection_ratio: Optional[float] = Field(
        None, description="Accounts receivable / revenue."
    )
    overdue_invoice_ratio: Optional[float] = Field(
        None, description="Overdue invoices / invoice total (%)."
    )
    average_invoice_payment_delay_days: Optional[float] = None
    expense_ratio: Optional[float] = Field(
        None, description="(COGS + operating expenses) / revenue."
    )
    cash_reserve_coverage_months: Optional[float] = Field(
        None, description="Cash balance / average monthly outflow (months of runway)."
    )
    transaction_volatility: Optional[float] = Field(
        None, description="Coefficient of variation of monthly cash flow (0=stable)."
    )
    revenue_concentration: Optional[float] = Field(
        None, description="Share of annual revenue in the single largest month (0-1)."
    )


class Flag(BaseModel):
    """One fired rule and the risk points it contributed (fully traceable)."""

    model_config = {"extra": "forbid"}

    rule: str = Field(..., description="Machine-readable rule name.")
    message: str = Field(..., description="Human-readable explanation.")
    feature: str = Field(..., description="The feature/metric inspected.")
    observed_value: Optional[float] = Field(None, description="The observed value that tripped it.")
    threshold: Optional[float] = Field(None, description="The configured threshold.")
    points: float = Field(..., description="Risk points added to the credit-risk score.")
    severity: str = Field("MEDIUM", description="LOW / MEDIUM / HIGH (UI emphasis only).")
    source: Optional[str] = Field(None, description="Source document or evidence, when available.")


class ScoreBreakdown(BaseModel):
    """Exactly how the scores were assembled, for full explainability."""

    model_config = {"extra": "forbid"}

    rule_penalties: list[Flag] = Field(default_factory=list)
    rule_penalty_total: float = 0.0
    anomaly_score: float = Field(
        0.0, description="Isolation Forest anomaly signal, normalized 0-100."
    )
    anomaly_weight: float = 0.0
    anomaly_contribution: float = Field(
        0.0, description="anomaly_score * weight * completeness_factor (points added)."
    )
    supervised_prob: Optional[float] = Field(
        None, description="Optional supervised P(default) in [0,100], or null if no model."
    )
    supervised_weight: float = 0.0
    supervised_contribution: float = 0.0
    data_completeness: float = Field(
        1.0, description="Fraction of expected features directly observed."
    )
    completeness_factor: float = Field(
        1.0, description="Down-weight applied to the anomaly contribution (>= floor)."
    )
    anomaly_gated: bool = Field(
        False,
        description="True when the anomaly signal was disabled because data completeness "
        "was below the configured floor (too little observed to trust it).",
    )
    health_components: dict[str, float] = Field(
        default_factory=dict,
        description="Named contributions that make up the business-health score.",
    )
    raw_total: float = Field(0.0, description="Sum of risk contributions before clamping.")


class FunctionCall(BaseModel):
    """Record of one deterministic financial function invoked during analysis."""

    model_config = {"extra": "forbid"}

    name: str
    inputs: dict[str, Optional[float]] = Field(default_factory=dict)
    output: Optional[float] = None
    status: str = Field("ok", description="'ok' or 'skipped_missing_data'.")
    note: Optional[str] = None


class ToolCall(BaseModel):
    """Record of one tool the model requested and the orchestrator handled.

    This is the *agentic* tool-calling history: Gemma (or the mock) requests a
    deterministic financial tool by name with arguments; the orchestrator validates
    the request against the ToolRegistry, executes approved tools, and feeds the
    result back to the model. Every step is logged for full auditability.
    """

    model_config = {"extra": "forbid"}

    name: str = Field(..., description="Requested tool name.")
    arguments: dict[str, Optional[float]] = Field(default_factory=dict)
    status: str = Field(
        ..., description="executed | rejected_unknown_tool | rejected_invalid_args | skipped_missing_data."
    )
    result: Optional[float] = None
    execution_ms: float = Field(0.0, description="Wall-clock execution time in milliseconds.")
    requested_by: str = Field("gemma", description="Who requested the tool (gemma backend name).")
    note: Optional[str] = None


class ProcessingInfo(BaseModel):
    """Observability metadata for the demo/UI: backend, timings, tool count, confidence."""

    model_config = {"extra": "forbid"}

    gemma_backend: str = "mock"
    gemma_model: Optional[str] = None
    gemma_connected: bool = False
    multimodal_used: bool = False
    tool_calls_executed: int = 0
    extraction_confidence: Optional[float] = Field(
        None, description="Mean confidence of the extracted values (0-1), if available."
    )
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_ms: float = 0.0


class CrossDocumentFinding(BaseModel):
    """A Gemma-observed cross-document consistency signal (observation, not score)."""

    model_config = {"extra": "forbid"}

    type: str = Field(..., description="e.g. revenue_vs_deposits, duplicate_invoice, currency_conflict.")
    message: str
    severity: str = Field("INFO", description="INFO / LOW / MEDIUM / HIGH.")
    documents: list[str] = Field(default_factory=list)
    evidence: Optional[str] = None


class Recommendation(BaseModel):
    """Conservative lending recommendation. Never a guarantee of approval."""

    model_config = {"extra": "forbid"}

    decision: str = Field(
        ...,
        description="Insufficient data / Manual review required / Potentially eligible / "
        "Elevated risk / Not recommended based on available evidence.",
    )
    indicative_financing_capacity: Optional[float] = Field(
        None,
        description="Deterministically-computed indicative financing capacity (NOT an approval), "
        "only when the data supports it. See capacity_basis for the formula.",
    )
    capacity_basis: Optional[str] = Field(
        None, description="Plain-language explanation of how the capacity figure was computed."
    )
    suggested_loan_amount: Optional[float] = Field(
        None,
        description="DEPRECATED alias of indicative_financing_capacity (kept for backward "
        "compatibility). Mirrors the same value; does not imply loan approval.",
    )
    currency: Optional[str] = None
    conditions: list[str] = Field(default_factory=list)
    rationale: Optional[str] = None
    disclaimer: str = DISCLAIMER


class DataQuality(BaseModel):
    """Transparency about what could and couldn't be established."""

    model_config = {"extra": "forbid"}

    completeness: float = Field(0.0, description="Fraction of expected fields observed (0-1).")
    confidence: Confidence = Confidence.LOW
    missing_fields: list[str] = Field(default_factory=list)
    documents_processed: int = 0
    warnings: list[str] = Field(default_factory=list)


class FinTrustReport(BaseModel):
    """The full, structured SME credit report returned to the caller."""

    model_config = {"extra": "forbid"}

    analysis_id: str
    business: BusinessInfo = Field(default_factory=BusinessInfo)
    documents: list[DocumentInfo] = Field(default_factory=list)
    extracted_financials: ExtractedFinancials = Field(default_factory=ExtractedFinancials)
    metrics: FinancialMetrics = Field(default_factory=FinancialMetrics)

    business_health_score: Optional[int] = Field(
        None, ge=0, le=100,
        description="0 = weak financial health, 100 = strong. NULL when no health "
        "dimension could be observed (insufficient information) — not 50.",
    )
    credit_risk_score: int = Field(
        ..., ge=0, le=100, description="0 = lower observed risk, 100 = higher observed risk."
    )
    risk_level: RiskLevel

    recommendation: Recommendation
    flags: list[Flag] = Field(default_factory=list)
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    function_calls: list[FunctionCall] = Field(
        default_factory=list,
        description="Deterministic metric computations run to populate the report (the "
        "full calculation trace).",
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Agentic tool-calling history: tools the model requested, validated and executed.",
    )
    cross_document_findings: list[CrossDocumentFinding] = Field(default_factory=list)
    data_quality: DataQuality = Field(default_factory=DataQuality)
    processing: Optional[ProcessingInfo] = Field(
        None, description="Observability metadata: backend, timings, tool count, extraction confidence."
    )

    explanation: str = Field(..., description="Deterministic plain-language justification.")
    gemma_narrative: Optional[str] = Field(
        default=None,
        description="Optional Gemma-written analyst summary, grounded only in the "
        "supplied metrics/flags. Null when disabled or unavailable; the scores and "
        "explanation are always produced deterministically regardless.",
    )
    gemma_backend: Optional[str] = Field(
        None, description="Which Gemma backend produced the extraction (mock/local/api)."
    )
    generated_at: Optional[str] = Field(None, description="ISO-8601 UTC timestamp.")


# Convenience alias used by the extraction-only endpoint.
class ExtractionResponse(BaseModel):
    """Response for /extract: extraction facts + classification, no scoring."""

    model_config = {"extra": "forbid"}

    analysis_id: str
    business: BusinessInfo = Field(default_factory=BusinessInfo)
    documents: list[DocumentInfo] = Field(default_factory=list)
    extracted_financials: ExtractedFinancials = Field(default_factory=ExtractedFinancials)
    cross_document_findings: list[CrossDocumentFinding] = Field(default_factory=list)
    data_quality: DataQuality = Field(default_factory=DataQuality)
    gemma_backend: Optional[str] = None
    generated_at: Optional[str] = None


def as_jsonable(obj: Any) -> Any:
    """Small helper for tests/logging: dump a pydantic model to plain data."""
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return obj
