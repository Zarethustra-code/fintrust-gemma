"""Pydantic schemas for FinTrust Gemma (requests, financial data, and reports)."""

from models.financial import (
    LINE_ITEM_FIELDS,
    SERIES_FIELDS,
    SIGNED_FIELDS,
    ExtractedFinancials,
    ExtractedValue,
    FinancialProfile,
)
from models.request import DemoRequest, ScoreRequest
from models.response import (
    BusinessInfo,
    Confidence,
    CrossDocumentFinding,
    DataQuality,
    DocumentInfo,
    ExtractionResponse,
    FinancialMetrics,
    FinTrustReport,
    Flag,
    FunctionCall,
    Recommendation,
    RiskLevel,
    ScoreBreakdown,
)

__all__ = [
    "LINE_ITEM_FIELDS",
    "SERIES_FIELDS",
    "SIGNED_FIELDS",
    "ExtractedFinancials",
    "ExtractedValue",
    "FinancialProfile",
    "DemoRequest",
    "ScoreRequest",
    "BusinessInfo",
    "Confidence",
    "CrossDocumentFinding",
    "DataQuality",
    "DocumentInfo",
    "ExtractionResponse",
    "FinancialMetrics",
    "FinTrustReport",
    "Flag",
    "FunctionCall",
    "Recommendation",
    "RiskLevel",
    "ScoreBreakdown",
]
