"""Analysis orchestration — the pipeline wiring, kept out of app.py.

    Uploaded docs
        -> document parsing (document_processing)
        -> Gemma structured extraction + validation, with provenance (gemma)
        -> normalization + deterministic metrics (financial)
        -> Gemma requests tools -> validated + executed -> logged (gemma.agent)
        -> validated cross-document findings -> risk / manual review (risk)
        -> rules + Isolation Forest -> hybrid scores (risk)
        -> conservative recommendation + indicative capacity (risk)
        -> Gemma analyst narrative, grounded (gemma)
        -> FinTrustReport (+ processing metadata & timings)

Three entry points mirror the API surface: :func:`analyze_documents` (/analyze,
/demo), :func:`extract_documents` (/extract) and :func:`score_profile` (/score).
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from document_processing.document_service import ParsedDocument
from financial.feature_extractor import build_features
from financial.metrics import compute_metrics
from financial.normalizer import normalize
from financial.period import normalize_period
from financial.validators import validate_profile
from gemma.agent import run_tool_calling
from gemma.client import GemmaBackend, get_gemma_client
from gemma.extractor import ExtractionOutput, extract_all
from gemma.narrative import generate_narrative
from models.financial import ExtractedFinancials, ExtractedValue
from models.request import ScoreRequest
from models.response import (
    BusinessInfo,
    DataQuality,
    ExtractionResponse,
    FinTrustReport,
    ProcessingInfo,
)
from risk.cross_document import validate_cross_document
from risk.recommendation import build_recommendation
from risk.scorer import CreditScorer

logger = logging.getLogger("fintrust.service")

# Stateless singleton (the anomaly model behind it is process-wide).
_scorer = CreditScorer()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return "ftg_" + uuid.uuid4().hex[:16]


def _extraction_confidence(extracted: ExtractedFinancials) -> Optional[float]:
    confs = [v.confidence for v in extracted.line_items.values() if v.confidence is not None]
    return round(sum(confs) / len(confs), 3) if confs else None


def _assemble_report(
    extraction: ExtractionOutput,
    include_narrative: Optional[bool],
    client: GemmaBackend,
    analysis_id: Optional[str],
    extraction_ms: float,
) -> FinTrustReport:
    """Run the deterministic engine + agentic tool-calling over extracted facts."""
    extracted = extraction.extracted
    timings: dict[str, float] = {"extraction": round(extraction_ms, 2)}

    t = time.perf_counter()
    norm = normalize(extracted)
    profile = norm.profile
    timings["normalize"] = round((time.perf_counter() - t) * 1000.0, 2)

    t = time.perf_counter()
    metrics, metric_calls = compute_metrics(profile)
    timings["metrics"] = round((time.perf_counter() - t) * 1000.0, 2)

    validation = validate_profile(profile)

    # Cross-document findings are re-validated against the numbers before they can
    # move the score or force manual review (never trusted raw).
    cross = validate_cross_document(extraction.cross_document_findings, profile, extracted)

    feature_set = build_features(profile, metrics)

    t = time.perf_counter()
    scoring = _scorer.score(feature_set, metrics, profile, extra_flags=cross.risk_flags)
    timings["scoring"] = round((time.perf_counter() - t) * 1000.0, 2)

    recommendation = build_recommendation(
        scoring, metrics, profile,
        force_manual_review=cross.force_manual_review, review_reasons=cross.review_reasons,
    )

    # Agentic tool-calling: the model requests tools; we validate + execute + log.
    t = time.perf_counter()
    tool_calls = run_tool_calling(client, profile, scoring.credit_risk_score)
    timings["tool_calls"] = round((time.perf_counter() - t) * 1000.0, 2)

    warnings = list(extraction.warnings) + norm.warnings + validation.warnings + cross.review_reasons
    data_quality = DataQuality(
        completeness=round(scoring.data_completeness, 3),
        confidence=scoring.confidence,
        missing_fields=norm.missing_fields,
        documents_processed=len(extraction.documents),
        warnings=warnings,
    )

    period_norm = normalize_period(profile.reporting_period).as_dict() if profile.reporting_period else None

    report = FinTrustReport(
        analysis_id=analysis_id or _new_id(),
        business=BusinessInfo(
            name=profile.business_name,
            reporting_period=profile.reporting_period,
            reporting_period_normalized=period_norm,
            currency=profile.currency,
        ),
        documents=extraction.documents,
        extracted_financials=extracted,
        metrics=metrics,
        business_health_score=scoring.business_health_score,
        credit_risk_score=scoring.credit_risk_score,
        risk_level=scoring.risk_level,
        recommendation=recommendation,
        flags=scoring.flags,
        score_breakdown=scoring.breakdown,
        function_calls=norm.derivations + metric_calls,
        tool_calls=tool_calls,
        cross_document_findings=extraction.cross_document_findings,
        data_quality=data_quality,
        explanation=scoring.explanation,
        gemma_backend=extraction.backend,
        generated_at=_now_iso(),
    )

    t = time.perf_counter()
    narrative = generate_narrative(report, client, override=include_narrative)
    timings["narrative"] = round((time.perf_counter() - t) * 1000.0, 2)
    if narrative:
        report.gemma_narrative = narrative

    report.processing = ProcessingInfo(
        gemma_backend=extraction.backend,
        gemma_model=getattr(client, "model_id", None),
        gemma_connected=client.available,
        multimodal_used=extraction.multimodal_used,
        tool_calls_executed=sum(1 for c in tool_calls if c.status == "executed"),
        extraction_confidence=_extraction_confidence(extracted),
        stage_timings_ms=timings,
        total_ms=round(sum(timings.values()), 2),
    )
    return report


def analyze_documents(
    parsed_docs: list[ParsedDocument],
    *,
    include_narrative: Optional[bool] = None,
    analysis_id: Optional[str] = None,
    client: Optional[GemmaBackend] = None,
) -> FinTrustReport:
    """Full pipeline: extract -> tools -> score -> recommend -> narrate."""
    client = client or get_gemma_client()
    t = time.perf_counter()
    extraction = extract_all(parsed_docs, client)
    extraction_ms = (time.perf_counter() - t) * 1000.0
    return _assemble_report(extraction, include_narrative, client, analysis_id, extraction_ms)


def extract_documents(
    parsed_docs: list[ParsedDocument],
    *,
    client: Optional[GemmaBackend] = None,
) -> ExtractionResponse:
    """Extraction only (/extract): facts + classification + data quality, no score."""
    client = client or get_gemma_client()
    extraction = extract_all(parsed_docs, client)
    norm = normalize(extraction.extracted)
    metrics, _ = compute_metrics(norm.profile)
    feature_set = build_features(norm.profile, metrics)
    completeness = feature_set.data_completeness

    from risk.scorer import _confidence  # local import: confidence banding only

    data_quality = DataQuality(
        completeness=round(completeness, 3),
        confidence=_confidence(completeness),
        missing_fields=norm.missing_fields,
        documents_processed=len(extraction.documents),
        warnings=list(extraction.warnings) + norm.warnings,
    )
    return ExtractionResponse(
        analysis_id=_new_id(),
        business=BusinessInfo(
            name=extraction.extracted.business_name,
            reporting_period=extraction.extracted.reporting_period,
            reporting_period_normalized=(
                normalize_period(extraction.extracted.reporting_period).as_dict()
                if extraction.extracted.reporting_period else None
            ),
            currency=extraction.extracted.currency,
        ),
        documents=extraction.documents,
        extracted_financials=extraction.extracted,
        cross_document_findings=extraction.cross_document_findings,
        data_quality=data_quality,
        gemma_backend=extraction.backend,
        generated_at=_now_iso(),
    )


def _extracted_from_score_request(req: ScoreRequest) -> ExtractedFinancials:
    """Turn a caller-supplied normalized profile into ExtractedFinancials facts."""
    line_items = {
        name: ExtractedValue(
            value=value,
            currency=req.currency,
            period=req.reporting_period,
            source_document="caller-supplied",
            confidence=1.0,
        )
        for name, value in req.values.items()
        if value is not None
    }
    series = {}
    if req.monthly_revenue:
        series["monthly_revenue"] = req.monthly_revenue
    if req.monthly_net_cash_flow:
        series["monthly_net_cash_flow"] = req.monthly_net_cash_flow
    return ExtractedFinancials(
        business_name=req.business_name,
        reporting_period=req.reporting_period,
        currency=req.currency,
        line_items=line_items,
        series=series,
    )


def score_profile(req: ScoreRequest, *, client: Optional[GemmaBackend] = None) -> FinTrustReport:
    """Score a caller-supplied normalized profile (no documents read)."""
    client = client or get_gemma_client()
    extracted = _extracted_from_score_request(req)
    extraction = ExtractionOutput(
        extracted=extracted,
        documents=[],
        cross_document_findings=[],
        backend=client.name,
        warnings=["Scored from caller-supplied features; no documents were parsed."],
    )
    return _assemble_report(extraction, req.include_narrative, client, None, 0.0)
