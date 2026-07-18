"""Extraction orchestration.

Drives the Gemma backend across every uploaded document, then assembles one
validated :class:`ExtractedFinancials`. Responsibilities:

* Call the backend per document and **validate its output** against
  ``DocumentExtraction`` (model output is untrusted until it passes Pydantic).
* Merge per-document line items into a single set of facts, keeping provenance
  (source document, evidence, confidence) and resolving duplicates by confidence.
* Produce cross-document consistency findings (backend-provided, grounded in the
  structured numbers, then validated).

No figures are invented here: a field absent from every document stays absent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from pydantic import ValidationError

from document_processing.document_service import ParsedDocument
from gemma.client import GemmaBackend, get_gemma_client
from gemma.schemas import CrossDocFindingOut, DocumentExtraction
from models.financial import ExtractedFinancials, ExtractedValue
from models.response import CrossDocumentFinding, DocumentInfo

logger = logging.getLogger("fintrust.extractor")


@dataclass
class ExtractionOutput:
    extracted: ExtractedFinancials
    documents: list[DocumentInfo]
    cross_document_findings: list[CrossDocumentFinding]
    backend: str
    warnings: list[str] = field(default_factory=list)


def _validate_extraction(raw: dict, filename: str) -> tuple[DocumentExtraction, list[str]]:
    """Validate a raw backend dict; degrade to empty extraction on failure."""
    warnings: list[str] = []
    try:
        return DocumentExtraction.model_validate(raw), warnings
    except ValidationError as exc:
        logger.warning("Extraction for %s failed schema validation: %s", filename, exc)
        warnings.append(
            "AI extraction output was malformed and could not be validated; "
            "no figures were taken from this document."
        )
        return DocumentExtraction(), warnings


def extract_all(
    parsed_docs: list[ParsedDocument],
    client: Optional[GemmaBackend] = None,
) -> ExtractionOutput:
    """Extract, validate and merge financials across all documents."""
    client = client or get_gemma_client()
    documents: list[DocumentInfo] = []
    per_doc_facts: list[dict] = []
    warnings: list[str] = []

    # field -> (ExtractedValue, confidence) currently chosen.
    merged: dict[str, tuple[ExtractedValue, float]] = {}
    business_name: Optional[str] = None
    reporting_period: Optional[str] = None
    currency: Optional[str] = None
    series: dict[str, list[float]] = {}

    for doc in parsed_docs:
        raw = client.extract(doc.filename, doc.text) if doc.text.strip() else {}
        extraction, extra_warnings = _validate_extraction(raw, doc.filename)

        # Prefer the extractor's type; if unknown, ask the classifier explicitly.
        doc_type = extraction.document_type
        if doc_type == "unknown_financial_document" and doc.text.strip():
            doc_type = client.classify(doc.filename, doc.text)

        doc_warnings = list(doc.warnings) + extra_warnings
        if not doc.text.strip():
            doc_warnings.append("No text could be extracted from this document.")

        documents.append(
            DocumentInfo(
                filename=doc.filename,
                document_type=doc_type,
                size_bytes=doc.size_bytes,
                text_chars=len(doc.text),
                status=doc.status,
                warnings=doc_warnings,
            )
        )

        business_name = business_name or extraction.business_name
        reporting_period = reporting_period or extraction.reporting_period
        currency = currency or extraction.currency

        doc_values: dict[str, float] = {}
        for fieldname, raw_val in extraction.line_items.items():
            if raw_val.value is None:
                continue
            doc_values[fieldname] = raw_val.value
            confidence = raw_val.confidence if raw_val.confidence is not None else 0.5
            existing = merged.get(fieldname)
            if existing is None or confidence > existing[1]:
                merged[fieldname] = (
                    ExtractedValue(
                        value=raw_val.value,
                        currency=raw_val.currency or extraction.currency,
                        period=raw_val.period or extraction.reporting_period,
                        source_document=doc.filename,
                        location=raw_val.location,
                        confidence=raw_val.confidence,
                        evidence=raw_val.evidence,
                    ),
                    confidence,
                )

        for series_field, values in extraction.series.items():
            if values and series_field not in series:
                series[series_field] = values

        per_doc_facts.append({
            "filename": doc.filename,
            "document_type": doc_type,
            "currency": extraction.currency,
            "reporting_period": extraction.reporting_period,
            "values": doc_values,
        })

    extracted = ExtractedFinancials(
        business_name=business_name,
        reporting_period=reporting_period,
        currency=currency,
        line_items={name: ev for name, (ev, _) in merged.items()},
        series=series,
    )

    cross_findings = _cross_document(client, per_doc_facts)

    return ExtractionOutput(
        extracted=extracted,
        documents=documents,
        cross_document_findings=cross_findings,
        backend=client.name,
        warnings=warnings,
    )


def _cross_document(client: GemmaBackend, per_doc_facts: list[dict]) -> list[CrossDocumentFinding]:
    """Get cross-document findings from the backend and validate each one."""
    if len(per_doc_facts) < 2:
        return []  # nothing to cross-check with a single document
    findings: list[CrossDocumentFinding] = []
    try:
        raw_findings = client.cross_document(per_doc_facts)
    except Exception as exc:  # pragma: no cover - backend is defensive already
        logger.warning("Cross-document analysis failed: %s", exc)
        return []
    for raw in raw_findings or []:
        try:
            out = CrossDocFindingOut.model_validate(raw)
        except ValidationError:
            continue
        if not out.message:
            continue
        findings.append(
            CrossDocumentFinding(
                type=out.type,
                message=out.message,
                severity=out.severity,
                documents=out.documents,
                evidence=out.evidence,
            )
        )
    return findings
